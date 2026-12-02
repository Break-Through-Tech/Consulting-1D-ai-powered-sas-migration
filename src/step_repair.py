"""Bounded, reviewed repairs for runtime failures in the Program 0 and 2 reports."""

import ast
import json
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp

from src.step_runner import (
    SavedStepCode, StepExecutionError, _report_snapshot, _signature, macro_name,
    request_step_candidate,
)
from src.validation_repair import validation_target
from src.translation_history import CandidateHistory, error_details


IMPORT_DIR = Path(__file__).resolve().parents[1] / "output" / "step_repairs"
MAX_REPLACEMENTS = 2  # Three candidates, counting initial generation.


def _publish_reviewed_code(path, code):
    # A failed write must leave the previous working file intact.
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        pending = Path(temporary.name)
    try:
        pending.write_bytes(code.encode("utf-8"))
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def _review_replacement(step, code, candidate_id, history, saved, review_repair):
    try:
        approved = review_repair(step, code) is True
    except (Exception, KeyboardInterrupt) as error:
        history.record({"type": "review_error", "candidate_id": candidate_id, "error": error_details(error)})
        raise
    history.record({"type": "review", "candidate_id": candidate_id, "approved": approved})
    if approved:
        history.begin_publication(candidate_id)
        try:
            _publish_reviewed_code(saved.code_dir / f"{step['id']}.py", code)
        except OSError as error:
            history.record({"type": "artifact_error", "candidate_id": candidate_id, "error": error_details(error)})
            raise
        history.select_candidate(candidate_id)
        saved.snapshot[step["id"]] = code
    return approved


def _linked_macro_context(step, macros, candidates, snapshot):
    linked = {dep: candidates[dep]["candidate_id"] for dep in step.get("depends_on", []) if dep in macros}
    context = "".join(
        f"\n\nShared macro {dep} (candidate {candidate}):\n"
        f"```python\n{snapshot[dep]}\n```"
        for dep, candidate in linked.items()
    )
    return linked, context


def run_steps_with_repair(plan, code_dir, *, reviewed, translator_factory, review_repair,
                          initial_macro_vars=None, initial_datasets=None, program=None,
                          execute_snapshot=_report_snapshot, approved_snapshot=None,
                          check_request_budget=None, select_repair_target=None, select_validation_target=None,
                          candidate_check=None):
    """Replay a reviewed snapshot and repair reported runtime failures.

    Approved replacements update the generated working files. Every returned
    candidate, including declined and invalid code, remains in immutable history.
    An optional local reviewer receives a failing caller ID, source and error
    evidence, and remaining attempts by target. They may select the caller, one
    of its direct macro dependencies, or None to stop for review. When available,
    a proven violation selects its target. Advisory hints still go to the reviewer.
    """
    if reviewed is not True or not callable(review_repair):
        raise StepExecutionError("Review the initial files and supply a repair review callback.")
    code_dir = Path(code_dir)
    saved = SavedStepCode(code_dir)
    saved.freeze(plan)
    if approved_snapshot is not None and saved.snapshot != approved_snapshot:
        raise ValueError("Step files changed after review. Start a fresh review before execution.")
    if (code_dir / "translation_history.json").is_file():
        history = CandidateHistory(code_dir)
    else:
        # Preserve older working files and checked-in fixtures. Past generation is unknown.
        IMPORT_DIR.mkdir(parents=True, exist_ok=True)
        folder = Path(mkdtemp(prefix="run-", dir=IMPORT_DIR))
        for step_id, code in saved.snapshot.items():
            (folder / f"{step_id}.py").write_bytes(code.encode("utf-8"))
        saved.code_dir = folder
        metadata = {"repair_history": True, "source": "reviewed_files"}
        if program is not None:
            metadata["program"] = program
        history = CandidateHistory(folder, metadata=metadata)
    records = history.store.read_run(history.run_id)
    metadata = next(record["metadata"] for record in records if record["type"] == "run")
    if (metadata.get("repair_history") is not True or
            program is not None and metadata.get("program", program) != program):
        raise ValueError("Code directory does not contain this program's complete generation history.")
    fixes = Counter(step_id for r in records if r["type"] == "repair_request" for step_id in r["step_ids"])
    steps = {step["id"]: step for step in plan}
    macros = {step["id"] for step in plan if step["kind"] == "macro" and step["id"] in saved.snapshot}
    translator = None
    failed_candidates = {}
    while True:
        report = execute_snapshot(plan, saved, history, initial_macro_vars, initial_datasets)
        report["code_dir"] = str(saved.code_dir)
        failures = {entry["id"]: entry["error"] for entry in report["steps"] if entry["status"] == "failed"}
        candidates = history.pointer["candidates"]
        validation = None
        if not failures:
            if program != 2 or not report.get("comparison_failures") or report["counts"]["blocked"]:
                return report
            validation = validation_target(report, steps, saved, candidates, fixes, MAX_REPLACEMENTS,
                                           select_validation_target)
            if validation is None:
                history.record({"type": "validation_review", "execution_id": report["execution_id"],
                                "outputs": list(report["comparison_failures"]), "decision": "no_target"})
                if select_validation_target is not None:
                    report["repair_status"] = "REVIEW_REQUIRED"
                return report
            target = validation["target"]
            if fixes[target] >= MAX_REPLACEMENTS:
                return report
            reason = validation["reason"]
            failures[target] = (f"SAS comparison failed for {validation['output']}. {reason}\n"
                                f"Selected candidate: {validation['candidate_id']}. Prior repair requests: {fixes[target]}.\n"
                                f"Structural comparison: {json.dumps(validation['comparison'])}\n"
                                "Implement the supplied SAS logic for arbitrary input. Preserve other output contracts.")
        triggering_caller = None
        caller_context = ""
        triggering_error = None
        merge_targets = {}
        if validation is None and select_repair_target is not None:
            hints = {entry["id"]: entry.get("repair_hint") for entry in report["steps"]}
            for caller, error in failures.items():
                if caller not in saved.snapshot:
                    continue
                linked, macro_context = _linked_macro_context(steps[caller], macros, candidates, saved.snapshot)
                candidate = candidates[caller]["candidate_id"]
                role = "caller" if linked and caller not in macros else "step"
                evidence = (f"Failed {role} {caller} (candidate {candidate}):\n{error}\n"
                            f"{role.capitalize()} code:\n{saved.snapshot[caller]}")
                choices = {target: max(0, MAX_REPLACEMENTS - fixes[target]) for target in (caller, *linked)}
                hint = hints[caller]
                recommended = {}
                if (isinstance(hint, dict) and isinstance(hint.get("target"), str)
                        and hint["target"] in choices and isinstance(hint.get("reason"), str)):
                    recommended["recommendation"] = (hint["target"], hint["reason"])
                if recommended and hint.get("automatic") is True:
                    selected = hint["target"]
                    if not choices[selected]:
                        return report
                    if hint.get("kind") in ("merge_key_case", "fastclus_merge_key_case"):
                        merge_targets[selected] = hint["kind"]
                    diagnosis = f"Automatically selected {selected}: {hint['reason']}"
                    failures[caller] = f"{error}\n{diagnosis}"
                    evidence += f"\n{diagnosis}"
                else:
                    selected = select_repair_target(caller, evidence + macro_context, dict(choices), **recommended)
                if selected is None:
                    report["repair_status"] = "REVIEW_REQUIRED"
                    return report
                if selected not in choices:
                    raise ValueError("Repair target must be the failing caller or a linked macro.")
                if selected == caller:
                    continue
                if not choices[selected]:
                    return report  # The reviewer identified a macro with no remaining candidates.
                triggering_caller = {"step_id": caller, "candidate_id": candidate}
                caller_context = f"\n\n{evidence}"
                triggering_error = failures[caller]
                # Replay the macro first. Other failures may disappear and any remaining
                # failure should use evidence from the new snapshot.
                contract = ("Honor the resolved SAS call arguments in the translation request. The existing caller "
                            "may also need repair after replay."
                            if steps[selected].get("literal_macro_calls") else "Preserve the calling contract.")
                failures = {selected: f"Repair the shared macro for the caller below. {contract}"}
                break
        changed = False
        signatures = {}
        for step in plan:
            step_id = step["id"]
            if step_id not in saved.snapshot:
                continue
            if step_id in failures:
                feedback = f"{failures[step_id]}\nPrevious code:\n{saved.snapshot[step_id]}"
                previous_id = history.pointer["candidates"][step_id]["candidate_id"]
                macro_candidates, macro_feedback = _linked_macro_context(
                    step, macros, history.pointer["candidates"], saved.snapshot,
                )
                context = macro_feedback + caller_context
                failure_detail = triggering_error or failures[step_id]
                if "SAS macro KEEP columns" in failure_detail or "project_output_columns" in failure_detail:
                    from src.translator import PROJECT_OUTPUT_COLUMNS_CONTRACT

                    context += f"\n\nHelper contract: {PROJECT_OUTPUT_COLUMNS_CONTRACT}"
                uses_fastclus = "sas_procs.fastclus" in saved.snapshot[step_id] or "sas_procs.fastclus" in macro_feedback
                if (uses_fastclus and "sas_procs.univariate_percentiles" in saved.snapshot[step_id]
                        and ("SEED= must have exactly" in failure_detail
                             or ("NoneType" in failure_detail and "not supported between instances" in failure_detail))):
                    from src.translator import RETAINED_PERCENTILE_CONTRACT

                    context += f"\nCheck the percentile groups before changing FASTCLUS. {RETAINED_PERCENTILE_CONTRACT}"
                elif merge_targets.get(step_id) == "fastclus_merge_key_case":
                    from src.translator import FASTCLUS_RANK_JOIN

                    context += f"\n{FASTCLUS_RANK_JOIN}"
                elif uses_fastclus and step_id not in merge_targets:
                    from src.translator import FASTCLUS_OUTPUT_CONTRACT

                    context += f"\n\nHelper contract: {FASTCLUS_OUTPUT_CONTRACT}"
                prior_failures = {}
                if len(failures) == 1:
                    # The entire rest of the execution must match before reusing
                    # failure evidence. A repaired peer can change the result.
                    snapshot = tuple((name, info["candidate_id"]) for name, info in candidates.items()
                                     if name != step_id)
                    caller_id = triggering_caller["step_id"] if triggering_caller else None
                    trigger_output = validation["output"] if validation else None
                    prior_failures = failed_candidates.setdefault((step_id, caller_id, snapshot, trigger_output), {})
                    if prior_failures:
                        context += "\nEarlier failure with the same other candidates:"
                        for candidate, error in prior_failures.values():
                            context += f"\nCandidate {candidate}: {error}"
                    prior_failures[saved.snapshot[step_id]] = previous_id, (triggering_error or failures[step_id])
                compare_syntax = validation is not None or step_id in merge_targets or (
                    uses_fastclus and "FASTCLUS row sort" in failure_detail
                )
                failed_tree = ast.dump(ast.parse(saved.snapshot[step_id])) if compare_syntax else None
                while fixes[step_id] < MAX_REPLACEMENTS:
                    if translator is None:
                        translator = translator_factory()
                    fixes[step_id] += 1
                    code, problem, candidate_id = request_step_candidate(
                        translator, step, signatures, history, feedback=feedback + context,
                        execution_id=report["execution_id"], previous_candidate_id=previous_id,
                        macro_candidates=macro_candidates, triggering_caller=triggering_caller,
                        validation_trigger=validation,
                        check_request_budget=check_request_budget, candidate_check=candidate_check,
                    )
                    duplicate = None
                    if not problem and code == saved.snapshot[step_id]:
                        duplicate = "Replacement is byte-identical to the failing active source. Change the failing operation."
                    elif not problem and code in prior_failures:
                        prior_id, _ = prior_failures[code]
                        duplicate = (f"Replacement repeats failed candidate {prior_id} with the same other candidates. "
                                     "Change the failing operation.")
                    elif not problem and failed_tree is not None and ast.dump(ast.parse(code)) == failed_tree:
                        active_id = candidates[step_id]["candidate_id"]
                        duplicate = (f"Replacement has the same Python syntax tree as failed candidate {active_id}. "
                                     "Change the operation responsible for the diagnosed failure.")
                    if duplicate:
                        history.record({"type": "generation_error", "step_id": step_id, "candidate_id": candidate_id,
                                        "repair_request_id": history.known[candidate_id]["repair_request_id"],
                                        "error": {"type": "ValueError", "message": duplicate}})
                        previous_id = candidate_id
                        feedback += f"\n\n{duplicate}"
                        continue
                    if problem:
                        previous_id = candidate_id or previous_id
                        rejection = f"Your previous answer was rejected: {problem}\nPrevious code:\n{code}"
                        feedback = f"{feedback}\n\n{rejection}"
                        continue
                    if not _review_replacement(step, code, candidate_id, history, saved, review_repair):
                        report["repair_status"] = "REVIEW_REQUIRED"
                        return report
                    changed = True
                    break
            if step["kind"] == "macro":
                name = macro_name(step)
                try:
                    signature = _signature(name, saved.snapshot[step_id])
                except SyntaxError:
                    signature = None  # A manually edited macro may be the failing step.
                if signature:
                    signatures[name] = signature
        if not changed:
            return report
