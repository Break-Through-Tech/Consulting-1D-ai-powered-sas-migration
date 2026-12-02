"""Check one saved Program 0 or 2 measurement offline without changing its evidence."""
import argparse
from collections import Counter
import json
from pathlib import Path

from src import data_io
from src.validation_repair import comparison_summary
from src.migration_results import measured_step_result, repair_attempt_counts
from src.run_program import PROGRAM_OUTPUTS
from src.translation_history import LocalJSONHistoryStore
from src.validation_report import _read_csv, build_report


def _verify_execution_repairs(records, starts, finishes):
    """Verify that each repair descends from the execution that triggered it."""
    candidates = {r["record_id"]: r for r in records if r["type"] == "candidate"}
    requests = {r["record_id"]: r for r in records if r["type"] == "repair_request"}
    feedback = [r for r in records if r["type"] == "feedback_review" and r["approved"]]
    reviews = [r for r in records if r["type"] == "review"]
    rejected = [r for r in records if r["type"] == "generation_error"]
    executed = {cid for start in starts.values() for cid in start["candidates"].values()}
    anchors = {}
    for cid, candidate in candidates.items():
        if candidate["origin"] != "repair":
            continue
        request = requests[candidate["repair_request_id"]]
        eid = request.get("execution_id")
        if eid is None:
            if any(start["sequence"] < request["sequence"] for start in starts.values()):
                raise ValueError(f"Missing originating execution for repair {cid}")
            continue  # Initial generation repairs have no execution to anchor to.
        step = candidate["step_id"]
        previous_id = candidate["previous_candidate_id"]
        previous = candidates[previous_id]
        start = starts[eid]
        active = start["candidates"][step]
        if (request["step_ids"] != [step] or request["previous_candidate_id"] != previous_id
                or previous["step_id"] != step or not (
                    previous["sequence"] < request["sequence"] < candidate["sequence"]
                    and start["sequence"] < finishes[eid]["sequence"] < request["sequence"]
                )):
            raise ValueError(f"Invalid execution repair lineage for {cid}")
        if previous_id != active:
            # A generation retry names the rejected answer as its direct parent.
            if (anchors.get(previous_id) != eid or previous_id in executed
                    or any(r["candidate_id"] == previous_id for r in reviews)
                    or not any(r.get("candidate_id") == previous_id and r["step_id"] == step
                               and r.get("repair_request_id") == previous["repair_request_id"]
                               and previous["sequence"] < r["sequence"] < request["sequence"] for r in rejected)):
                raise ValueError(f"Repair parent does not trace to the active execution candidate for {cid}")
        elif previous["sequence"] >= start["sequence"]:
            raise ValueError(f"Active repair candidate was recorded after its execution started for {cid}")
        if not any(r["repair_request_id"] == request["record_id"]
                   and request["sequence"] < r["sequence"] < candidate["sequence"] for r in feedback):
            raise ValueError(f"Replacement lacks prior feedback approval for {cid}")
        for snapshot in starts.values():
            if snapshot["candidates"].get(step) == cid and not any(
                    r["candidate_id"] == cid and r["approved"]
                    and candidate["sequence"] < r["sequence"] < snapshot["sequence"] for r in reviews):
                raise ValueError(f"Replacement lacks prior execution approval for {cid}")
        anchors[cid] = eid


def verify(program, folder):
    summary = json.loads((folder / "measurement.json").read_bytes())
    ledger = folder / "requests.json"
    journal = json.loads(ledger.read_bytes()) if ledger.exists() else {}
    calls = journal.get("api_requests", [])
    print(summary["status"], "request slots", dict(Counter(c["status"] for c in calls)))
    limit = summary["request_limit"]
    if summary["program"] != program or not 1 <= limit <= 50 or len(calls) > limit:
        raise ValueError("Program or request budget differs from the measurement")
    if summary["status"] not in {"PASS", "FAIL"}:
        raise ValueError("No terminal validation to certify. Retain the partial history and request evidence.")
    if not calls or journal.get("request_limit") != limit:
        raise ValueError("Terminal measurement has a missing or unfinished request ledger")

    row = measured_step_result(folder)
    records = LocalJSONHistoryStore(folder / "code/.translation_history").read_run(row["id"])
    counts = repair_attempt_counts(records)
    if row["id"] != summary["run_id"] or any(s["fix_attempts"] != counts[s["id"]] for s in row["steps"]):
        raise ValueError("Exported run ID or repair counts differ from history")
    # Each returned candidate and each failed transport try has its own reserved slot.
    expected = Counter()
    for record in records:
        if record["type"] == "candidate" and record["origin"] in {"generated", "repair"}:
            expected[((record["step_id"],), record.get("repair_request_id"), "completed")] += 1
        elif record["type"] == "request_error":
            expected[((record["step_id"],), record.get("repair_request_id"), "failed")] += 1
    actual = Counter((tuple(c["step_ids"]), c["repair_request_id"], c["status"]) for c in calls)
    if actual != expected:
        raise ValueError("Request slots differ from saved candidate and retry history")

    starts = {r["execution_id"]: r for r in records if r["type"] == "execution_started"}
    finishes = {r["execution_id"]: r for r in records if r["type"] == "run_finished"}
    _verify_execution_repairs(records, starts, finishes)
    verified = set()
    for request in records:
        trigger = request.get("validation_trigger")
        if request["type"] != "repair_request" or not trigger:
            continue
        eid = request["execution_id"]
        name, target = trigger["output"], trigger["target"]
        finished = finishes[eid]
        if (program != 2 or request["step_ids"] != [target]
                or starts[eid]["candidates"][target] != trigger["candidate_id"]
                or finished["outputs"][name]["status"] != "FAIL"
                or finished["comparison_failures"][name] != trigger["comparison"]
                or finished["sequence"] >= request["sequence"]):
            raise ValueError("Validation repair disagrees with its originating execution")
        if eid not in verified:
            directory = folder / "executions" / eid
            saved_outputs = json.loads((directory / "validation.json").read_bytes())["outputs"]
            actual_outputs = build_report({p.stem: p for p in directory.glob("*.csv")},
                                          "validation trigger verification", [program])["outputs"]
            if any(actual_outputs[n] != saved_outputs[n] or actual_outputs[n] != finished["outputs"][n]
                   for n in PROGRAM_OUTPUTS[program]):
                raise ValueError("Validation repair's original comparison cannot be reproduced")
            for failed_name, diagnostic in finished["comparison_failures"].items():
                entry = actual_outputs[failed_name]
                table = _read_csv(directory / f"{failed_name}.csv", entry["key"])
                if comparison_summary(entry, table, data_io.load_sas_output(failed_name)) != diagnostic:
                    raise ValueError("Validation repair diagnostic differs from saved output evidence")
            verified.add(eid)

    end = next(r for r in reversed(records) if r["type"] == "run_finished")
    execution = folder / "executions" / end["execution_id"]
    saved = json.loads((execution / "validation.json").read_bytes())["outputs"]
    tables = {f.stem: f for f in execution.glob("*.csv")}
    checked = build_report(tables, "offline verification", [program])["outputs"]
    for name in PROGRAM_OUTPUTS[program]:
        if (checked[name] != saved[name] or saved[name] != end["outputs"][name]
                or checked[name]["status"] != row["outputs"][name]["status"]):
            raise ValueError(f"{name}: saved CSV, validation and history disagree")
    print(row["id"], "first try", row["first_try_passed"], "/", row["first_try_measured"],
          "repairs", dict(counts), "SAS", {k: v["status"] for k, v in row["outputs"].items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", choices=(0, 2), type=int)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    try:
        verify(args.program, args.folder)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Evidence check stopped: {error}\n")


if __name__ == "__main__":
    main()
