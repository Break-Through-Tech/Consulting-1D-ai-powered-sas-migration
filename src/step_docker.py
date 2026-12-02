"""Validate one approved snapshot using the existing restricted Docker launcher."""
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from src import data_io, validation_report
from src.validation_repair import comparison_summary
from src.validation_docker import DockerExecutionError, DockerValidator
from src.run_program import PROGRAM_OUTPUTS
from src.step_runner import _start_execution
from src.step_worker import read_input
from src.translation_history import write_json_atomic


class StepDockerValidator(DockerValidator):
    modules = ("step_worker", "step_runner", "sas_procs", "orchestrate", "pipeline_retry",
               "translation_history")
    check = "--check-steps"

    def __init__(self, program, run_dir):
        self.outputs = PROGRAM_OUTPUTS[program]
        self.program = program
        self.run_dir = run_dir
        super().__init__()

    def __call__(self, plan, saved, history, macro_vars, datasets):
        execution, candidates = _start_execution(plan, saved, history)
        directory = self.run_dir / "executions" / execution
        directory.mkdir(parents=True)
        started = monotonic()
        self.invocation_diagnostics = {}
        stage = "stage_inputs"
        response_bytes = None
        partial = {}
        try:
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                self._stage_worker(root)
                (root / "code").mkdir()
                for name, code in saved.snapshot.items():
                    if not re.fullmatch(r"[A-Za-z0-9_]+", name):
                        raise ValueError("Invalid step filename")
                    (root / "code" / f"{name}.py").write_bytes(code.encode("utf-8"))
                inputs = []
                for i, (name, frame) in enumerate(datasets.items()):
                    path = root / f"input_{i}.csv"
                    dtypes = frame.dtypes.astype(str).to_dict()
                    frame.to_csv(path, index=False)
                    if not read_input(path, dtypes).equals(frame):
                        raise ValueError(f"Staging changed values or types in {name}")
                    inputs.append((name, dtypes))
                write_json_atomic(root / "job.json", {"plan": plan, "inputs": inputs,
                                  "macro_vars": macro_vars, "outputs": self.outputs})
                stage = "docker_execution"
                response = self._invoke(root, "--steps")
                response_bytes = len(response)
                stage = "decode_worker_output"
                if not response.strip():
                    raise DockerExecutionError("missing_output", stage)
                try:
                    payload = json.loads(response)
                except (json.JSONDecodeError, UnicodeError):
                    raise DockerExecutionError("malformed_output", stage) from None
            stage = "validate_worker_output"
            steps = payload.get("steps") if isinstance(payload, dict) else None
            tables = payload.get("tables") if isinstance(payload, dict) else None
            partial = {"step_records": len(steps) if isinstance(steps, list) else None,
                       "known_outputs": sorted(set(self.outputs) & tables.keys()) if isinstance(tables, dict) else []}
            if (not isinstance(steps, list) or not isinstance(tables, dict)
                    or not tables.keys() <= set(self.outputs)
                    or any(not isinstance(text, str) for text in tables.values())
                    or any(not isinstance(entry, dict) for entry in steps)
                    or [(s.get("id"), s.get("kind")) for s in steps] != [(s["id"], s["kind"]) for s in plan]):
                raise DockerExecutionError("invalid_worker_payload", stage)
            for step, entry in zip(plan, steps):
                allowed = {"skipped"} if step["action"] == "skip" else {"ok", "failed", "blocked"}
                status = entry.get("status")
                if (not isinstance(status, str) or status not in allowed
                        or (status == "failed" and not isinstance(entry.get("error"), str))):
                    raise DockerExecutionError("invalid_worker_payload", stage)
            stage = "persist_and_compare"
            for entry in steps:
                if entry["id"] in candidates:
                    history.record({"type": "outcome", "execution_id": execution,
                                    "candidate_id": candidates[entry["id"]], "result": entry,
                                    "validation_status": "not_run"})
            paths = {}
            for name, csv in tables.items():
                paths[name] = directory / f"{name}.csv"
                paths[name].write_bytes(csv.encode("utf-8"))
            report = validation_report.build_report(paths, "isolated step execution", [self.program])
            write_json_atomic(directory / "validation.json", report)
            counts = {s: sum(row["status"] == s for row in steps)
                      for s in ("ok", "skipped", "failed", "blocked")}
            outputs = {name: report["outputs"][name] for name in self.outputs}
            passed = (not counts["failed"] and not counts["blocked"]
                      and all(o["status"] == "PASS" for o in outputs.values()))
            status = "PASS" if passed else "FAIL"
            summaries = {}
            if (self.program == 2 and not counts["failed"] and not counts["blocked"]
                    and all(entry["status"] in {"PASS", "FAIL"} for entry in outputs.values())):
                for name, entry in outputs.items():
                    if entry["status"] == "FAIL":
                        actual = validation_report._read_csv(paths[name], entry["key"])
                        summaries[name] = comparison_summary(entry, actual, data_io.load_sas_output(name))
            history.record({"type": "run_finished", "execution_id": execution, "status": status,
                            "comparison_failures": summaries,
                            "step_statuses": {s["id"]: s["status"] for s in steps}, "outputs": outputs})
            return {"steps": steps, "counts": counts, "execution_id": execution, "status": status,
                    "comparison_failures": summaries}
        except (Exception, KeyboardInterrupt) as error:
            invocation = self.invocation_diagnostics
            classification = ("interrupted" if isinstance(error, KeyboardInterrupt) else
                              error.classification if isinstance(error, DockerExecutionError) else
                              "host_snapshot_error")
            diagnostics = {
                "execution_id": execution, "classification": classification,
                "stage": invocation.get("stage", stage) if stage == "docker_execution" else stage,
                "error_type": type(error).__name__, "elapsed_seconds": round(monotonic() - started, 6),
                "response_bytes": (response_bytes if response_bytes is not None
                                   else invocation.get("stdout", {}).get("observed_bytes")),
                "partial_output": partial, "docker": invocation,
            }
            try:
                write_json_atomic(directory / "execution_failure.json", diagnostics)
                persisted = True
            except OSError:
                persisted = False
            history.record({"type": "execution_error", "execution_id": execution,
                            "error": {"type": type(error).__name__, "classification": classification},
                            "diagnostics_saved": persisted})
            raise
