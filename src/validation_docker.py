"""Shared Docker validation for reviewed snapshots on the local Linux daemon."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "issue43-program1:local"
MAX_RESPONSE = 64 * 1024 * 1024
MAX_DIAGNOSTIC = 8 * 1024
ATTACH_TIMEOUT = 180
WORKER_ERRORS = frozenset({
    "Exception", "ImportError", "KeyboardInterrupt", "KeyError", "MemoryError", "OSError",
    "RuntimeError", "SystemExit", "TypeError", "ValueError",
})
DOCKER_MESSAGES = (
    ("daemon_unavailable", b"cannot connect to the docker daemon"),
    ("permission_denied", b"permission denied"),
    ("runtime_create_failed", b"oci runtime create failed"),
    ("no_space_left", b"no space left on device"),
)
MODULES = ("program1_integration", "orchestrate", "validate", "pipeline_retry", "translation_history")


class DockerExecutionError(RuntimeError):
    def __init__(self, classification, stage):
        super().__init__(f"Docker validator {classification} during {stage}")
        self.classification = classification


def _stream_details(data, *, length=None):
    """Untrusted candidate output may contain data or secrets. Retain only fixed signals."""
    lowered = data.lower()
    details = {"captured_bytes": len(data), "observed_bytes": len(data) if length is None else length,
               "signals": [name for name, marker in DOCKER_MESSAGES if marker in lowered]}
    markers = re.findall(rb"(?m)^issue43-worker-error:([A-Za-z]+)\r?$", data)
    if markers:
        kind = markers[-1].decode("ascii")
        details["worker_error_type"] = kind if kind in WORKER_ERRORS else "Exception"
    return details


class DockerValidator:
    modules = MODULES
    check = "--check"

    def __init__(self):
        # A fresh environment also prevents forwarding Windows variables via WSLENV.
        self.env = {k: os.environ[k] for k in ("SystemRoot", "TEMP", "TMP") if k in os.environ}
        self.wsl = []
        if os.name == "nt":
            self.wsl = [str(Path(self.env["SystemRoot"]) / "System32/wsl.exe"),
                        "-d", "Ubuntu", "--cd", "/", "--exec"]
        self.command = [*self.wsl, "/usr/bin/env", "-i", "PATH=/usr/local/bin:/usr/bin:/bin",
                        "docker", "--config", "/var/empty/issue43-docker",
                        "--host", "unix:///var/run/docker.sock"]
        image = json.loads(self._docker("image", "inspect", IMAGE))[0]
        self.image = image["Id"]
        if (not re.fullmatch(r"sha256:[a-f0-9]{64}", self.image)
                or image["Os"] != "linux" or image["Config"].get("Volumes")):
            raise ValueError("Expected a local Linux validator image without declared volumes")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._stage_worker(root)
            if self._invoke(root, self.check).strip() != b"ready":
                raise RuntimeError("Docker validator preflight failed")

    def _docker(self, *args):
        return subprocess.check_output([*self.command, *args], env=self.env, timeout=30,
                                       stderr=subprocess.PIPE)

    def _stage_worker(self, root):
        root.chmod(0o755)
        (root / "src").mkdir()
        for module in self.modules:
            shutil.copyfile(ROOT / "src" / f"{module}.py", root / "src" / f"{module}.py")
        (root / "src/__init__.py").touch()
        shutil.copyfile(ROOT / "docker/step_worker.py", root / "worker.py")

    def _attach(self, name, record):
        started = monotonic()
        response, stderr_tail = bytearray(), bytearray()
        stderr_length = 0
        timed_out = False

        with subprocess.Popen([*self.command, "start", "-a", name], env=self.env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0) as proc:
            def drain_stdout():
                try:
                    while len(response) <= MAX_RESPONSE:
                        chunk = proc.stdout.read(min(65536, MAX_RESPONSE + 1 - len(response)))
                        if not chunk:
                            break
                        response.extend(chunk)
                    if len(response) > MAX_RESPONSE and proc.poll() is None:
                        proc.kill()
                except OSError:
                    record["stdout_read_failed"] = True

            def drain_stderr():
                nonlocal stderr_length
                try:
                    while chunk := proc.stderr.read(4096):
                        stderr_length += len(chunk)
                        stderr_tail.extend(chunk)
                        if len(stderr_tail) > MAX_DIAGNOSTIC:
                            del stderr_tail[:-MAX_DIAGNOSTIC]
                except OSError:
                    record["stderr_read_failed"] = True

            stdout_reader = Thread(target=drain_stdout, daemon=True)
            stderr_reader = Thread(target=drain_stderr, daemon=True)
            stdout_reader.start()
            stderr_reader.start()
            try:
                proc.wait(timeout=ATTACH_TIMEOUT)
            except subprocess.TimeoutExpired:
                timed_out = True
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
                stdout_reader.join(timeout=1)
                stderr_reader.join(timeout=1)
                record.update(
                    stdout_capture_complete=not stdout_reader.is_alive() and not record.get("stdout_read_failed", False),
                    stderr_capture_complete=not stderr_reader.is_alive() and not record.get("stderr_read_failed", False),
                    timed_out=timed_out, process_exit_code=proc.returncode,
                    attach_seconds=round(monotonic() - started, 6),
                    stdout={"captured_bytes": len(response), "observed_bytes": len(response)},
                    stderr=_stream_details(bytes(stderr_tail), length=stderr_length),
                )
        return response

    def _invoke(self, root, *args):
        started = monotonic()
        record = self.invocation_diagnostics = {"stage": "staging_path", "timed_out": False}
        name = "issue43-" + uuid4().hex
        created = False
        try:
            mount = str(root.resolve())
            if self.wsl:
                mount = subprocess.check_output([*self.wsl, "/usr/bin/wslpath", "-a", mount],
                                                env=self.env, timeout=15, stderr=subprocess.PIPE).decode().strip()
            if not mount.startswith("/") or any(ch in mount for ch in ',\n\r"'):
                raise DockerExecutionError("invalid_staging_path", record["stage"])
            record["stage"] = "container_create"
            self._docker("create", "--name", name, "--pull=never", "--network=none",
                         "--read-only", "--user=65534:65534", "--cap-drop=ALL",
                         "--security-opt=no-new-privileges", "--no-healthcheck", "--pids-limit=96", "--cpus=2",
                         "--memory=1g", "--memory-swap=1g", "--log-driver=none",
                         "--tmpfs=/tmp:rw,nosuid,nodev,noexec,size=256m,mode=1777",
                         "--mount", f"type=bind,src={mount},dst=/inputs,readonly",
                         "--entrypoint=/usr/bin/env", self.image, "-i", "LANG=C.UTF-8",
                         "OPENBLAS_NUM_THREADS=1", "/usr/local/bin/python", "-I", "-B",
                         "/inputs/worker.py", *args)
            created = True
            record["stage"] = "mount_inspection"
            mounts = json.loads(self._docker("inspect", "--format", "{{json .Mounts}}", name))
            binds = [m for m in mounts if m["Type"] != "tmpfs" or m["Destination"] != "/tmp"]
            if (len(binds) != 1 or binds[0]["Type"] != "bind" or binds[0]["RW"]
                    or binds[0]["Source"] != mount or binds[0]["Destination"] != "/inputs"):
                raise DockerExecutionError("unexpected_mounts", record["stage"])

            record["stage"] = "container_attach"
            response = self._attach(name, record)
            if record["timed_out"]:
                raise DockerExecutionError("attach_timeout", record["stage"])
            if len(response) > MAX_RESPONSE:
                raise DockerExecutionError("response_limit_exceeded", record["stage"])
            record["stage"] = "container_state"
            try:
                state = json.loads(self._docker("inspect", "--format", "{{json .State}}", name))
            except (OSError, subprocess.SubprocessError, ValueError):
                if record["process_exit_code"] == 0:
                    raise
                raise DockerExecutionError("attach_exit_state_unavailable", record["stage"]) from None
            status = state.get("Status")
            record["container_status"] = status if status in {"created", "running", "exited", "dead"} else None
            exit_code = state["ExitCode"]
            if type(exit_code) is not int:
                raise ValueError("Invalid container exit code")
            record["container_exit_code"] = exit_code
            record["oom_killed"] = state.get("OOMKilled") is True
            record["daemon_reported_error"] = bool(state.get("Error"))
            if record["oom_killed"]:
                reason = "container_out_of_memory"
            elif record["process_exit_code"] and status == "created":
                reason = "container_start_failed"
            elif record["daemon_reported_error"]:
                reason = "container_runtime_error"
            elif record["stderr"].get("worker_error_type") and (exit_code or not response.strip()):
                reason = "worker_exception"
            elif exit_code != 0:
                reason = "container_exit"
            elif record["process_exit_code"] != 0:
                reason = "attach_exit"
            elif not record["stdout_capture_complete"]:
                reason = "incomplete_output_transport"
            elif not response.strip():
                reason = "missing_output"
            else:
                return response
            raise DockerExecutionError(reason, "container_attach")
        except DockerExecutionError as error:
            record["classification"] = error.classification
            raise
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, AttributeError) as error:
            stage = record["stage"]
            record["timed_out"] = isinstance(error, subprocess.TimeoutExpired)
            reason = ("docker_command_timeout" if record["timed_out"] else
                      "container_create_failed" if stage == "container_create" and isinstance(error, subprocess.CalledProcessError) else
                      "docker_command_exit" if isinstance(error, subprocess.CalledProcessError) else
                      "host_invocation_error" if isinstance(error, OSError) else "invalid_docker_metadata")
            code = getattr(error, "returncode", None)
            record.setdefault("process_exit_code", code)
            record.update(classification=reason, command_exit_code=code,
                          command_stdout=_stream_details(getattr(error, "output", None) or b""),
                          command_stderr=_stream_details(getattr(error, "stderr", None) or b""))
            raise DockerExecutionError(reason, stage) from None
        except KeyboardInterrupt:
            record["classification"] = "interrupted"
            raise
        finally:
            record["docker_seconds"] = round(monotonic() - started, 6)
            if created:
                try:
                    self._docker("rm", "-f", name)
                except (OSError, subprocess.SubprocessError):
                    record["cleanup_failed"] = True
                    if "classification" not in record:
                        record.update(classification="container_cleanup_failed", stage="container_cleanup")
                        raise DockerExecutionError("container_cleanup_failed", record["stage"]) from None

    def __call__(self, snapshot, plan, input_csv, manifest, config, references, output_dir):
        tables = {step["group_config"]["output_table"] for step in plan if step["kind"] == "group"}
        if not all(re.fullmatch(r"[A-Za-z0-9_]+", key) for key in (*snapshot, *tables)):
            raise ValueError("Invalid Program 1 step or table name")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._stage_worker(root)
            (root / "code").mkdir()
            for step, source in snapshot.items():
                (root / "code" / f"{step}.py").write_bytes(source.encode("utf-8"))
            shutil.copyfile(input_csv, root / "input.csv")
            shutil.copyfile(manifest, root / "manifest.json")
            shutil.copyfile(config, root / "groups.json")
            (root / "references").mkdir()
            for table in tables:
                filename = f"{table}.csv"
                shutil.copyfile(Path(references) / filename, root / "references" / filename)
            payload = json.loads(self._invoke(root))
        report = payload["report"]
        if ([(s["id"], s["kind"]) for s in report["steps"]] != [(s["id"], s["kind"]) for s in plan]
                or set(report["outputs"]) != tables or not payload["tables"].keys() <= tables):
            raise ValueError("Container returned an unexpected validation plan")
        for step in report["steps"]:
            status = step["status"]
            if status in ("COMPLETE", "PASS", "FAIL") and step.get("generated_code") != snapshot[step["id"]]:
                raise ValueError("Container returned a different candidate")
        by_id = {s["id"]: s for s in report["steps"]}
        for group in (s for s in plan if s["kind"] == "group"):
            table = group["group_config"]["output_table"]
            step = by_id[group["id"]]
            out = report["outputs"][table]
            if out["step_id"] != group["id"] or out["status"] != step["status"]:
                raise ValueError("Container returned inconsistent step outcomes")
            if step["status"] in ("PASS", "FAIL") and (
                table not in payload["tables"] or out["validation"] != step["validation"]
                or out["validation"]["passed"] is not (step["status"] == "PASS")
            ):
                raise ValueError("Container returned incomplete validation evidence")
        passed = all(out["status"] == "PASS" for out in report["outputs"].values())
        if report["passed"] is not passed or report["status"] != ("PASS" if passed else "FAIL"):
            raise ValueError("Inconsistent Docker validation status")
        for table, csv in payload["tables"].items():
            (output_dir / f"{table}.csv").write_bytes(csv.encode("utf-8"))
        return report
