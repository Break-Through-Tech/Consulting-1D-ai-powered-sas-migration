"""Offline tests for bounded Docker diagnostics. No candidate code is executed."""
import io
import json
from pathlib import Path, PurePosixPath
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from src.validation_docker import DockerExecutionError, DockerValidator, MAX_DIAGNOSTIC
from src.step_docker import StepDockerValidator


class AttachedProcess:
    def __init__(self, code=0, stdout=b"", stderr=b"", *, timeout=False):
        self.code, self.returncode = code, None
        self.timeout = timeout
        self.stdout = io.BytesIO(stdout)
        self.stderr = io.BytesIO(stderr)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def wait(self, timeout=None):
        if self.timeout and timeout is not None:
            raise subprocess.TimeoutExpired(["mock-docker"], timeout)
        if self.returncode is None:
            self.returncode = self.code
        return self.returncode

    def poll(self):
        return self.returncode

    def kill(self):
        self.returncode = -9


class DockerDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.root = PurePosixPath("/staged")
        self.validator = DockerValidator.__new__(DockerValidator)
        self.validator.wsl = []
        self.validator.env = {}
        self.validator.command = ["mock-docker"]
        self.validator.image = "sha256:" + "0" * 64
        self.state = {"Status": "exited", "ExitCode": 0, "OOMKilled": False}
        self.commands = Mock(side_effect=self.docker)
        self.validator._docker = self.commands

    def docker(self, *args):
        verb = args[0]
        if verb in {"create", "rm"}:
            return b""
        if args[2] == "{{json .Mounts}}":
            return b'[{"Type":"bind","RW":false,"Source":"/staged","Destination":"/inputs"}]'
        return json.dumps(self.state).encode()

    def invoke(self, proc, error=None):
        root = SimpleNamespace(resolve=lambda: self.root)
        with patch("src.validation_docker.subprocess.Popen", return_value=proc) as attach:
            if error is None:
                result = self.validator._invoke(root, "--steps")
            else:
                with self.assertRaisesRegex(DockerExecutionError, error):
                    self.validator._invoke(root, "--steps")
                result = None
        self.assertEqual(self.commands.call_args.args[:2], ("rm", "-f"))
        self.assertEqual(attach.call_args.kwargs["stderr"], subprocess.PIPE)
        return result, self.validator.invocation_diagnostics

    def test_success_retains_existing_isolation_and_uses_bounded_capture(self):
        stdout = b'{"steps":[],"tables":{}}'
        actual, record = self.invoke(AttachedProcess(stdout=stdout, stderr=b"a" * (MAX_DIAGNOSTIC + 10)))
        self.assertEqual(actual, stdout)
        self.assertEqual(record["stdout"]["captured_bytes"], len(stdout))
        self.assertEqual(record["stderr"]["observed_bytes"], MAX_DIAGNOSTIC + 10)
        self.assertEqual(record["stderr"]["captured_bytes"], MAX_DIAGNOSTIC)
        self.assertEqual(record["container_exit_code"], 0)
        create = self.commands.call_args_list[0].args
        for flag in ("--pull=never", "--network=none", "--read-only", "--memory=1g", "--cap-drop=ALL"):
            self.assertIn(flag, create)

    def test_timeout_is_distinct_from_process_exit_and_keeps_partial_length(self):
        _, record = self.invoke(AttachedProcess(stdout=b'{"partial":', timeout=True), "attach_timeout")
        self.assertTrue(record["timed_out"])
        self.assertEqual(record["process_exit_code"], -9)
        self.assertEqual(record["stdout"]["captured_bytes"], len(b'{"partial":'))
        self.assertGreaterEqual(record["attach_seconds"], 0)

    def test_start_failure_container_exit_oom_and_worker_error_are_distinct(self):
        for status, exit_code, oom, marker, expected in (
            ("created", 0, False, b"", "container_start_failed"),
            ("exited", 1, False, b"", "container_exit"),
            ("exited", 137, True, b"", "container_out_of_memory"),
            ("exited", 1, False, b"\nissue43-worker-error:ValueError\n", "worker_exception"),
            ("exited", 0, False, b"", "attach_exit"),
        ):
            with self.subTest(expected=expected):
                self.state.update(Status=status, ExitCode=exit_code, OOMKilled=oom)
                proc = AttachedProcess(code=max(1, exit_code), stderr=b"Authorization: Bearer SECRET" + marker)
                _, record = self.invoke(proc, expected)
                self.assertNotIn("SECRET", json.dumps(record))
                self.assertFalse(record["timed_out"])
                self.assertEqual(record["container_exit_code"], exit_code)
                if marker:
                    self.assertEqual(record["stderr"]["worker_error_type"], "ValueError")

    def test_missing_response_and_command_timeout(self):
        self.invoke(AttachedProcess(), "missing_output")
        self.commands.side_effect = subprocess.TimeoutExpired(["mock-docker"], 30, stderr=b"permission denied")
        root = SimpleNamespace(resolve=lambda: self.root)
        with self.assertRaisesRegex(DockerExecutionError, "docker_command_timeout"):
            self.validator._invoke(root, "--steps")
        record = self.validator.invocation_diagnostics
        self.assertEqual(record["stage"], "container_create")
        self.assertTrue(record["timed_out"])
        self.assertEqual(record["command_stderr"]["signals"], ["permission_denied"])

    def test_cleanup_does_not_replace_the_original_attach_error(self):
        def fail_cleanup(*args):
            if args[0] == "rm":
                raise OSError("cleanup")
            return self.docker(*args)

        self.commands.side_effect = fail_cleanup
        _, record = self.invoke(AttachedProcess(1), "attach_exit")
        self.assertTrue(record["cleanup_failed"])
        self.assertEqual(record["classification"], "attach_exit")


class SnapshotDiagnosticsTests(unittest.TestCase):
    def test_decoder_persists_safe_failure_evidence_without_replacing_earlier_snapshot(self):
        cases = (
            (b"", "missing_output", {}),
            (b'{"step":"Authorization: Bearer SECRET"', "malformed_output", {}),
            (b'{"steps":[{}],"tables":{"STAR_2025JUL":"SECRET"}}',
             "invalid_worker_payload", {"step_records": 1, "known_outputs": ["STAR_2025JUL"]}),
        )
        for payload, classification, partial in cases:
            with self.subTest(classification=classification), TemporaryDirectory() as tmp:
                root = Path(tmp)
                previous = root / "executions" / "previous"
                previous.mkdir(parents=True)
                previous.joinpath("validation.json").write_bytes(b"previous evidence")
                validator = StepDockerValidator.__new__(StepDockerValidator)
                validator.run_dir, validator.program = root, 2
                validator.outputs = ("STAR_2025JUL", "NATIONAL_AVERAGE_2025JUL")
                validator._stage_worker = Mock()
                validator._invoke = Mock(return_value=payload)
                history = Mock()
                with patch("src.step_docker._start_execution", return_value=("new", {})):
                    with self.assertRaisesRegex(DockerExecutionError, classification):
                        validator([], SimpleNamespace(snapshot={}), history, {}, {})
                entry = root / "executions" / "new" / "execution_failure.json"
                text = entry.read_text(encoding="utf-8")
                self.assertNotIn("SECRET", text)
                self.assertEqual(json.loads(text)["response_bytes"], len(payload))
                self.assertEqual(json.loads(text)["partial_output"], partial)
                self.assertEqual(history.record.call_args.args[0]["error"]["classification"], classification)
                self.assertEqual(previous.joinpath("validation.json").read_bytes(), b"previous evidence")
