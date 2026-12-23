import ast
from contextlib import redirect_stdout
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch
import uuid
import zipfile


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/gpu_run.ipynb"


def notebook_data():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def cell_source(cell):
    return "".join(cell["source"])


def flag_path(command, flag):
    return Path(command[command.index(flag) + 1])


class InterruptedOutput(io.StringIO):
    def __next__(self):
        if self.tell():
            raise KeyboardInterrupt("fixture interruption")
        return super().__next__()


class FakeProcess:
    def __init__(self, command, return_code, interrupted=False, term_timeout=False):
        self.args = command
        output = InterruptedOutput if interrupted else io.StringIO
        self.stdout = output(f"fixture output: {Path(command[1]).name}\n")
        self.returncode = return_code
        self.pid = 23456
        self.term_timeout = term_timeout
        self.wait_timeouts = []

    def wait(self, timeout=None):
        self.wait_timeouts.append(timeout)
        if self.term_timeout and timeout is not None:
            raise subprocess.TimeoutExpired(self.args, timeout)
        return self.returncode


def run_measurements(project, validation_status="passed", validation_return_code=0,
                     gpu_trace=True, interrupt_script=None, term_timeout=False):
    project.mkdir()
    processes = []
    namespace = {
        "Path": Path, "datetime": datetime, "timezone": timezone, "uuid": uuid,
        "json": json, "shutil": shutil, "subprocess": subprocess, "os": os, "signal": signal,
        "PROJECT": project, "PYTHON": Path(sys.executable), "SOURCE_REF": "fixture-revision",
    }

    def write_json(path, value):
        path.resolve().relative_to(project.parent.resolve())
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    def popen(command, **kwargs):
        script = Path(command[1]).name
        return_code = 0
        if script == "validate_gpu.py":
            write_json(flag_path(command, "--output"), {"status": validation_status})
            return_code = validation_return_code
        elif script == "compare.py":
            write_json(flag_path(command, "--output-dir") / "comparison.json", {"results": []})
        elif script == "sweep.py":
            write_json(flag_path(command, "--output-dir") / "sweep.json", {"results": []})
        elif script == "benchmark.py":
            category = "kernel" if gpu_trace else "cpu_op"
            write_json(flag_path(command, "--trace"), {"traceEvents": [{"cat": category}]})
        else:
            raise AssertionError(f"Unexpected child command: {command}")
        process = FakeProcess(command, return_code, script == interrupt_script, term_timeout)
        processes.append(process)
        return process

    source = cell_source(next(cell for cell in notebook_data()["cells"] if cell["id"] == "measurements"))
    error = None
    with (
        patch.object(subprocess, "Popen", side_effect=popen) as process,
        patch.object(os, "killpg", create=True) as killpg,
        redirect_stdout(io.StringIO()),
    ):
        try:
            exec(compile(source, str(NOTEBOOK) + ":measurements", "exec"), namespace)
        except RuntimeError as failure:
            error = failure
    namespace["_fixture_processes"] = processes
    namespace["_fixture_signals"] = killpg.call_args_list
    return namespace, process.call_args_list, error


class ColabNotebookTests(unittest.TestCase):
    def check_bundle(self, namespace, calls):
        run_directory = namespace["RUN_DIRECTORY"]
        bundle = namespace["BUNDLE"]
        self.assertEqual(run_directory, namespace["PROJECT"] / "results" / namespace["RUN_ID"])
        self.assertEqual(bundle, namespace["PROJECT"].parent / f"rmsnorm-results-{namespace['RUN_ID']}.zip")
        report = json.loads((run_directory / "run-info.json").read_text(encoding="utf-8"))
        self.assertEqual(report["source_revision"], namespace["SOURCE_REF"])
        with zipfile.ZipFile(bundle) as archive:
            self.assertIsNone(archive.testzip())
            self.assertIn("run-info.json", archive.namelist())
            self.assertEqual(json.loads(archive.read("run-info.json")), report)
            logs = "\n".join(
                archive.read(name).decode("utf-8")
                for name in archive.namelist() if name.endswith(".log")
            )
            for call in calls:
                self.assertIn(f"fixture output: {Path(call.args[0][1]).name}", logs)
        return report

    def test_notebook_schema_and_plain_python_cells(self):
        notebook = notebook_data()
        self.assertEqual((notebook["nbformat"], notebook["nbformat_minor"]), (4, 5))
        self.assertIsInstance(notebook["metadata"], dict)
        cells = notebook["cells"]
        ids = [cell["id"] for cell in cells]
        self.assertEqual(len(ids), len(set(ids)))
        code = []
        for cell in cells:
            self.assertRegex(cell["id"], r"^[A-Za-z0-9_-]{1,64}$")
            self.assertIsInstance(cell["metadata"], dict)
            self.assertIn(cell["cell_type"], ("code", "markdown"))
            self.assertTrue(cell_source(cell).strip())
            if cell["cell_type"] == "code":
                code.append(cell["id"])
                self.assertEqual(cell["outputs"], [])
                self.assertIsNone(cell["execution_count"])
                ast.parse(cell_source(cell), filename=f"{NOTEBOOK}:{cell['id']}")
        self.assertEqual(code, ["hardware", "setup", "measurements", "download"])

    def test_measurement_pipeline_writes_passed_bundle(self):
        with TemporaryDirectory() as temporary:
            namespace, calls, error = run_measurements(Path(temporary) / "project")
            self.assertIsNone(error)
            self.assertEqual(len(calls), 4)
            commands = [call.args[0] for call in calls]
            self.assertEqual([Path(command[1]).name for command in commands], [
                "validate_gpu.py", "compare.py", "sweep.py", "benchmark.py",
            ])
            for call in calls:
                self.assertEqual(call.args[0][0], str(namespace["PYTHON"]))
                self.assertEqual(call.kwargs["cwd"], namespace["PROJECT"])
                self.assertEqual(call.kwargs["stdout"], subprocess.PIPE)
                self.assertEqual(call.kwargs["stderr"], subprocess.STDOUT)
                self.assertIs(call.kwargs["text"], True)
                self.assertIs(call.kwargs["start_new_session"], True)
            self.assertIn("--include-compiled", commands[1])
            self.assertEqual(commands[3][commands[3].index("--impl") + 1], "triton")
            self.assertIn("--profile", commands[3])
            paths = [
                flag_path(commands[0], "--output"), flag_path(commands[1], "--output-dir"),
                flag_path(commands[2], "--output-dir"), flag_path(commands[3], "--trace"),
            ]
            self.assertEqual(len(set(paths)), 4)
            for path in paths:
                self.assertTrue(path.is_relative_to(namespace["RUN_DIRECTORY"]))
            report = self.check_bundle(namespace, calls)
            self.assertEqual(report["status"], "passed")
            self.assertEqual([stage["name"] for stage in report["stages"]], [
                "validation", "comparison", "sweep", "profile",
            ])
            self.assertEqual([stage["status"] for stage in report["stages"]], ["passed"] * 4)
            with zipfile.ZipFile(namespace["BUNDLE"]) as archive:
                expected = [paths[0], paths[1] / "comparison.json", paths[2] / "sweep.json", paths[3]]
                for path in expected:
                    self.assertIn(str(path.relative_to(namespace["RUN_DIRECTORY"])), archive.namelist())

    def test_validation_failure_stops_pipeline_and_keeps_bundle(self):
        for status, return_code in (("failed", 0), ("passed", 3)):
            with self.subTest(status=status, return_code=return_code), TemporaryDirectory() as temporary:
                namespace, calls, error = run_measurements(
                    Path(temporary) / "project", validation_status=status,
                    validation_return_code=return_code,
                )
                self.assertIsInstance(error, RuntimeError)
                self.assertEqual(len(calls), 1)
                report = self.check_bundle(namespace, calls)
                self.assertEqual(report["status"], "failed")
                self.assertTrue(report["error"])
                self.assertEqual(report["stages"], [{"name": "validation", "status": "failed"}])

    def test_cpu_only_trace_is_rejected_and_archived(self):
        with TemporaryDirectory() as temporary:
            namespace, calls, error = run_measurements(Path(temporary) / "project", gpu_trace=False)
            self.assertIsInstance(error, RuntimeError)
            self.assertEqual(len(calls), 4)
            report = self.check_bundle(namespace, calls)
            self.assertEqual(report["status"], "failed")
            self.assertIn("GPU kernel", report["error"])
            self.assertEqual([stage["status"] for stage in report["stages"]], [
                "passed", "passed", "passed", "failed",
            ])
            trace = flag_path(calls[-1].args[0], "--trace")
            with zipfile.ZipFile(namespace["BUNDLE"]) as archive:
                stored = json.loads(archive.read(str(trace.relative_to(namespace["RUN_DIRECTORY"]))))
                self.assertEqual(stored["traceEvents"], [{"cat": "cpu_op"}])

    def test_interrupt_stops_child_group_and_keeps_diagnostics(self):
        for term_timeout in (False, True):
            with self.subTest(term_timeout=term_timeout), TemporaryDirectory() as temporary:
                namespace, calls, error = run_measurements(
                    Path(temporary) / "project", interrupt_script="compare.py", term_timeout=term_timeout,
                )
                self.assertIsInstance(error, RuntimeError)
                self.assertEqual(len(calls), 2)
                child = namespace["_fixture_processes"][-1]
                signals = [call(child.pid, signal.SIGTERM)]
                if term_timeout:
                    signals.append(call(child.pid, signal.SIGKILL))
                self.assertEqual(namespace["_fixture_signals"], signals)
                self.assertEqual(child.wait_timeouts, [5, None] if term_timeout else [5])
                self.assertTrue(child.stdout.closed)
                report = self.check_bundle(namespace, calls)
                self.assertEqual(report["status"], "interrupted")
                self.assertIn("KeyboardInterrupt", report["error"])
                self.assertEqual(report["stages"], [
                    {"name": "validation", "status": "passed"},
                    {"name": "comparison", "status": "interrupted"},
                ])


if __name__ == "__main__":
    unittest.main()
