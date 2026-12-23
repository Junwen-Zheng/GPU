import ast
from contextlib import redirect_stdout
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch
import uuid
import zipfile


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/confirm_warps.ipynb"
ORIGINAL = NOTEBOOK.with_name("gpu_run.ipynb")
ENVIRONMENT = {
    "python_version": "3.13.18", "platform": "fixture-linux",
    "torch_version": "2.6.0+cu124", "triton_version": "3.2.0",
    "cuda_build_version": "12.4", "gpu": "Tesla T4", "compute_capability": [7, 5],
    "gpu_total_memory_bytes": 15637086208,
}
TIMINGS = {
    4: [0.080, 0.084, 0.076, 0.090, 0.072, 0.088],
    8: [0.078, 0.086, 0.075, 0.087, 0.073, 0.088],
}


def code_cell(path, cell_id):
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    return "".join(next(cell["source"] for cell in cells if cell["id"] == cell_id))


def flag_value(command, flag):
    return command[command.index(flag) + 1]


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


class InterruptedOutput(io.StringIO):
    def __next__(self):
        if self.tell():
            raise KeyboardInterrupt("fixture interruption")
        return super().__next__()


class FakeProcess:
    def __init__(self, command, index, return_code=0, interrupted=False, term_timeout=False):
        self.args = command
        output = InterruptedOutput if interrupted else io.StringIO
        self.stdout = output(f"fixture child {index}\n")
        self.returncode = return_code
        self.pid = 23000 + index
        self.term_timeout = term_timeout
        self.wait_timeouts = []

    def wait(self, timeout=None):
        self.wait_timeouts.append(timeout)
        if timeout is not None and self.term_timeout:
            raise subprocess.TimeoutExpired(self.args, timeout)
        return self.returncode


def run_confirmation(project, validation_update=None, validation_return_code=0,
                     mutate_record=None, interrupt_child=None, term_timeout=False):
    project.mkdir()
    source_names = ("rmsnorm.py", "rmsnorm_triton.py", "compile_settings.py", "tests/test_rmsnorm.py")
    source_hashes = {}
    for name in source_names:
        path = project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"fixture source {name}\n", encoding="utf-8")
        source_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    validation = {
        "status": "passed", "tests_run": 4, "environment": dict(ENVIRONMENT),
        "passed_tests": [f"test_rmsnorm.RMSNormTests.{name}" for name in (
            "test_cuda", "test_native_cuda", "test_compiled_cuda", "test_triton",
        )],
        "source_sha256": source_hashes, "failures": [], "errors": [], "skipped": [],
        "expected_failures": [], "unexpected_successes": [],
    }
    validation.update(validation_update or {})
    namespace = {
        "Path": Path, "datetime": datetime, "timezone": timezone, "uuid": uuid,
        "json": json, "shutil": shutil, "subprocess": subprocess, "os": os, "signal": signal,
        "PROJECT": project, "PYTHON": Path(sys.executable), "SOURCE_REF": "fixture-revision",
    }
    processes = []
    raw_records = []

    def popen(command, **kwargs):
        index = len(processes)
        script = Path(command[1]).name
        output = Path(flag_value(command, "--output"))
        output.resolve().relative_to(project.parent.resolve())
        return_code = 0
        if script == "validate_gpu.py":
            write_json(output, validation)
            return_code = validation_return_code
        elif script == "benchmark.py":
            warps = int(flag_value(command, "--num-warps"))
            pair = len(raw_records) // 2
            median = TIMINGS[warps][pair]
            samples = [median] * 20
            record = {
                **ENVIRONMENT, "implementation": "triton_rmsnorm", "compile_options": None,
                "num_warps": warps, "shape": [1024, 4096], "dtype": "float16", "eps": 1e-5,
                "seed": 42, "warmup_calls": 25, "trials": 20, "calls_per_trial": 50,
                "timing_method": "cuda_events_per_trial_divided_by_calls",
                "sampled_correctness": "passed_against_cpu_float64_rms_norm",
                "median_ms_per_call": median, "min_ms_per_call": median,
                "max_ms_per_call": median, "trial_ms_per_call": samples,
                "created_utc": "2020-01-01T00:00:00+00:00",
            }
            if mutate_record:
                mutate_record(record)
            raw_records.append((output, record))
            write_json(output, record)
        else:
            raise AssertionError(f"Unexpected child script: {script}")
        process = FakeProcess(command, index, return_code, index == interrupt_child, term_timeout)
        processes.append(process)
        return process

    error = None
    with (
        patch.object(subprocess, "Popen", side_effect=popen) as popen_mock,
        patch.object(os, "killpg", create=True) as killpg,
        redirect_stdout(io.StringIO()),
    ):
        try:
            exec(compile(code_cell(NOTEBOOK, "confirmation"), str(NOTEBOOK), "exec"), namespace)
        except RuntimeError as failure:
            error = failure
    return namespace, popen_mock.call_args_list, processes, killpg.call_args_list, raw_records, error


class WarpConfirmationTests(unittest.TestCase):
    def check_bundle(self, namespace, calls, raw_records):
        directory = namespace["RUN_DIRECTORY"]
        self.assertTrue(directory.is_relative_to(namespace["PROJECT"] / "results"))
        self.assertEqual(namespace["BUNDLE"].parent, namespace["PROJECT"].parent)
        report = json.loads((directory / "run-info.json").read_text(encoding="utf-8"))
        self.assertEqual(report["source_revision"], namespace["SOURCE_REF"])
        with zipfile.ZipFile(namespace["BUNDLE"]) as archive:
            self.assertIsNone(archive.testzip())
            self.assertEqual(json.loads(archive.read("run-info.json")), report)
            logs = "".join(archive.read(name).decode("utf-8") for name in archive.namelist() if name.endswith(".log"))
            for index in range(len(calls)):
                self.assertIn(f"fixture child {index}\n", logs)
            for output, _ in raw_records:
                name = output.relative_to(directory).as_posix()
                self.assertEqual(archive.read(name), output.read_bytes())
        return report

    def test_notebook_cells_are_plain_python_and_reuse_pinned_setup(self):
        data = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        self.assertEqual((data["nbformat"], data["nbformat_minor"]), (4, 5))
        ids = [cell["id"] for cell in data["cells"]]
        self.assertEqual(len(ids), len(set(ids)))
        code_ids = []
        for cell in data["cells"]:
            if cell["cell_type"] == "code":
                code_ids.append(cell["id"])
                self.assertIsNone(cell["execution_count"])
                self.assertEqual(cell["outputs"], [])
                ast.parse("".join(cell["source"]), filename=cell["id"])
        self.assertEqual(code_ids, ["hardware", "setup", "confirmation", "download"])
        for cell_id in ("hardware", "setup"):
            self.assertEqual(code_cell(NOTEBOOK, cell_id), code_cell(ORIGINAL, cell_id))

    def test_balanced_pairs_retain_all_records_and_report_mixed_results(self):
        with TemporaryDirectory() as temporary:
            namespace, calls, processes, signals, raw_records, error = run_confirmation(Path(temporary) / "project")
            self.assertIsNone(error)
            self.assertEqual(len(calls), 13)
            self.assertEqual(Path(calls[0].args[0][1]).name, "validate_gpu.py")
            benchmark_calls = calls[1:]
            self.assertEqual([int(flag_value(c.args[0], "--num-warps")) for c in benchmark_calls], [4, 8, 8, 4] * 3)
            for invocation in calls:
                self.assertEqual(invocation.args[0][0], str(namespace["PYTHON"]))
                self.assertEqual(invocation.kwargs["cwd"], namespace["PROJECT"])
                self.assertEqual(invocation.kwargs["stdout"], subprocess.PIPE)
                self.assertEqual(invocation.kwargs["stderr"], subprocess.STDOUT)
                self.assertIs(invocation.kwargs["start_new_session"], True)
            for invocation in benchmark_calls:
                command = invocation.args[0]
                self.assertEqual(Path(command[1]).name, "benchmark.py")
                for flag, value in (
                    ("--impl", "triton"), ("--tokens", "1024"), ("--hidden", "4096"),
                    ("--dtype", "float16"), ("--warmup", "25"), ("--trials", "20"),
                    ("--calls-per-trial", "50"),
                ):
                    self.assertEqual(flag_value(command, flag), value)
            self.assertEqual(len({flag_value(c.args[0], "--output") for c in calls}), 13)
            self.assertEqual(signals, [])
            self.assertTrue(all(process.stdout.closed for process in processes))
            self.assertEqual(self.check_bundle(namespace, calls, raw_records)["status"], "passed")
            report = json.loads((namespace["RUN_DIRECTORY"] / "confirmation.json").read_text())
            self.assertEqual(report["status"], "passed")
            self.assertEqual(report["source_revision"], namespace["SOURCE_REF"])
            self.assertEqual([pair["order"] for pair in report["pairs"]], [[4, 8], [8, 4]] * 3)
            ratios = [four / eight for four, eight in zip(TIMINGS[4], TIMINGS[8])]
            for pair, ratio in zip(report["pairs"], ratios):
                self.assertAlmostEqual(pair["ratio_four_over_eight"], ratio)
            summary = report["summary"]
            self.assertEqual(summary["pair_count"], 6)
            self.assertAlmostEqual(summary["median_ratio_four_over_eight"], statistics.median(ratios))
            self.assertAlmostEqual(summary["min_ratio_four_over_eight"], min(ratios))
            self.assertAlmostEqual(summary["max_ratio_four_over_eight"], max(ratios))
            self.assertEqual((summary["eight_warp_wins"], summary["four_warp_wins"], summary["ties"]), (3, 2, 1))
            self.assertNotIn("winner", summary)
            with zipfile.ZipFile(namespace["BUNDLE"]) as archive:
                self.assertEqual(json.loads(archive.read("confirmation.json")), report)
                self.assertIn("confirmation.md", archive.namelist())

    def test_invalid_validation_stops_before_benchmarks(self):
        cases = (
            ({"status": "failed"}, 0), ({"tests_run": 3}, 0), ({"skipped": ["fixture skip"]}, 0),
            ({"source_sha256": {}}, 0), ({}, 2),
        )
        for update, return_code in cases:
            with self.subTest(update=update, return_code=return_code), TemporaryDirectory() as temporary:
                namespace, calls, _, _, records, error = run_confirmation(
                    Path(temporary) / "project", validation_update=update,
                    validation_return_code=return_code,
                )
                self.assertIsInstance(error, RuntimeError)
                self.assertEqual(len(calls), 1)
                self.assertEqual(self.check_bundle(namespace, calls, records)["status"], "failed")
                self.assertFalse((namespace["RUN_DIRECTORY"] / "confirmation.json").exists())

    def test_wrong_metadata_or_raw_summaries_keep_failed_diagnostics(self):
        changes = (
            ("gpu", "different GPU"), ("dtype", "float32"), ("num_warps", True),
            ("median_ms_per_call", 0.5), ("min_ms_per_call", 0.001),
            ("trial_ms_per_call", [0.08] * 19), ("trial_ms_per_call", [float("nan")] * 20),
        )
        for field, value in changes:
            with self.subTest(field=field, value=value), TemporaryDirectory() as temporary:
                namespace, calls, _, _, records, error = run_confirmation(
                    Path(temporary) / "project", mutate_record=lambda record: record.update({field: value}),
                )
                self.assertIsInstance(error, RuntimeError)
                self.assertEqual(len(calls), 2)
                self.assertEqual(self.check_bundle(namespace, calls, records)["status"], "failed")
                self.assertFalse((namespace["RUN_DIRECTORY"] / "confirmation.json").exists())

    def test_interrupt_cleans_child_group_and_preserves_partial_run(self):
        for timeout in (False, True):
            with self.subTest(timeout=timeout), TemporaryDirectory() as temporary:
                namespace, calls, processes, signals, records, error = run_confirmation(
                    Path(temporary) / "project", interrupt_child=2, term_timeout=timeout,
                )
                self.assertIsInstance(error, RuntimeError)
                self.assertEqual(len(calls), 3)
                child = processes[-1]
                expected_signals = [call(child.pid, signal.SIGTERM)]
                if timeout:
                    expected_signals.append(call(child.pid, signal.SIGKILL))
                self.assertEqual(signals, expected_signals)
                self.assertEqual(child.wait_timeouts, [5, None] if timeout else [5])
                self.assertTrue(child.stdout.closed)
                report = self.check_bundle(namespace, calls, records)
                self.assertEqual(report["status"], "interrupted")
                self.assertIn("KeyboardInterrupt", report["error"])
                self.assertFalse((namespace["RUN_DIRECTORY"] / "confirmation.json").exists())


if __name__ == "__main__":
    unittest.main()
