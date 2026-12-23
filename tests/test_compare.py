import copy
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import compare
from compare import make_comparison, render_markdown


def result_triplet():
    eager = {
        "implementation": "pytorch_eager_rmsnorm",
        "shape": [1024, 4096],
        "dtype": "float16",
        "eps": 1e-5,
        "seed": 42,
        "gpu": "Test GPU",
        "compute_capability": [8, 0],
        "gpu_total_memory_bytes": 24 * 1024**3,
        "python_version": "3.12.16",
        "platform": "Linux",
        "torch_version": "2.6.0",
        "cuda_build_version": "12.1",
        "warmup_calls": 25,
        "trials": 20,
        "calls_per_trial": 50,
        "timing_method": "cuda_events_per_trial_divided_by_calls",
        "sampled_correctness": "passed_against_cpu_float64_rms_norm",
        "median_ms_per_call": 0.2,
        "triton_version": None,
        "num_warps": None,
    }
    native = copy.deepcopy(eager)
    native.update(implementation="pytorch_native_rmsnorm", median_ms_per_call=0.15)
    fused = copy.deepcopy(eager)
    fused.update(
        implementation="triton_rmsnorm", median_ms_per_call=0.1,
        triton_version="3.0.0", num_warps=4,
    )
    return eager, native, fused


def write_benchmark_result(command, **kwargs):
    options = dict(zip(command[2::2], command[3::2]))
    result = result_triplet()[("eager", "native", "triton").index(options["--impl"])]
    result.update(
        shape=[int(options["--tokens"]), int(options["--hidden"])],
        dtype=options["--dtype"],
        warmup_calls=int(options["--warmup"]),
        trials=int(options["--trials"]),
        calls_per_trial=int(options["--calls-per-trial"]),
    )
    if options["--impl"] == "triton":
        result["num_warps"] = int(options["--num-warps"])
    Path(options["--output"]).write_text(json.dumps(result), encoding="utf-8")
    return subprocess.CompletedProcess(command, 0)


class ComparisonTests(unittest.TestCase):
    def test_matching_results(self):
        eager, native, fused = result_triplet()
        comparison = make_comparison(eager, native, fused)
        self.assertEqual(comparison["shape"], [1024, 4096])
        self.assertEqual(comparison["dtype"], "float16")
        self.assertEqual(comparison["num_warps"], 4)
        self.assertEqual(comparison["eager_ms"], 0.2)
        self.assertEqual(comparison["native_ms"], 0.15)
        self.assertEqual(comparison["triton_ms"], 0.1)
        self.assertEqual(comparison["speedup_vs_eager"], 2.0)
        self.assertAlmostEqual(comparison["speedup_vs_native"], 1.5)
        self.assertEqual(comparison["eager"], eager)
        self.assertEqual(comparison["native"], native)
        self.assertEqual(comparison["triton"], fused)

    def test_slowdown_is_preserved(self):
        eager, native, fused = result_triplet()
        fused["median_ms_per_call"] = 0.4
        comparison = make_comparison(eager, native, fused)
        self.assertEqual(comparison["speedup_vs_eager"], 0.5)
        self.assertAlmostEqual(comparison["speedup_vs_native"], 0.375)

    def test_native_can_beat_triton_while_eager_does_not(self):
        eager, native, fused = result_triplet()
        native["median_ms_per_call"] = 0.05
        comparison = make_comparison(eager, native, fused)
        self.assertEqual(comparison["speedup_vs_eager"], 2.0)
        self.assertEqual(comparison["speedup_vs_native"], 0.5)

    def test_mismatched_metadata(self):
        replacements = {
            "shape": [1024, 4097],
            "dtype": "float32",
            "eps": 1e-6,
            "seed": 43,
            "gpu": "Another GPU",
            "compute_capability": [9, 0],
            "gpu_total_memory_bytes": 48 * 1024**3,
            "python_version": "3.11.15",
            "platform": "Windows",
            "torch_version": "2.7.0",
            "cuda_build_version": "12.4",
            "warmup_calls": 50,
            "trials": 10,
            "calls_per_trial": 100,
            "timing_method": "wall_clock",
        }
        for key, value in replacements.items():
            for index in (1, 2):
                with self.subTest(field=key, result=index):
                    records = result_triplet()
                    records[index][key] = value
                    with self.assertRaises(ValueError):
                        make_comparison(*records)

    def test_missing_metadata(self):
        fields = set(result_triplet()[0]) - {"triton_version"}
        for field in fields:
            for missing_from in (0, 1, 2, "all"):
                with self.subTest(field=field, missing_from=missing_from):
                    records = result_triplet()
                    for index, record in enumerate(records):
                        if missing_from in (index, "all"):
                            del record[field]
                    with self.assertRaises(ValueError):
                        make_comparison(*records)

    def test_wrong_implementation(self):
        for index in (0, 1, 2):
            with self.subTest(result=index):
                records = result_triplet()
                records[index]["implementation"] = "unknown"
                with self.assertRaises(ValueError):
                    make_comparison(*records)

    def test_failed_correctness(self):
        for index in (0, 1, 2):
            with self.subTest(result=index):
                records = result_triplet()
                records[index]["sampled_correctness"] = "failed"
                with self.assertRaises(ValueError):
                    make_comparison(*records)

    def test_invalid_latencies(self):
        for value in (0, -1, math.nan, math.inf, -math.inf, True, False, "0.1", None):
            for index in (0, 1, 2):
                with self.subTest(value=value, result=index):
                    records = result_triplet()
                    records[index]["median_ms_per_call"] = value
                    with self.assertRaises(ValueError):
                        make_comparison(*records)

    def test_supported_num_warps(self):
        for num_warps in (1, 2, 4, 8):
            with self.subTest(num_warps=num_warps):
                eager, native, fused = result_triplet()
                fused["num_warps"] = num_warps
                self.assertEqual(make_comparison(eager, native, fused)["num_warps"], num_warps)

    def test_invalid_num_warps(self):
        for index in (0, 1, 2):
            invalid = (None, -1, 0, 3, 16, True, False, 4.0, "4", math.nan)
            if index != 2:
                invalid = (0, 4, True, False, "4")
            for value in invalid:
                with self.subTest(result=index, num_warps=value):
                    records = result_triplet()
                    records[index]["num_warps"] = value
                    with self.assertRaises(ValueError):
                        make_comparison(*records)

    def test_markdown_table(self):
        eager, native, fused = result_triplet()
        faster = make_comparison(eager, native, fused)
        fused["median_ms_per_call"] = 0.4
        slower = make_comparison(eager, native, fused)
        markdown = render_markdown([faster, slower])
        for label in (
            "Shape", "Dtype", "Eager (ms)", "Native (ms)", "Triton (ms)",
            "Eager/Triton", "Native/Triton", "Triton warps",
        ):
            self.assertIn(label, markdown)
        for value in (
            "float16", "0.200000", "0.150000", "0.100000", "0.400000",
            "2.00x", "1.50x", "0.50x", "0.37x",
        ):
            self.assertIn(value, markdown)
        rows = [line.strip("|").split("|") for line in markdown.splitlines() if line.startswith("|")]
        warp_column = [cell.strip() for cell in rows[0]].index("Triton warps")
        for row in rows[2:]:
            self.assertEqual(row[warp_column].strip(), "4")

    def test_cli_defaults(self):
        with patch.object(sys, "argv", ["compare.py"]):
            args = compare.parse_args()
        self.assertEqual(args.num_warps, 4)
        self.assertEqual(args.output_dir, Path("results/comparison"))

    def test_cli_rejects_invalid_num_warps(self):
        for value in ("0", "3", "16"):
            with self.subTest(num_warps=value):
                with (
                    patch.object(sys, "argv", ["compare.py", "--num-warps", value]),
                    redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit) as error,
                ):
                    compare.parse_args()
                self.assertEqual(error.exception.code, 2)

    def test_main_forwards_settings_and_writes_reports(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "reports"
            arguments = [
                "compare.py", "--tokens", "3", "17", "--hidden", "127",
                "--dtype", "float32", "--warmup", "2", "--trials", "3",
                "--calls-per-trial", "4", "--num-warps", "8", "--output-dir", str(output),
            ]
            with (
                patch.object(sys, "argv", arguments),
                patch("compare.subprocess.run", side_effect=write_benchmark_result) as run,
                redirect_stdout(io.StringIO()),
            ):
                compare.main()
            self.assertEqual(run.call_count, 6)
            pairs = []
            for call in run.call_args_list:
                command = call.args[0]
                options = dict(zip(command[2::2], command[3::2]))
                pairs.append((options["--tokens"], options["--impl"]))
                for key, value in {
                    "--hidden": "127", "--dtype": "float32", "--warmup": "2",
                    "--trials": "3", "--calls-per-trial": "4",
                }.items():
                    self.assertEqual(options[key], value)
                if options["--impl"] == "triton":
                    self.assertEqual(options["--num-warps"], "8")
                else:
                    self.assertNotIn("--num-warps", options)
                self.assertEqual(command[0], sys.executable)
                self.assertEqual(Path(command[1]), Path(compare.__file__).with_name("benchmark.py"))
                self.assertEqual(call.kwargs, {"check": True, "cwd": Path(compare.__file__).parent})
            self.assertEqual(pairs, [
                ("3", "eager"), ("3", "native"), ("3", "triton"),
                ("17", "eager"), ("17", "native"), ("17", "triton"),
            ])
            report = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
            self.assertEqual(set(report), {"created_utc", "comparison", "results"})
            self.assertEqual(report["comparison"], "pytorch_eager_native_vs_triton")
            self.assertEqual([item["shape"] for item in report["results"]], [[3, 127], [17, 127]])
            self.assertEqual([item["speedup_vs_eager"] for item in report["results"]], [2.0, 2.0])
            for item in report["results"]:
                self.assertAlmostEqual(item["speedup_vs_native"], 1.5)
                self.assertEqual(item["num_warps"], 8)
            self.assertEqual(
                (output / "comparison.md").read_text(encoding="utf-8"),
                render_markdown(report["results"]),
            )

    def test_main_rejects_wrong_returned_num_warps(self):
        def wrong_setting(command, **kwargs):
            completed = write_benchmark_result(command, **kwargs)
            if command[command.index("--impl") + 1] == "triton":
                output = Path(command[command.index("--output") + 1])
                result = json.loads(output.read_text(encoding="utf-8"))
                result["num_warps"] = 4
                output.write_text(json.dumps(result), encoding="utf-8")
            return completed

        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "reports"
            arguments = ["compare.py", "--tokens", "3", "--num-warps", "8", "--output-dir", str(output)]
            with (
                patch.object(sys, "argv", arguments),
                patch("compare.subprocess.run", side_effect=wrong_setting),
                self.assertRaises(ValueError),
            ):
                compare.main()
            self.assertFalse(output.exists())

    def test_main_failure_preserves_reports(self):
        def fail_on_triton(command, **kwargs):
            if command[command.index("--impl") + 1] == "triton":
                raise subprocess.CalledProcessError(1, command)
            return write_benchmark_result(command, **kwargs)

        for existing in (False, True):
            with self.subTest(existing=existing), TemporaryDirectory() as temporary:
                output = Path(temporary) / "reports"
                originals = {"comparison.json": '{"previous": true}\n', "comparison.md": "Previous run\n"}
                if existing:
                    output.mkdir()
                    for name, content in originals.items():
                        (output / name).write_text(content, encoding="utf-8")
                with (
                    patch.object(sys, "argv", ["compare.py", "--output-dir", str(output)]),
                    patch("compare.subprocess.run", side_effect=fail_on_triton) as run,
                    self.assertRaises(subprocess.CalledProcessError),
                ):
                    compare.main()
                self.assertEqual(run.call_count, 3)
                command = run.call_args_list[0].args[0]
                self.assertEqual(command[command.index("--tokens") + 1], "1")
                if existing:
                    for name, content in originals.items():
                        self.assertEqual((output / name).read_text(encoding="utf-8"), content)
                else:
                    self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
