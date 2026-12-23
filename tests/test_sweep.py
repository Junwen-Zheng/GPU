import copy
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import compare
from compare import make_comparison
import sweep


def comparison_report(num_warps, tokens=(1, 128), hidden=4096, dtype="float16",
                      warmup=25, trials=20, calls_per_trial=50):
    rows = []
    for index, count in enumerate(tokens):
        eager = {
            "implementation": "pytorch_eager_rmsnorm",
            "shape": [count, hidden], "dtype": dtype, "eps": 1e-5, "seed": 42,
            "gpu": "Test GPU", "compute_capability": [8, 0],
            "gpu_total_memory_bytes": 24 * 1024**3,
            "python_version": "3.12.16", "platform": "Linux",
            "torch_version": "2.6.0", "cuda_build_version": "12.1",
            "warmup_calls": warmup, "trials": trials, "calls_per_trial": calls_per_trial,
            "timing_method": "cuda_events_per_trial_divided_by_calls",
            "sampled_correctness": "passed_against_cpu_float64_rms_norm",
            "median_ms_per_call": 0.2, "triton_version": None, "num_warps": None,
        }
        native = copy.deepcopy(eager)
        native.update(implementation="pytorch_native_rmsnorm", median_ms_per_call=0.15)
        triton = copy.deepcopy(eager)
        timings = ((0.04, 0.02, 0.03, 0.05), (0.08, 0.06, 0.02, 0.04))
        triton.update(
            implementation="triton_rmsnorm", triton_version="3.0.0", num_warps=num_warps,
            median_ms_per_call=timings[index % 2][(1, 2, 4, 8).index(num_warps)],
        )
        rows.append(make_comparison(eager, native, triton))
    return {"comparison": "pytorch_eager_native_vs_triton", "results": rows}


def sweep_reports():
    return {num_warps: comparison_report(num_warps) for num_warps in (1, 2, 4, 8)}


def child_args(command):
    with patch.object(sys, "argv", command[1:]):
        return compare.parse_args()


def write_comparison_report(command, wrong_cases=False, **kwargs):
    args = child_args(command)
    tokens = [count + 1 for count in args.tokens] if wrong_cases else args.tokens
    report = comparison_report(
        args.num_warps, tokens, args.hidden, args.dtype,
        args.warmup, args.trials, args.calls_per_trial,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "comparison.json").write_text(json.dumps(report), encoding="utf-8")
    return subprocess.CompletedProcess(command, 0)


class SweepTests(unittest.TestCase):
    def test_winners_vary_by_shape(self):
        rows = sweep.summarize_sweep(sweep_reports())
        by_shape = {tuple(row["shape"]): row for row in rows}
        self.assertEqual(set(by_shape), {(1, 4096), (128, 4096)})
        first = by_shape[(1, 4096)]
        self.assertEqual(first["dtype"], "float16")
        self.assertEqual(first["fastest_observed_num_warps"], 2)
        self.assertEqual(first["triton_ms_by_num_warps"], {
            "1": 0.04, "2": 0.02, "4": 0.03, "8": 0.05,
        })
        self.assertEqual(by_shape[(128, 4096)]["fastest_observed_num_warps"], 4)

    def test_exact_ties_choose_lower_warps(self):
        reports = sweep_reports()
        for report in reports.values():
            row = report["results"][0]
            row["triton"]["median_ms_per_call"] = 0.02
            report["results"][0] = make_comparison(row["eager"], row["native"], row["triton"])
        rows = sweep.summarize_sweep(dict(reversed(list(reports.items()))))
        first = next(row for row in rows if row["shape"] == [1, 4096])
        self.assertEqual(first["fastest_observed_num_warps"], 1)

    def test_requires_exact_warp_configurations(self):
        for change in ("missing", "extra", "string_key"):
            with self.subTest(change=change):
                reports = sweep_reports()
                if change == "missing":
                    del reports[2]
                elif change == "extra":
                    reports[16] = comparison_report(4)
                else:
                    reports["2"] = reports.pop(2)
                with self.assertRaises(ValueError):
                    sweep.summarize_sweep(reports)

    def test_reported_warps_must_match_configuration(self):
        reports = sweep_reports()
        reports[2] = comparison_report(4)
        with self.assertRaises(ValueError):
            sweep.summarize_sweep(reports)

    def test_requires_comparison_report(self):
        reports = sweep_reports()
        reports[2]["comparison"] = "unknown"
        with self.assertRaises(ValueError):
            sweep.summarize_sweep(reports)

    def test_case_sets_must_match(self):
        for change in ("missing", "duplicate", "shape", "dtype"):
            with self.subTest(change=change):
                reports = sweep_reports()
                rows = reports[2]["results"]
                if change == "missing":
                    rows.pop()
                elif change == "duplicate":
                    rows.append(copy.deepcopy(rows[0]))
                else:
                    value = [2, 4096] if change == "shape" else "float32"
                    for key in ("eager", "native", "triton"):
                        rows[0][key][change] = value
                    rows[0] = make_comparison(rows[0]["eager"], rows[0]["native"], rows[0]["triton"])
                with self.assertRaises(ValueError):
                    sweep.summarize_sweep(reports)

    def test_raw_results_are_revalidated(self):
        for field, value in (("sampled_correctness", "failed"), ("median_ms_per_call", 0)):
            with self.subTest(field=field):
                reports = sweep_reports()
                reports[2]["results"][0]["native"][field] = value
                with self.assertRaises(ValueError):
                    sweep.summarize_sweep(reports)

    def test_metadata_must_match_between_configurations(self):
        replacements = {
            "eps": 1e-6, "seed": 43, "gpu": "Another GPU",
            "compute_capability": [9, 0], "gpu_total_memory_bytes": 48 * 1024**3,
            "python_version": "3.11.15", "platform": "Windows",
            "torch_version": "2.7.0", "cuda_build_version": "12.4",
            "warmup_calls": 50, "trials": 10, "calls_per_trial": 100,
            "timing_method": "wall_clock", "triton_version": "3.1.0",
        }
        for field, value in replacements.items():
            with self.subTest(field=field):
                reports = sweep_reports()
                row = reports[2]["results"][0]
                keys = ("triton",) if field == "triton_version" else ("eager", "native", "triton")
                for key in keys:
                    row[key][field] = value
                reports[2]["results"][0] = make_comparison(row["eager"], row["native"], row["triton"])
                with self.assertRaises(ValueError):
                    sweep.summarize_sweep(reports)

    def test_markdown_matrix(self):
        rows = sweep.summarize_sweep(sweep_reports())
        markdown = sweep.render_markdown(rows)
        self.assertIn("Fastest observed warps", markdown)
        for value in ("0.040000", "0.020000", "0.030000", "0.050000", "0.080000", "0.060000"):
            self.assertIn(value, markdown)
        table = [line.strip("|").split("|") for line in markdown.splitlines() if line.startswith("|")]
        winner_column = [cell.strip() for cell in table[0]].index("Fastest observed warps")
        self.assertEqual([row[winner_column].strip() for row in table[2:]], ["2", "4"])

    def test_cli_defaults(self):
        with patch.object(sys, "argv", ["sweep.py"]):
            args = sweep.parse_args()
        self.assertEqual(tuple(sweep.WARPS), (1, 2, 4, 8))
        self.assertEqual(args.tokens, [1, 128, 1024])
        self.assertEqual(args.output_dir, Path("results/warp-sweep"))

    def test_cli_rejects_invalid_dimensions(self):
        for arguments in (
            ["--tokens", "1", "1"], ["--tokens", "0"], ["--tokens", "-1"],
            ["--hidden", "8193"], ["--hidden", "0"], ["--warmup", "0"],
        ):
            with self.subTest(arguments=arguments):
                with (
                    patch.object(sys, "argv", ["sweep.py", *arguments]),
                    redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error,
                ):
                    sweep.parse_args()
                self.assertEqual(error.exception.code, 2)

    def test_main_forwards_settings_and_retains_raw_reports(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "reports"
            arguments = [
                "sweep.py", "--tokens", "3", "17", "--hidden", "127", "--dtype", "float32",
                "--warmup", "2", "--trials", "3", "--calls-per-trial", "4", "--output-dir", str(output),
            ]
            with (
                patch.object(sys, "argv", arguments),
                patch("sweep.subprocess.run", side_effect=write_comparison_report) as run,
                redirect_stdout(io.StringIO()),
            ):
                sweep.main()
            self.assertEqual(run.call_count, 4)
            settings = [child_args(call.args[0]) for call in run.call_args_list]
            self.assertEqual([args.num_warps for args in settings], [1, 2, 4, 8])
            self.assertEqual(len({args.output_dir for args in settings}), 4)
            for call, args in zip(run.call_args_list, settings):
                self.assertEqual(call.args[0][0], sys.executable)
                self.assertEqual(Path(call.args[0][1]), Path(sweep.__file__).with_name("compare.py"))
                self.assertIs(call.kwargs["check"], True)
                self.assertEqual(args.tokens, [3, 17])
                self.assertEqual((args.hidden, args.dtype), (127, "float32"))
                self.assertEqual((args.warmup, args.trials, args.calls_per_trial), (2, 3, 4))
                self.assertFalse(args.output_dir.exists())
            report = json.loads((output / "sweep.json").read_text(encoding="utf-8"))
            self.assertEqual(set(report), {"created_utc", "tested_num_warps", "results", "runs"})
            self.assertEqual(report["tested_num_warps"], [1, 2, 4, 8])
            self.assertEqual(report["runs"], [
                {"num_warps": num_warps, "report": comparison_report(num_warps, [3, 17], 127, "float32", 2, 3, 4)}
                for num_warps in (1, 2, 4, 8)
            ])
            self.assertEqual(
                (output / "sweep.md").read_text(encoding="utf-8"),
                sweep.render_markdown(report["results"]),
            )

    def test_main_rejects_cases_not_requested(self):
        def wrong_cases(command, **kwargs):
            return write_comparison_report(command, wrong_cases=True, **kwargs)

        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "reports"
            with (
                patch.object(sys, "argv", ["sweep.py", "--tokens", "3", "17", "--output-dir", str(output)]),
                patch("sweep.subprocess.run", side_effect=wrong_cases),
                self.assertRaises(ValueError),
            ):
                sweep.main()
            self.assertFalse(output.exists())

    def test_main_failure_preserves_reports(self):
        def fail_second_configuration(command, **kwargs):
            if child_args(command).num_warps == 2:
                raise subprocess.CalledProcessError(1, command)
            return write_comparison_report(command, **kwargs)

        for existing in (False, True):
            with self.subTest(existing=existing), TemporaryDirectory() as temporary:
                output = Path(temporary) / "reports"
                originals = {"sweep.json": '{"previous": true}\n', "sweep.md": "Previous run\n"}
                if existing:
                    output.mkdir()
                    for name, content in originals.items():
                        (output / name).write_text(content, encoding="utf-8")
                with (
                    patch.object(sys, "argv", ["sweep.py", "--output-dir", str(output)]),
                    patch("sweep.subprocess.run", side_effect=fail_second_configuration) as run,
                    self.assertRaises(subprocess.CalledProcessError),
                ):
                    sweep.main()
                self.assertEqual(run.call_count, 2)
                if existing:
                    for name, content in originals.items():
                        self.assertEqual((output / name).read_text(encoding="utf-8"), content)
                else:
                    self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
