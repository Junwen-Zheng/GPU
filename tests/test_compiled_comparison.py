import copy
from contextlib import redirect_stdout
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
from compile_settings import COMPILE_OPTIONS
from test_compare import result_triplet, write_benchmark_result


def result_quartet():
    eager, native, triton = result_triplet()
    compiled = copy.deepcopy(eager)
    compiled.update(
        implementation="pytorch_compiled_rmsnorm", median_ms_per_call=0.08,
        triton_version=triton["triton_version"], compile_options=copy.deepcopy(COMPILE_OPTIONS),
    )
    return eager, native, triton, compiled


def write_compiled_result(command, **kwargs):
    options = dict(zip(command[2::2], command[3::2]))
    if options["--impl"] != "compiled":
        return write_benchmark_result(command, **kwargs)
    compiled = result_quartet()[3]
    compiled.update(
        shape=[int(options["--tokens"]), int(options["--hidden"])], dtype=options["--dtype"],
        warmup_calls=int(options["--warmup"]), trials=int(options["--trials"]),
        calls_per_trial=int(options["--calls-per-trial"]),
    )
    Path(options["--output"]).write_text(json.dumps(compiled), encoding="utf-8")
    return subprocess.CompletedProcess(command, 0)


class CompiledComparisonTests(unittest.TestCase):
    def test_three_way_results_remain_unchanged(self):
        records = result_triplet()
        result = compare.make_comparison(*records)
        self.assertEqual(result, compare.make_comparison(*records, compiled=None))
        for key in ("compiled_ms", "compiled", "speedup_vs_compiled"):
            self.assertNotIn(key, result)
        markdown = compare.render_markdown([result])
        self.assertNotIn("Compiled (ms)", markdown)
        self.assertNotIn("Compiled/Triton", markdown)

    def test_compiled_ratio_and_raw_record(self):
        eager, native, triton, compiled = result_quartet()
        result = compare.make_comparison(eager, native, triton, compiled)
        original = compare.make_comparison(eager, native, triton)
        self.assertEqual({key: result[key] for key in original}, original)
        self.assertEqual(result["compiled_ms"], 0.08)
        self.assertEqual(result["compiled"], compiled)
        self.assertAlmostEqual(result["speedup_vs_compiled"], 0.8)

    def test_both_directions_of_compiled_ratio_are_preserved(self):
        for latency, ratio in ((0.05, 0.5), (0.2, 2.0)):
            with self.subTest(latency=latency):
                records = result_quartet()
                records[3]["median_ms_per_call"] = latency
                self.assertEqual(compare.make_comparison(*records)["speedup_vs_compiled"], ratio)

    def test_compiled_metadata_must_match(self):
        replacements = {
            "shape": [1024, 4097], "dtype": "float32", "eps": 1e-6, "seed": 43,
            "gpu": "Another GPU", "compute_capability": [9, 0],
            "gpu_total_memory_bytes": 48 * 1024**3, "python_version": "3.11.15",
            "platform": "Windows", "torch_version": "2.7.0", "cuda_build_version": "12.4",
            "warmup_calls": 50, "trials": 10, "calls_per_trial": 100,
            "timing_method": "wall_clock",
        }
        for field, value in replacements.items():
            with self.subTest(field=field):
                records = result_quartet()
                records[3][field] = value
                with self.assertRaises(ValueError):
                    compare.make_comparison(*records)

    def test_missing_compiled_fields_are_rejected(self):
        for field in result_quartet()[3]:
            with self.subTest(field=field):
                records = result_quartet()
                del records[3][field]
                with self.assertRaises(ValueError):
                    compare.make_comparison(*records)

    def test_requires_exact_compile_options_and_types(self):
        invalid = [None, [], "inductor", {}]
        for field, value in (
            ("backend", "eager"), ("mode", "reduce-overhead"),
            ("fullgraph", False), ("dynamic", True), ("fullgraph", 1), ("dynamic", 0),
        ):
            invalid.append({**COMPILE_OPTIONS, field: value})
        for field in COMPILE_OPTIONS:
            invalid.append({key: value for key, value in COMPILE_OPTIONS.items() if key != field})
        invalid.append({**COMPILE_OPTIONS, "extra": True})
        for options in invalid:
            with self.subTest(options=options):
                records = result_quartet()
                records[3]["compile_options"] = options
                with self.assertRaises(ValueError):
                    compare.make_comparison(*records)

    def test_compiler_versions_must_match_and_be_nonempty_strings(self):
        for value in (None, "", 3, True):
            with self.subTest(version=value):
                records = result_quartet()
                for index in (2, 3):
                    records[index]["triton_version"] = value
                with self.assertRaises(ValueError):
                    compare.make_comparison(*records)
        for index in (2, 3):
            with self.subTest(result=index):
                records = result_quartet()
                records[index]["triton_version"] = "3.1.0"
                with self.assertRaises(ValueError):
                    compare.make_comparison(*records)
                records = result_quartet()
                del records[index]["triton_version"]
                with self.assertRaises(ValueError):
                    compare.make_comparison(*records)

    def test_invalid_compiled_identity_correctness_and_warps(self):
        for field, value in (
            ("implementation", "unknown"), ("sampled_correctness", "failed"),
            ("num_warps", 1), ("num_warps", 4), ("num_warps", False),
        ):
            with self.subTest(field=field, value=value):
                records = result_quartet()
                records[3][field] = value
                with self.assertRaises(ValueError):
                    compare.make_comparison(*records)

    def test_invalid_compiled_latencies(self):
        for value in (0, -1, math.nan, math.inf, -math.inf, True, False, "0.08", None):
            with self.subTest(latency=value):
                records = result_quartet()
                records[3]["median_ms_per_call"] = value
                with self.assertRaises(ValueError):
                    compare.make_comparison(*records)

    def test_nonfinite_or_zero_compiled_ratio_is_rejected(self):
        for compiled_latency, triton_latency in ((1e308, 1e-308), (1e-308, 1e308)):
            with self.subTest(compiled=compiled_latency, triton=triton_latency):
                records = result_quartet()
                records[2]["median_ms_per_call"] = triton_latency
                records[3]["median_ms_per_call"] = compiled_latency
                with self.assertRaises(ValueError):
                    compare.make_comparison(*records)

    def test_four_way_markdown_columns(self):
        records = result_quartet()
        first = compare.make_comparison(*records)
        records[3]["median_ms_per_call"] = 0.2
        second = compare.make_comparison(*records)
        markdown = compare.render_markdown([first, second])
        rows = [line.strip("|").split("|") for line in markdown.splitlines() if line.startswith("|")]
        headers = [cell.strip() for cell in rows[0]]
        timing_column = headers.index("Compiled (ms)")
        ratio_column = headers.index("Compiled/Triton")
        self.assertEqual([row[timing_column].strip() for row in rows[2:]], ["0.080000", "0.200000"])
        self.assertEqual([row[ratio_column].strip() for row in rows[2:]], ["0.80x", "2.00x"])

    def test_markdown_rejects_mixed_comparisons(self):
        records = result_quartet()
        three_way = compare.make_comparison(*records[:3])
        four_way = compare.make_comparison(*records)
        for rows in ([three_way, four_way], [four_way, three_way]):
            with self.subTest(compiled_first="compiled" in rows[0]):
                with self.assertRaises(ValueError):
                    compare.render_markdown(rows)

    def test_cli_defaults_and_explicit_output(self):
        cases = (
            ([], False, Path("results/comparison")),
            (["--include-compiled"], True, Path("results/compiled-comparison")),
            (["--include-compiled", "--output-dir", "custom-output"], True, Path("custom-output")),
        )
        for arguments, included, output in cases:
            with self.subTest(arguments=arguments):
                with patch.object(sys, "argv", ["compare.py", *arguments]):
                    args = compare.parse_args()
                self.assertIs(args.include_compiled, included)
                self.assertEqual(args.output_dir, output)

    def test_main_forwards_compiled_run_and_retains_results(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "reports"
            arguments = [
                "compare.py", "--include-compiled", "--tokens", "3", "17", "--hidden", "127",
                "--dtype", "float32", "--warmup", "2", "--trials", "3",
                "--calls-per-trial", "4", "--num-warps", "8", "--output-dir", str(output),
            ]
            with (
                patch.object(sys, "argv", arguments),
                patch("compare.subprocess.run", side_effect=write_compiled_result) as run,
                redirect_stdout(io.StringIO()),
            ):
                compare.main()
            self.assertEqual(run.call_count, 8)
            runs, paths = [], []
            for call in run.call_args_list:
                command = call.args[0]
                options = dict(zip(command[2::2], command[3::2]))
                runs.append((options["--tokens"], options["--impl"]))
                paths.append(options["--output"])
                self.assertEqual(command[0], sys.executable)
                self.assertEqual(Path(command[1]), Path(compare.__file__).with_name("benchmark.py"))
                self.assertIs(call.kwargs["check"], True)
                for key, value in {
                    "--hidden": "127", "--dtype": "float32", "--warmup": "2",
                    "--trials": "3", "--calls-per-trial": "4",
                }.items():
                    self.assertEqual(options[key], value)
                if options["--impl"] == "triton":
                    self.assertEqual(options["--num-warps"], "8")
                else:
                    self.assertNotIn("--num-warps", options)
                self.assertNotIn("--include-compiled", options)
            self.assertEqual(runs, [
                (tokens, implementation)
                for tokens in ("3", "17") for implementation in ("eager", "native", "compiled", "triton")
            ])
            self.assertEqual(len(set(paths)), 8)
            self.assertTrue(all(not Path(path).exists() for path in paths))
            report = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
            self.assertEqual(report["comparison"], "pytorch_eager_native_compiled_vs_triton")
            self.assertEqual([row["shape"] for row in report["results"]], [[3, 127], [17, 127]])
            for row in report["results"]:
                self.assertAlmostEqual(row["speedup_vs_compiled"], 0.8)
                self.assertEqual(row["compiled_ms"], 0.08)
                self.assertEqual(row["compiled"]["compile_options"], COMPILE_OPTIONS)
                self.assertEqual(row["compiled"]["triton_version"], row["triton"]["triton_version"])
                self.assertIsNone(row["compiled"]["num_warps"])
            self.assertEqual(
                (output / "comparison.md").read_text(encoding="utf-8"),
                compare.render_markdown(report["results"]),
            )

    def test_main_compiled_failure_preserves_reports(self):
        def fail_compiled(command, **kwargs):
            if command[command.index("--impl") + 1] == "compiled":
                raise subprocess.CalledProcessError(1, command)
            return write_compiled_result(command, **kwargs)

        for existing in (False, True):
            with self.subTest(existing=existing), TemporaryDirectory() as temporary:
                output = Path(temporary) / "reports"
                originals = {"comparison.json": '{"previous": true}\n', "comparison.md": "Previous run\n"}
                if existing:
                    output.mkdir()
                    for name, content in originals.items():
                        (output / name).write_text(content, encoding="utf-8")
                arguments = ["compare.py", "--include-compiled", "--output-dir", str(output)]
                with (
                    patch.object(sys, "argv", arguments),
                    patch("compare.subprocess.run", side_effect=fail_compiled) as run,
                    self.assertRaises(subprocess.CalledProcessError),
                ):
                    compare.main()
                self.assertEqual(run.call_count, 3)
                if existing:
                    for name, content in originals.items():
                        self.assertEqual((output / name).read_text(encoding="utf-8"), content)
                else:
                    self.assertFalse(output.exists())

    def test_null_compiled_result_preserves_reports(self):
        def null_compiled(command, **kwargs):
            if command[command.index("--impl") + 1] == "compiled":
                output = Path(command[command.index("--output") + 1])
                output.write_text("null", encoding="utf-8")
                return subprocess.CompletedProcess(command, 0)
            return write_compiled_result(command, **kwargs)

        for existing in (False, True):
            with self.subTest(existing=existing), TemporaryDirectory() as temporary:
                output = Path(temporary) / "reports"
                originals = {"comparison.json": '{"previous": true}\n', "comparison.md": "Previous run\n"}
                if existing:
                    output.mkdir()
                    for name, content in originals.items():
                        (output / name).write_text(content, encoding="utf-8")
                arguments = ["compare.py", "--include-compiled", "--output-dir", str(output)]
                with (
                    patch.object(sys, "argv", arguments),
                    patch("compare.subprocess.run", side_effect=null_compiled) as run,
                    self.assertRaises(ValueError),
                ):
                    compare.main()
                self.assertEqual(run.call_count, 3)
                if existing:
                    for name, content in originals.items():
                        self.assertEqual((output / name).read_text(encoding="utf-8"), content)
                else:
                    self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
