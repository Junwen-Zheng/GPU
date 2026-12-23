from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

from compile_settings import COMPILE_OPTIONS


MATCH_FIELDS = (
    "shape", "dtype", "eps", "seed", "gpu", "compute_capability",
    "gpu_total_memory_bytes", "python_version", "platform", "torch_version",
    "cuda_build_version", "warmup_calls", "trials", "calls_per_trial", "timing_method",
)


def make_comparison(eager: dict, native: dict, triton: dict, compiled: dict | None = None) -> dict:
    records = (
        ("pytorch_eager_rmsnorm", eager),
        ("pytorch_native_rmsnorm", native),
        ("triton_rmsnorm", triton),
    )
    if compiled is not None:
        records += (("pytorch_compiled_rmsnorm", compiled),)
    for implementation, result in records:
        if result.get("implementation") != implementation:
            raise ValueError(f"Expected a {implementation} benchmark result.")
        if "num_warps" not in result:
            raise ValueError("Missing launch metadata: num_warps")
        num_warps = result["num_warps"]
        if implementation == "triton_rmsnorm":
            if type(num_warps) is not int or num_warps not in (1, 2, 4, 8):
                raise ValueError("Triton num_warps must be 1, 2, 4, or 8.")
        elif num_warps is not None:
            raise ValueError("PyTorch results must have num_warps=null.")
        if implementation == "pytorch_compiled_rmsnorm":
            options = result.get("compile_options")
            if (
                not isinstance(options, dict) or options.keys() != COMPILE_OPTIONS.keys()
                or any(
                    type(options[key]) is not type(value) or options[key] != value
                    for key, value in COMPILE_OPTIONS.items()
                )
            ):
                raise ValueError("Compiled benchmark has unexpected compiler options.")
            compiled_version, triton_version = result.get("triton_version"), triton.get("triton_version")
            if (
                not isinstance(compiled_version, str) or not compiled_version
                or not isinstance(triton_version, str) or compiled_version != triton_version
            ):
                raise ValueError("Compiled and Triton benchmarks must use the same Triton version.")
        for field in MATCH_FIELDS:
            if field not in result or field not in triton or result[field] != triton[field]:
                raise ValueError(f"Benchmark metadata does not match: {field}")
        if result.get("sampled_correctness") != "passed_against_cpu_float64_rms_norm":
            raise ValueError("All implementations must pass the correctness check.")
        latency = result.get("median_ms_per_call")
        if (
            isinstance(latency, bool) or not isinstance(latency, (int, float))
            or not math.isfinite(latency) or latency <= 0
        ):
            raise ValueError("Latency must be a finite positive number.")
    eager_speedup = eager["median_ms_per_call"] / triton["median_ms_per_call"]
    native_speedup = native["median_ms_per_call"] / triton["median_ms_per_call"]
    if any(not math.isfinite(value) or value <= 0 for value in (eager_speedup, native_speedup)):
        raise ValueError("Speedup must be a finite positive number.")
    comparison = {
        "shape": eager["shape"],
        "dtype": eager["dtype"],
        "num_warps": triton["num_warps"],
        "eager_ms": eager["median_ms_per_call"],
        "native_ms": native["median_ms_per_call"],
        "triton_ms": triton["median_ms_per_call"],
        "speedup_vs_eager": eager_speedup,
        "speedup_vs_native": native_speedup,
        "eager": eager,
        "native": native,
        "triton": triton,
    }
    if compiled is not None:
        speedup = compiled["median_ms_per_call"] / triton["median_ms_per_call"]
        if not math.isfinite(speedup) or speedup <= 0:
            raise ValueError("Compiled/Triton ratio must be a finite positive number.")
        comparison.update(
            compiled_ms=compiled["median_ms_per_call"],
            speedup_vs_compiled=speedup,
            compiled=compiled,
        )
    return comparison


def render_markdown(comparisons: list[dict]) -> str:
    include_compiled = any("compiled" in result for result in comparisons)
    if include_compiled and not all("compiled" in result for result in comparisons):
        raise ValueError("Cannot mix three-way and four-way comparison rows.")
    columns = ["Shape", "Dtype", "Triton warps", "Eager (ms)", "Native (ms)"]
    if include_compiled:
        columns.append("Compiled (ms)")
    columns.extend(["Triton (ms)", "Eager/Triton", "Native/Triton"])
    if include_compiled:
        columns.append("Compiled/Triton")
    lines = [
        "# RMSNorm comparison", "",
        "Times are median per-call trial averages with reused inputs.",
        "Ratios are baseline / Triton; below 1.0x means Triton is slower.", "",
        "| " + " | ".join(columns) + " |",
        "| --- | --- | " + " | ".join(["---:"] * (len(columns) - 2)) + " |",
    ]
    for result in comparisons:
        tokens, hidden = result["shape"]
        values = [
            f"{tokens} x {hidden}", result["dtype"], str(result["num_warps"]),
            f"{result['eager_ms']:.6f}", f"{result['native_ms']:.6f}",
        ]
        if include_compiled:
            values.append(f"{result['compiled_ms']:.6f}")
        values.extend([
            f"{result['triton_ms']:.6f}", f"{result['speedup_vs_eager']:.2f}x",
            f"{result['speedup_vs_native']:.2f}x",
        ])
        if include_compiled:
            values.append(f"{result['speedup_vs_compiled']:.2f}x")
        lines.append("| " + " | ".join(values) + " |")
    lines.extend(["", "Environment details and raw timings: `comparison.json`."])
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare eager, native PyTorch, and Triton RMSNorm.")
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 128, 1024])
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--num-warps", type=int, choices=(1, 2, 4, 8), default=4)
    parser.add_argument("--include-compiled", action="store_true", help="include the Inductor baseline")
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--calls-per-trial", type=int, default=50)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    counts = [*args.tokens, args.hidden, args.warmup, args.trials, args.calls_per_trial]
    if any(count <= 0 for count in counts):
        parser.error("Dimensions and iteration counts must be positive.")
    if args.hidden > 8192:
        parser.error("The Triton kernel supports hidden <= 8192.")
    args.output_dir = args.output_dir or Path(
        "results/compiled-comparison" if args.include_compiled else "results/comparison"
    )
    return args


def main() -> None:
    args = parse_args()
    benchmark = Path(__file__).resolve().with_name("benchmark.py")
    implementations = (
        ("eager", "native", "compiled", "triton") if args.include_compiled
        else ("eager", "native", "triton")
    )
    comparisons = []
    with tempfile.TemporaryDirectory(prefix="rmsnorm-compare-") as temporary:
        for case, tokens in enumerate(args.tokens):
            results = {}
            for implementation in implementations:
                output = Path(temporary) / f"{case}-{implementation}.json"
                command = [
                    sys.executable, str(benchmark), "--impl", implementation,
                    "--tokens", str(tokens), "--hidden", str(args.hidden),
                    "--dtype", args.dtype, "--warmup", str(args.warmup),
                    "--trials", str(args.trials),
                    "--calls-per-trial", str(args.calls_per_trial),
                    "--output", str(output),
                ]
                if implementation == "triton":
                    command.extend(["--num-warps", str(args.num_warps)])
                subprocess.run(command, check=True, cwd=benchmark.parent)
                result = json.loads(output.read_text(encoding="utf-8"))
                if not isinstance(result, dict):
                    raise ValueError(f"{implementation} benchmark must return a JSON object.")
                results[implementation] = result
            if results["triton"].get("num_warps") != args.num_warps:
                raise ValueError("Triton result does not match the requested num_warps.")
            comparisons.append(make_comparison(
                results["eager"], results["native"], results["triton"],
                compiled=results.get("compiled"),
            ))

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "comparison": (
            "pytorch_eager_native_compiled_vs_triton" if args.include_compiled
            else "pytorch_eager_native_vs_triton"
        ),
        "results": comparisons,
    }
    report_json = json.dumps(report, indent=2, allow_nan=False) + "\n"
    markdown = render_markdown(comparisons)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "comparison.json").write_text(report_json, encoding="utf-8")
    (args.output_dir / "comparison.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"Reports saved to {args.output_dir}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Comparison failed: {error}") from error
