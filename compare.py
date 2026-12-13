import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile


MATCH_FIELDS = (
    "shape", "dtype", "eps", "seed", "gpu", "compute_capability",
    "gpu_total_memory_bytes", "python_version", "platform", "torch_version",
    "cuda_build_version", "warmup_calls", "trials", "calls_per_trial", "timing_method",
)


def make_comparison(eager: dict, triton: dict) -> dict:
    if eager.get("implementation") != "pytorch_eager_rmsnorm":
        raise ValueError("Expected an eager benchmark result.")
    if triton.get("implementation") != "triton_rmsnorm":
        raise ValueError("Expected a Triton benchmark result.")
    for field in MATCH_FIELDS:
        if field not in eager or field not in triton or eager[field] != triton[field]:
            raise ValueError(f"Benchmark metadata does not match: {field}")
    for result in (eager, triton):
        if result.get("sampled_correctness") != "passed_against_cpu_float64_rms_norm":
            raise ValueError("Both implementations must pass the correctness check.")
        latency = result.get("median_ms_per_call")
        if (
            isinstance(latency, bool) or not isinstance(latency, (int, float))
            or not math.isfinite(latency) or latency <= 0
        ):
            raise ValueError("Latency must be a finite positive number.")
    speedup = eager["median_ms_per_call"] / triton["median_ms_per_call"]
    if not math.isfinite(speedup) or speedup <= 0:
        raise ValueError("Speedup must be a finite positive number.")
    return {
        "shape": eager["shape"],
        "dtype": eager["dtype"],
        "eager_ms": eager["median_ms_per_call"],
        "triton_ms": triton["median_ms_per_call"],
        "speedup": speedup,
        "eager": eager,
        "triton": triton,
    }


def render_markdown(comparisons: list[dict]) -> str:
    lines = [
        "# RMSNorm comparison", "",
        "Times are median per-call trial averages with reused inputs.",
        "Speedup = eager / Triton; below 1.0x means Triton is slower.", "",
        "| Shape | Dtype | Eager (ms) | Triton (ms) | Speedup |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for result in comparisons:
        tokens, hidden = result["shape"]
        lines.append(
            f"| {tokens} x {hidden} | {result['dtype']} | "
            f"{result['eager_ms']:.6f} | {result['triton_ms']:.6f} | "
            f"{result['speedup']:.2f}x |"
        )
    lines.extend(["", "Environment details and raw timings: `comparison.json`."])
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare eager and Triton RMSNorm.")
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 128, 1024])
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--calls-per-trial", type=int, default=50)
    parser.add_argument("--output-dir", type=Path, default=Path("results/day03"))
    args = parser.parse_args()
    counts = [*args.tokens, args.hidden, args.warmup, args.trials, args.calls_per_trial]
    if any(count <= 0 for count in counts):
        parser.error("Dimensions and iteration counts must be positive.")
    if args.hidden > 8192:
        parser.error("The Triton kernel supports hidden <= 8192.")
    return args


def main() -> None:
    args = parse_args()
    benchmark = Path(__file__).resolve().with_name("benchmark.py")
    comparisons = []
    with tempfile.TemporaryDirectory(prefix="rmsnorm-compare-") as temporary:
        for case, tokens in enumerate(args.tokens):
            results = {}
            for implementation in ("eager", "triton"):
                output = Path(temporary) / f"{case}-{implementation}.json"
                command = [
                    sys.executable, str(benchmark), "--impl", implementation,
                    "--tokens", str(tokens), "--hidden", str(args.hidden),
                    "--dtype", args.dtype, "--warmup", str(args.warmup),
                    "--trials", str(args.trials),
                    "--calls-per-trial", str(args.calls_per_trial),
                    "--output", str(output),
                ]
                subprocess.run(command, check=True, cwd=benchmark.parent)
                results[implementation] = json.loads(output.read_text(encoding="utf-8"))
            comparisons.append(make_comparison(results["eager"], results["triton"]))

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "comparison": "pytorch_eager_vs_triton",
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
