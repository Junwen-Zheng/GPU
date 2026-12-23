import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from compare import MATCH_FIELDS, make_comparison


WARPS = (1, 2, 4, 8)


def summarize_sweep(reports: dict[int, dict]) -> list[dict]:
    if set(reports) != set(WARPS) or any(type(value) is not int for value in reports):
        raise ValueError("Expected one report for each warp count: 1, 2, 4, 8.")
    cases_by_warp = {}
    for num_warps in WARPS:
        report = reports[num_warps]
        if report.get("comparison") != "pytorch_eager_native_vs_triton":
            raise ValueError("Unexpected comparison report.")
        if not isinstance(report.get("results"), list) or not report["results"]:
            raise ValueError("Each report must contain benchmark results.")
        cases = {}
        for row in report["results"]:
            current = make_comparison(
                row.get("eager", {}), row.get("native", {}), row.get("triton", {})
            )
            if current["num_warps"] != num_warps:
                raise ValueError("Report does not match its warp count.")
            shape, dtype = current["shape"], current["dtype"]
            if (
                not isinstance(shape, list) or len(shape) != 2
                or any(type(size) is not int or size <= 0 for size in shape)
                or dtype not in ("float16", "float32")
            ):
                raise ValueError("Invalid benchmark shape or dtype.")
            case = (shape[0], shape[1], dtype)
            if case in cases:
                raise ValueError("Duplicate benchmark case.")
            cases[case] = current
        cases_by_warp[num_warps] = cases

    reference = cases_by_warp[WARPS[0]]
    for cases in cases_by_warp.values():
        if cases.keys() != reference.keys():
            raise ValueError("Every warp count must cover the same benchmark cases.")
        for case in reference:
            expected, actual = reference[case]["triton"], cases[case]["triton"]
            for field in (*MATCH_FIELDS, "triton_version"):
                if field not in expected or field not in actual or expected[field] != actual[field]:
                    raise ValueError(f"Sweep metadata does not match: {field}")

    summary = []
    for case, result in reference.items():
        timings = {
            str(warps): cases_by_warp[warps][case]["triton_ms"] for warps in WARPS
        }
        fastest = min(WARPS, key=lambda warps: (timings[str(warps)], warps))
        summary.append({
            "shape": result["shape"],
            "dtype": result["dtype"],
            "triton_ms_by_num_warps": timings,
            "fastest_observed_num_warps": fastest,
        })
    return summary


def render_markdown(results: list[dict]) -> str:
    lines = [
        "# Triton warp sweep", "",
        "Times are median per-call trial averages with reused inputs.",
        "The lowest observed median wins; exact ties prefer fewer warps.",
        "Small differences may be measurement noise. Kernel defaults are unchanged.", "",
        "| Shape | Dtype | 1 warp (ms) | 2 warps (ms) | 4 warps (ms) | 8 warps (ms) | Fastest observed warps |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for result in results:
        tokens, hidden = result["shape"]
        timings = " | ".join(f"{result['triton_ms_by_num_warps'][str(w)]:.6f}" for w in WARPS)
        lines.append(
            f"| {tokens} x {hidden} | {result['dtype']} | {timings} | "
            f"{result['fastest_observed_num_warps']} |"
        )
    lines.extend(["", "Full comparison reports and raw timings: `sweep.json`."])
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark all four Triton warp settings.")
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 128, 1024])
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--calls-per-trial", type=int, default=50)
    parser.add_argument("--output-dir", type=Path, default=Path("results/warp-sweep"))
    args = parser.parse_args()
    counts = [*args.tokens, args.hidden, args.warmup, args.trials, args.calls_per_trial]
    if any(count <= 0 for count in counts) or args.hidden > 8192:
        parser.error("Counts must be positive and hidden must be <= 8192.")
    if len(set(args.tokens)) != len(args.tokens):
        parser.error("Token counts must be unique.")
    return args


def main() -> None:
    args = parse_args()
    comparison = Path(__file__).resolve().with_name("compare.py")
    reports = {}
    with tempfile.TemporaryDirectory(prefix="rmsnorm-sweep-") as temporary:
        for num_warps in WARPS:
            output = Path(temporary) / f"warps-{num_warps}"
            command = [
                sys.executable, str(comparison), "--num-warps", str(num_warps),
                "--tokens", *(str(tokens) for tokens in args.tokens),
                "--hidden", str(args.hidden), "--dtype", args.dtype,
                "--warmup", str(args.warmup), "--trials", str(args.trials),
                "--calls-per-trial", str(args.calls_per_trial), "--output-dir", str(output),
            ]
            subprocess.run(command, check=True, cwd=comparison.parent)
            reports[num_warps] = json.loads((output / "comparison.json").read_text(encoding="utf-8"))

    results = summarize_sweep(reports)
    expected = {(tokens, args.hidden, args.dtype) for tokens in args.tokens}
    observed = {(row["shape"][0], row["shape"][1], row["dtype"]) for row in results}
    if observed != expected:
        raise ValueError("Sweep results do not match the requested workloads.")
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "tested_num_warps": list(WARPS),
        "results": results,
        "runs": [{"num_warps": warps, "report": reports[warps]} for warps in WARPS],
    }
    report_json = json.dumps(report, indent=2, allow_nan=False) + "\n"
    markdown = render_markdown(results)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "sweep.json").write_text(report_json, encoding="utf-8")
    (args.output_dir / "sweep.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"Reports saved to {args.output_dir}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Sweep failed: {error}") from error
