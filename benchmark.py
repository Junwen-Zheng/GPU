"""CUDA baseline timings, or a separate diagnostic profiler capture."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import statistics

import torch

from rmsnorm import rmsnorm


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=positive_int, default=1024)
    parser.add_argument("--hidden", type=positive_int, default=4096)
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--warmup", type=positive_int, default=25)
    parser.add_argument("--trials", type=positive_int, default=20)
    parser.add_argument("--calls-per-trial", type=positive_int, default=50)
    parser.add_argument("--output", type=Path, default=Path("results/day01.json"))
    parser.add_argument("--profile", action="store_true", help="capture a trace instead of timings")
    parser.add_argument("--trace", type=Path, default=Path("results/day01.trace.json"))
    return parser.parse_args()


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available() or torch.version.cuda is None:
        raise SystemExit(
            "An NVIDIA GPU and CUDA-enabled PyTorch are required for benchmarking. "
            "For CPU correctness checks: python -m unittest discover -s tests -v"
        )

    seed, eps = 42, 1e-5
    torch.manual_seed(seed)
    dtype = getattr(torch, args.dtype)
    x = torch.randn(args.tokens, args.hidden, device="cuda", dtype=dtype)
    weight = torch.randn(args.hidden, device="cuda", dtype=dtype)

    # Check a few rows against an independent float64 implementation, untimed.
    sample = x[: min(8, args.tokens)]
    expected = torch.nn.functional.rms_norm(
        sample.cpu().double(), (args.hidden,), weight.cpu().double(), eps=eps
    ).to(dtype)
    tolerance = 2e-3 if dtype == torch.float16 else 1e-5
    torch.testing.assert_close(
        rmsnorm(sample, weight, eps).cpu(), expected, rtol=tolerance, atol=tolerance
    )

    for _ in range(args.warmup):
        rmsnorm(x, weight, eps)
    torch.cuda.synchronize()

    if args.profile:
        from torch.profiler import ProfilerActivity, profile, record_function

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(5):
                with record_function("rmsnorm_eager"):
                    rmsnorm(x, weight, eps)
            torch.cuda.synchronize()
        args.trace.parent.mkdir(parents=True, exist_ok=True)
        prof.export_chrome_trace(str(args.trace))
        print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=12))
        print(f"Trace saved to {args.trace}; profiler timings are diagnostic only.")
        return

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    # Initialize both events before collecting the first timed trial.
    start.record()
    end.record()
    end.synchronize()
    samples_ms = []
    for _ in range(args.trials):
        start.record()
        for _ in range(args.calls_per_trial):
            rmsnorm(x, weight, eps)
        end.record()
        end.synchronize()
        samples_ms.append(start.elapsed_time(end) / args.calls_per_trial)

    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    result = {
        "implementation": "pytorch_eager_rmsnorm",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": str(torch.__version__),
        "cuda_build_version": torch.version.cuda,
        "gpu": properties.name,
        "compute_capability": [properties.major, properties.minor],
        "gpu_total_memory_bytes": properties.total_memory,
        "shape": [args.tokens, args.hidden],
        "dtype": args.dtype,
        "eps": eps,
        "seed": seed,
        "warmup_calls": args.warmup,
        "trials": args.trials,
        "calls_per_trial": args.calls_per_trial,
        "timing_method": "cuda_events_per_trial_divided_by_calls",
        "sampled_correctness": "passed_against_cpu_float64_rms_norm",
        "median_ms_per_call": statistics.median(samples_ms),
        "min_ms_per_call": min(samples_ms),
        "max_ms_per_call": max(samples_ms),
        "trial_ms_per_call": samples_ms,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"GPU: {properties.name} | shape={tuple(x.shape)} | dtype={args.dtype}")
    print(f"Median per-call trial average: {result['median_ms_per_call']:.6f} ms")
    print(f"Baseline saved to {args.output}")


if __name__ == "__main__":
    main()
