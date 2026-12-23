"""Benchmark or profile PyTorch and Triton RMSNorm."""

import argparse
from datetime import datetime, timezone
from functools import partial
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import statistics

import torch

from rmsnorm import COMPILE_OPTIONS, make_compiled_rmsnorm, rmsnorm, rmsnorm_native


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--impl", choices=("eager", "native", "compiled", "triton"), default="eager")
    parser.add_argument("--tokens", type=positive_int, default=1024)
    parser.add_argument("--hidden", type=positive_int, default=4096)
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--num-warps", type=int, choices=(1, 2, 4, 8), default=4)
    parser.add_argument("--warmup", type=positive_int, default=25)
    parser.add_argument("--trials", type=positive_int, default=20)
    parser.add_argument("--calls-per-trial", type=positive_int, default=50)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--profile", action="store_true", help="capture a trace instead of timings")
    parser.add_argument("--trace", type=Path)
    return parser.parse_args()


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available() or torch.version.cuda is None:
        raise SystemExit(
            "An NVIDIA GPU and CUDA-enabled PyTorch are required for benchmarking. "
            "For CPU correctness checks: python -m unittest discover -s tests -v"
        )

    if os.environ.get("TRITON_INTERPRET") == "1":
        raise SystemExit("Disable TRITON_INTERPRET before benchmarking.")

    run = rmsnorm
    if args.impl == "native":
        run = rmsnorm_native
    triton_version = None
    if args.impl == "compiled":
        run = make_compiled_rmsnorm()
        triton_version = version("triton")
    if args.impl == "triton":
        try:
            from rmsnorm_triton import rmsnorm_triton
        except ModuleNotFoundError as error:
            raise SystemExit("Install GPU dependencies: pip install -r requirements-cuda.txt") from error
        run = partial(rmsnorm_triton, num_warps=args.num_warps)
        triton_version = version("triton")
        if args.hidden > 8192:
            raise SystemExit("The Triton kernel supports hidden <= 8192.")

    output = args.output or Path(f"results/{args.impl}.json")
    trace = args.trace or Path(f"results/{args.impl}.trace.json")
    seed, eps = 42, 1e-5
    torch.manual_seed(seed)
    dtype = getattr(torch, args.dtype)
    x = torch.randn(args.tokens, args.hidden, device="cuda", dtype=dtype)
    weight = torch.randn(args.hidden, device="cuda", dtype=dtype)

    sample = x[: min(8, args.tokens)]
    expected = torch.nn.functional.rms_norm(
        sample.cpu().double(), (args.hidden,), weight.cpu().double(), eps=eps
    ).to(dtype)
    tolerance = 2e-3 if dtype == torch.float16 else 1e-5
    torch.testing.assert_close(
        run(x, weight, eps)[: sample.shape[0]].cpu(), expected, rtol=tolerance, atol=tolerance
    )

    for _ in range(args.warmup):
        run(x, weight, eps)
    torch.cuda.synchronize()

    if args.profile:
        from torch.profiler import ProfilerActivity, profile, record_function

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(5):
                with record_function(f"rmsnorm_{args.impl}"):
                    run(x, weight, eps)
            torch.cuda.synchronize()
        trace.parent.mkdir(parents=True, exist_ok=True)
        prof.export_chrome_trace(str(trace))
        print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=12))
        print(f"Trace saved to {trace}")
        return

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    # CUDA events are initialized lazily.
    start.record()
    end.record()
    end.synchronize()
    samples_ms = []
    for _ in range(args.trials):
        start.record()
        for _ in range(args.calls_per_trial):
            run(x, weight, eps)
        end.record()
        end.synchronize()
        samples_ms.append(start.elapsed_time(end) / args.calls_per_trial)

    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    result = {
        "implementation": (
            "triton_rmsnorm" if args.impl == "triton" else f"pytorch_{args.impl}_rmsnorm"
        ),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": str(torch.__version__),
        "triton_version": triton_version,
        "compile_options": COMPILE_OPTIONS if args.impl == "compiled" else None,
        "num_warps": args.num_warps if args.impl == "triton" else None,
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
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{args.impl} | {properties.name} | shape={tuple(x.shape)} | dtype={args.dtype}")
    print(f"Median per-call trial average: {result['median_ms_per_call']:.6f} ms")
    print(f"Results saved to {output}")


if __name__ == "__main__":
    main()
