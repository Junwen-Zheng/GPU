import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import unittest


CUDA_TESTS = (
    "test_rmsnorm.RMSNormTests.test_cuda",
    "test_rmsnorm.RMSNormTests.test_native_cuda",
    "test_rmsnorm.RMSNormTests.test_compiled_cuda",
    "test_rmsnorm.RMSNormTests.test_triton",
)


class ValidationResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.passed_tests = []

    def addSuccess(self, test):
        self.passed_tests.append(test.id())
        super().addSuccess(test)


def _test_ids(suite):
    names = []
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            names.extend(_test_ids(test))
        else:
            names.append(test.id())
    return names


def run_suite(suite, expected_ids=CUDA_TESTS, stream=None) -> dict:
    expected = list(expected_ids)
    actual = _test_ids(suite)
    if (
        not expected or len(expected) != len(set(expected))
        or len(actual) != len(expected) or set(actual) != set(expected)
    ):
        raise ValueError("Every expected CUDA test must be present exactly once.")
    result = unittest.TextTestRunner(
        stream=stream, verbosity=2, resultclass=ValidationResult
    ).run(suite)
    failed = (
        result.failures or result.errors or result.skipped
        or result.expectedFailures or result.unexpectedSuccesses
    )
    passed = (
        not failed and result.testsRun == len(expected)
        and sorted(result.passed_tests) == sorted(expected)
    )
    return {
        "status": "passed" if passed else "failed",
        "tests_run": result.testsRun,
        "passed_tests": result.passed_tests,
        "failures": [{"test": test.id(), "traceback": text} for test, text in result.failures],
        "errors": [{"test": test.id(), "traceback": text} for test, text in result.errors],
        "skipped": [{"test": test.id(), "reason": reason} for test, reason in result.skipped],
        "expected_failures": [
            {"test": test.id(), "traceback": text} for test, text in result.expectedFailures
        ],
        "unexpected_successes": [test.id() for test in result.unexpectedSuccesses],
    }


def collect_environment() -> dict:
    if os.environ.get("TRITON_INTERPRET") == "1":
        raise RuntimeError("Disable TRITON_INTERPRET before GPU validation.")
    try:
        torch = importlib.import_module("torch")
    except ImportError as error:
        raise RuntimeError("Install CUDA-enabled PyTorch and requirements-cuda.txt.") from error
    if not torch.cuda.is_available() or torch.version.cuda is None:
        raise RuntimeError("An NVIDIA GPU and CUDA-enabled PyTorch are required.")
    try:
        triton = importlib.import_module("triton")
    except ImportError as error:
        raise RuntimeError("Install GPU dependencies: pip install -r requirements-cuda.txt") from error
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    driver = None
    try:
        query = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, check=True, timeout=10,
        )
        versions = query.stdout.strip().splitlines()
        driver = versions[0].strip() if versions else None
    except (OSError, subprocess.SubprocessError):
        pass
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": str(torch.__version__),
        "triton_version": str(triton.__version__),
        "cuda_build_version": torch.version.cuda,
        "driver_version": driver,
        "device_index": device,
        "gpu": properties.name,
        "compute_capability": [properties.major, properties.minor],
        "gpu_total_memory_bytes": properties.total_memory,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate every CUDA RMSNorm implementation.")
    parser.add_argument("--output", type=Path, default=Path("results/gpu-validation.json"))
    args = parser.parse_args()
    environment = collect_environment()
    project = Path(__file__).resolve().parent
    source_names = ("rmsnorm.py", "rmsnorm_triton.py", "compile_settings.py", "tests/test_rmsnorm.py")
    source_hashes = {
        name: hashlib.sha256((project / name).read_bytes()).hexdigest() for name in source_names
    }
    sys.path.insert(0, str(project / "tests"))
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromNames(CUDA_TESTS)
    if loader.errors:
        raise RuntimeError("Could not load the CUDA tests:\n" + "\n".join(loader.errors))
    validation = run_suite(suite)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "environment": environment,
        "source_sha256": source_hashes,
        **validation,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"GPU validation {report['status']}. Report: {args.output}")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, ValueError) as error:
        raise SystemExit(f"GPU validation could not run: {error}") from error
