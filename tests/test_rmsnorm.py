import importlib.util
from functools import partial
import os
import unittest
from unittest.mock import patch

import torch

from rmsnorm import make_compiled_rmsnorm, rmsnorm, rmsnorm_native

CUDA_AVAILABLE = torch.cuda.is_available() and torch.version.cuda is not None
TRITON_AVAILABLE = importlib.util.find_spec("triton") is not None


class RMSNormTests(unittest.TestCase):
    @torch.inference_mode()
    def check_device(self, device: str, run=rmsnorm, hidden_sizes=(1, 127, 4096, 4097, 8192)) -> None:
        torch.manual_seed(42)
        for dtype in (torch.float16, torch.float32):
            for hidden in hidden_sizes:
                with self.subTest(device=device, dtype=dtype, hidden=hidden):
                    x = torch.randn(4, hidden, device=device, dtype=dtype)
                    x[0].zero_()
                    x[1].mul_(1000)
                    x[2].mul_(1e-4)
                    weight = torch.randn(hidden, device=device, dtype=dtype)
                    expected = torch.nn.functional.rms_norm(
                        x.cpu().double(), (hidden,), weight.cpu().double(), eps=1e-5
                    ).to(dtype)
                    actual = run(x, weight)
                    tolerance = 2e-3 if dtype == torch.float16 else 1e-5
                    torch.testing.assert_close(
                        actual.cpu(), expected, rtol=tolerance, atol=tolerance
                    )
                    self.assertEqual(actual.shape, x.shape)
                    self.assertEqual(actual.dtype, x.dtype)
                    self.assertEqual(actual.device, x.device)
                    self.assertTrue(torch.isfinite(actual).all().item())
                    self.assertEqual(torch.count_nonzero(actual[0]).item(), 0)

    def test_cpu(self) -> None:
        self.check_device("cpu")

    def test_native_cpu(self) -> None:
        self.check_device("cpu", rmsnorm_native)

    def test_compiled_cpu(self) -> None:
        run = make_compiled_rmsnorm()
        self.check_device("cpu", run, hidden_sizes=(127,))

    def test_compiled_rejects_disabled_compiler(self) -> None:
        with patch.dict(os.environ, {"TORCHDYNAMO_DISABLE": "1"}):
            with self.assertRaisesRegex(RuntimeError, "disabled"):
                make_compiled_rmsnorm()

    @unittest.skipUnless(CUDA_AVAILABLE, "NVIDIA CUDA unavailable")
    def test_cuda(self) -> None:
        self.check_device("cuda")

    @unittest.skipUnless(CUDA_AVAILABLE, "NVIDIA CUDA unavailable")
    def test_native_cuda(self) -> None:
        self.check_device("cuda", rmsnorm_native)

    @unittest.skipUnless(CUDA_AVAILABLE and TRITON_AVAILABLE, "NVIDIA CUDA and Triton required")
    def test_compiled_cuda(self) -> None:
        run = make_compiled_rmsnorm()
        self.check_device("cuda", run, hidden_sizes=(127,))

    @unittest.skipUnless(CUDA_AVAILABLE and TRITON_AVAILABLE, "NVIDIA CUDA and Triton required")
    def test_triton(self) -> None:
        from rmsnorm_triton import rmsnorm_triton

        for num_warps in (1, 2, 4, 8):
            with self.subTest(num_warps=num_warps):
                self.check_device("cuda", partial(rmsnorm_triton, num_warps=num_warps))


if __name__ == "__main__":
    unittest.main()
