import math

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_kernel(X, W, Y, HIDDEN: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < HIDDEN
    x = tl.load(X + row * HIDDEN + cols, mask=mask, other=0).to(tl.float32)
    weight = tl.load(W + cols, mask=mask, other=0).to(tl.float32)
    mean_square = tl.sum(x * x, axis=0) / HIDDEN
    y = (x * tl.rsqrt(mean_square + EPS)) * weight
    tl.store(Y + row * HIDDEN + cols, y, mask=mask)


def rmsnorm_triton(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5, *, num_warps: int = 4
) -> torch.Tensor:
    """Forward-only RMSNorm for contiguous CUDA tensors."""
    if type(num_warps) is not int or num_warps not in (1, 2, 4, 8):
        raise ValueError("num_warps must be 1, 2, 4, or 8.")
    if x.ndim != 2 or weight.ndim != 1 or weight.shape[0] != x.shape[1]:
        raise ValueError("Expected x[tokens, hidden] and weight[hidden].")
    if x.device.type != "cuda" or x.device != weight.device or torch.version.cuda is None:
        raise ValueError("Inputs must be on the same NVIDIA CUDA device.")
    if x.dtype not in (torch.float16, torch.float32) or weight.dtype != x.dtype:
        raise TypeError("Inputs must share float16 or float32 dtype.")
    if not x.is_contiguous() or not weight.is_contiguous():
        raise ValueError("Inputs must be contiguous.")
    if x.shape[0] < 1 or not 1 <= x.shape[1] <= 8192:
        raise ValueError("Expected tokens > 0 and 1 <= hidden <= 8192.")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive.")
    if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        raise ValueError("Use torch.inference_mode() for this forward-only kernel.")

    with torch.cuda.device(x.device):
        y = torch.empty_like(x)
        _rmsnorm_kernel[(x.shape[0],)](
            x, weight, y,
            HIDDEN=x.shape[1],
            EPS=eps,
            BLOCK=triton.next_power_of_2(x.shape[1]),
            num_warps=num_warps,
            enable_fp_fusion=False,
        )
    return y
