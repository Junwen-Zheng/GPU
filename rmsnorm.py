"""Readable eager PyTorch baseline for a transformer inference operation."""

import torch


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Normalize contiguous [tokens, hidden] input using a [hidden] scale.

    Inputs share a device and dtype (float16 or float32). Accumulate and scale
    in float32, then cast once to the input dtype. Call under inference_mode.
    """
    x_fp32 = x.float()
    mean_square = x_fp32.square().mean(dim=-1, keepdim=True)
    normalized = x_fp32 * torch.rsqrt(mean_square + eps)
    return (normalized * weight.float()).to(x.dtype)
