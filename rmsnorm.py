import torch


COMPILE_OPTIONS = {
    "backend": "inductor",
    "mode": "default",
    "fullgraph": True,
    "dynamic": False,
}


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """RMSNorm with FP32 accumulation and scaling."""
    x_fp32 = x.float()
    mean_square = x_fp32.square().mean(dim=-1, keepdim=True)
    normalized = x_fp32 * torch.rsqrt(mean_square + eps)
    return (normalized * weight.float()).to(x.dtype)


def rmsnorm_native(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return torch.nn.functional.rms_norm(x, (x.shape[-1],), weight, eps=eps)


def make_compiled_rmsnorm():
    run = torch.compile(rmsnorm, **COMPILE_OPTIONS)
    if run is rmsnorm:
        raise RuntimeError("torch.compile is disabled; enable it before using this baseline.")
    return run
