"""Local PyTorch device and precision choices shared by the PINN estimators."""
from __future__ import annotations

import torch

DEVICE_CHOICES = ("auto", "cuda", "mps", "cpu")


def resolve_device(requested: str | torch.device = "auto", *, dtype: str = "auto") -> torch.device:
    """Prefer CUDA, then Metal, then CPU. Honor explicit device and precision requests."""
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if dtype != "float64" and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type not in DEVICE_CHOICES[1:]:
        raise ValueError(f"Unsupported PINN device {device}")
    if device.type == "cuda":
        if not torch.cuda.is_available() or (
            device.index is not None and device.index >= torch.cuda.device_count()
        ):
            raise ValueError(f"CUDA device {device} is unavailable")
    if device.type == "mps":
        if not torch.backends.mps.is_available():
            raise ValueError("MPS is unavailable")
        if dtype == "float64":
            raise ValueError("MPS requires float32. Use device='cpu' for float64 on a Mac.")
    return device


def device_dtype(device: torch.device) -> torch.dtype:
    return torch.float32 if device.type == "mps" else torch.float64


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if device.type == "mps":
        return "Apple Metal (MPS)"
    return "CPU"
