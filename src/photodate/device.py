"""Compute-device selection.

Training and feature extraction target Apple-silicon GPUs via PyTorch's MPS
backend. ``get_device()`` fails loudly when MPS is missing instead of silently
falling back to a CPU run that would take ~20x longer.
"""

from __future__ import annotations

import os

import torch


def get_device(*, allow_cpu: bool = False) -> torch.device:
    """Return the MPS device, or CPU only when explicitly allowed.

    ``allow_cpu`` (or ``PHOTODATE_ALLOW_CPU=1``) exists for CI and unit tests,
    which run on Linux runners without a GPU.
    """
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if allow_cpu or os.environ.get("PHOTODATE_ALLOW_CPU") == "1":
        return torch.device("cpu")
    raise RuntimeError(
        "PyTorch MPS backend is unavailable. This project expects an Apple-silicon Mac "
        f"(torch.backends.mps.is_built()={torch.backends.mps.is_built()}). "
        "Set PHOTODATE_ALLOW_CPU=1 to run on CPU deliberately."
    )


def assert_mps() -> torch.device:
    """Assert that the MPS backend is usable and return the device."""
    assert torch.backends.mps.is_available(), "torch.backends.mps.is_available() is False"
    return torch.device("mps")
