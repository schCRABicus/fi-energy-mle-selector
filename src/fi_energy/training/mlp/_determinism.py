"""Deterministic PyTorch execution shared by the MLP estimators."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch

__all__ = ["deterministic_training"]


@contextmanager
def deterministic_training() -> Iterator[None]:
    """Enables deterministic kernels for the duration of a training run."""
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous)
