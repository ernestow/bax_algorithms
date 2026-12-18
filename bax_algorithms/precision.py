"""Explicit scientific precision checks; never silently upcast lost precision."""

import numpy as np
import torch


def require_fp64(value, name):
    if not isinstance(value, torch.Tensor) or value.dtype != torch.float64:
        raise ValueError(
            f"{name} must be a float64 tensor; construct it from the original source"
        )
    return value


def require_numpy_fp64(value, name):
    if np.asarray(value).dtype != np.float64:
        raise ValueError(
            f"{name} must be float64; construct it from the original source"
        )
    return value


def require_fp64_module(module, name):
    """Check floating model state without converting it or moving devices."""
    for key, value in list(module.named_parameters()) + list(module.named_buffers()):
        if value.is_floating_point():
            require_fp64(value, f"{name}.{key}")
    return module
