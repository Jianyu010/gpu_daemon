"""NumPy F32 oracle for the Qwen3.6 client RMSNorm WorkerOP."""

from __future__ import annotations

import numpy as np


def rmsnorm(
    values: np.ndarray,
    scale: np.ndarray,
    epsilon: float = 1.0e-6,
) -> np.ndarray:
    """Return ``values / rms(values) * scale`` over the last dimension.

    Mean-square accumulation uses float64 as a stable oracle; the device F32
    reduction is compared to this result with an explicit tolerance on a GPU.
    """
    x = np.asarray(values, dtype=np.float32)
    gamma = np.asarray(scale, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"values must be rank-2 [rows,width], got shape {x.shape}")
    if gamma.ndim != 1 or gamma.shape[0] != x.shape[1]:
        raise ValueError(
            f"scale must be rank-1 with width {x.shape[1]}, got shape {gamma.shape}"
        )
    mean_square = np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True)
    return (x / np.sqrt(mean_square + epsilon) * gamma).astype(np.float32)
