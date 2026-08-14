"""Golden-vector container for per-kernel TAPID correctness tests.

Purpose: let a CUDA unit test load a fixed input tensor and its PyTorch-computed
expected output, with no Python, no checkpoint, and no pipeline. This is the
day-2 tool for kernel authors; `reference_harness.py` is the week-2 whole-model
integration check.

Format `.tapidgold` — one self-describing file per case, little-endian:

    magic       char[4]   "TPGD"
    version     u32       = 1
    n_tensors   u32
    repeated n_tensors times:
        name_len    u32
        name        char[name_len]      (no NUL)
        dtype       u32                 (0 = float32, 1 = int32, 2 = int64)
        ndim        u32
        dims        u64[ndim]
        nbytes      u64
        data        char[nbytes]        (C-contiguous)

Deliberately not .npz/.safetensors: the C++ side must read it in ~60 lines with
no dependency. See include/models/golden_loader.cuh for the reader.

Every generator is seeded. Regenerating on any machine must produce identical
bytes, or the goldens are not a fixed dataset.
"""

from __future__ import annotations

import os
import struct
from typing import Dict, Mapping

try:
    import torch
except ImportError:
    torch = None

import numpy as np


MAGIC = b"TPGD"
VERSION = 1

DTYPE_F32 = 0
DTYPE_I32 = 1
DTYPE_I64 = 2

_TORCH_TO_CODE = ({
    torch.float32: DTYPE_F32,
    torch.int32: DTYPE_I32,
    torch.int64: DTYPE_I64,
} if torch is not None else {})
_CODE_TO_TORCH = {v: k for k, v in _TORCH_TO_CODE.items()}
_CODE_TO_NUMPY = {
    DTYPE_F32: np.dtype("<f4"),
    DTYPE_I32: np.dtype("<i4"),
    DTYPE_I64: np.dtype("<i8"),
}


def write_case(path: str, tensors: Mapping[str, torch.Tensor]) -> None:
    """Write one golden case. Tensors are stored C-contiguous on CPU."""

    if torch is None:
        raise RuntimeError("write_case requires torch; NumPy fallback is read-only")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(MAGIC)
        fh.write(struct.pack("<II", VERSION, len(tensors)))
        for name, tensor in tensors.items():
            t = tensor.detach().cpu().contiguous()
            if t.dtype not in _TORCH_TO_CODE:
                raise TypeError(f"{name}: unsupported dtype {t.dtype}")
            raw = name.encode("utf-8")
            fh.write(struct.pack("<I", len(raw)))
            fh.write(raw)
            fh.write(struct.pack("<II", _TORCH_TO_CODE[t.dtype], t.dim()))
            for d in t.shape:
                fh.write(struct.pack("<Q", int(d)))
            buf = t.numpy().tobytes()
            fh.write(struct.pack("<Q", len(buf)))
            fh.write(buf)


def read_case(path: str) -> Dict[str, object]:
    """Read a golden case back. Used by tests to verify the round trip."""

    with open(path, "rb") as fh:
        if fh.read(4) != MAGIC:
            raise ValueError(f"{path}: not a .tapidgold file")
        version, n_tensors = struct.unpack("<II", fh.read(8))
        if version != VERSION:
            raise ValueError(f"{path}: version {version}, expected {VERSION}")

        out: Dict[str, torch.Tensor] = {}
        for _ in range(n_tensors):
            (name_len,) = struct.unpack("<I", fh.read(4))
            name = fh.read(name_len).decode("utf-8")
            dtype_code, ndim = struct.unpack("<II", fh.read(8))
            dims = [struct.unpack("<Q", fh.read(8))[0] for _ in range(ndim)]
            (nbytes,) = struct.unpack("<Q", fh.read(8))
            raw = fh.read(nbytes)
            if len(raw) != nbytes:
                raise ValueError(f"{path}: truncated tensor {name}")
            if torch is not None:
                dtype = _CODE_TO_TORCH[dtype_code]
                flat = torch.frombuffer(bytearray(raw), dtype=dtype)
            else:
                if dtype_code not in _CODE_TO_NUMPY:
                    raise ValueError(f"{path}: unsupported dtype code {dtype_code}")
                flat = np.frombuffer(raw, dtype=_CODE_TO_NUMPY[dtype_code]).copy()
            out[name] = flat.reshape(dims) if dims else flat.reshape(())
        return out


def seeded(seed: int) -> torch.Generator:
    """Deterministic CPU generator. Every case must draw from one of these."""

    if torch is None:
        raise RuntimeError("golden generation requires torch")
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    return g


def randn(shape, seed: int, scale: float = 1.0) -> torch.Tensor:
    return torch.randn(*shape, generator=seeded(seed), dtype=torch.float32) * scale
