#!/usr/bin/env python3
import numpy as np
from pathlib import Path

def main(out_dir="data", seed=1234):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    x  = rng.uniform(-1.0, 1.0, size=(32,)).astype(np.float32)
    W1 = rng.uniform(-1.0, 1.0, size=(16, 16)).astype(np.float32)  # row-major
    W2 = rng.uniform(-1.0, 1.0, size=(16, 16)).astype(np.float32)

    (out / "x_32.bin").write_bytes(x.tobytes(order="C"))
    (out / "W1_16x16.bin").write_bytes(W1.tobytes(order="C"))
    (out / "W2_16x16.bin").write_bytes(W2.tobytes(order="C"))

    print("Wrote:")
    print(" ", out / "x_32.bin", x.shape, x.dtype)
    print(" ", out / "W1_16x16.bin", W1.shape, W1.dtype)
    print(" ", out / "W2_16x16.bin", W2.shape, W2.dtype)

if __name__ == "__main__":
    main()