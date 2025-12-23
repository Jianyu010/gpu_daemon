#!/usr/bin/env python3
import numpy as np
from pathlib import Path

def softmax(x):
    x = x.astype(np.float64)                # improve numerical stability
    x = x - np.max(x)
    ex = np.exp(x)
    return (ex / np.sum(ex)).astype(np.float32)

def main(data_dir="data"):
    d = Path(data_dir)

    x  = np.fromfile(d / "x_32.bin", dtype=np.float32, count=32)
    W1 = np.fromfile(d / "W1_16x16.bin", dtype=np.float32, count=16*16).reshape(16,16)
    W2 = np.fromfile(d / "W2_16x16.bin", dtype=np.float32, count=16*16).reshape(16,16)

    if x.size != 32:
        raise ValueError("x wrong size")
    x0, x1 = x[:16], x[16:]

    y0 = W1 @ x0
    a0 = np.sinh(y0)     # activation
    y0 = W2 @ a0
    y1 = W1 @ x1
    a1 = np.sinh(y1)     # activation
    y1 = W2 @ a1
    logits = np.concatenate([y0, y1]).astype(np.float32)
    probs = softmax(logits)
    argmax = int(np.argmax(probs))

    (d / "logits_ref.bin").write_bytes(logits.tobytes(order="C"))
    (d / "probs_ref.bin").write_bytes(probs.tobytes(order="C"))
    (d / "argmax_ref.bin").write_bytes(np.array([argmax], dtype=np.int32).tobytes())

    print("argmax_ref =", argmax)
    print("first 8 logits:", logits[:8])
    print("first 8 probs:", probs[:8])

if __name__ == "__main__":
    main()