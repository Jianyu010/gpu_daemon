#!/usr/bin/env python3
"""CPU audit of saved native streamed outputs, repeats, and reference bytes.

Does not run kernels or modify a native report. Numerical tolerance acceptance
remains in the original report; exact HF identity is reported separately.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    if sys.byteorder != "little":
        raise RuntimeError("the saved native F32 audit requires a little-endian host")
    from safetensors import safe_open
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--reference-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    r = json.loads(a.report.read_text())
    if r["status"] != "completed" or not r["passed"]:
        raise ValueError("audit requires a completed passing native report")
    manifest_path = a.reference_dir / "manifest.json"
    if digest(manifest_path) != r["reference_manifest_sha256"]:
        raise ValueError("reference manifest checksum mismatch")
    manifest = json.loads(manifest_path.read_text())
    audit = dict(schema="tapid.moe.streamed_saved_identity.v1",
        report_sha256=digest(a.report), checkpoint_revision=r["checkpoint_revision"],
        reference_manifest_sha256=digest(manifest_path), gpu_execution=False,
        semantics="SHA256 of saved native F32 bytes versus pinned HF tensors; all layers and final norm",
        numerical_gate_passed=r["passed"], cases={})
    for tokens in sorted({key.split("-r")[0] for key in r["cases"]}, key=int):
        entry = manifest["artifacts"][tokens]
        artifact = a.reference_dir / entry["file"]
        if digest(artifact) != entry["sha256"]:
            raise ValueError("reference artifact checksum mismatch")
        cases = [v for k, v in r["cases"].items() if k.split("-r")[0] == tokens]
        if len(cases) < 2:
            raise ValueError("two saved repeats required")
        values = []
        with safe_open(str(artifact), framework="pt", device="cpu") as ref:
            for layer in range(r["layers"] + 1):
                final = layer == r["layers"]
                name = "final_norm_out" if final else f"layer.{layer}.residual_out"
                tensor = ref.get_tensor(name).contiguous()
                expected = hashlib.sha256(tensor.numpy().tobytes(order="C")).hexdigest()
                actual = []
                for c in cases:
                    record = c["final"] if final else c["layers"][str(layer)]
                    numerical = record if final else record["output"]
                    h = digest(Path(record["raw_output"]))
                    if h != numerical["sha256"]:
                        raise ValueError("saved native output no longer matches its report")
                    actual.append(h)
                values.append(dict(endpoint=name, reference_sha256=expected,
                    native_sha256=actual, repeats_bitwise_identical=len(set(actual)) == 1,
                    hf_bitwise_identical=all(h == expected for h in actual)))
        audit["cases"][tokens] = dict(endpoints=values,
            all_repeats_bitwise_identical=all(v["repeats_bitwise_identical"] for v in values),
            all_hf_bitwise_identical=all(v["hf_bitwise_identical"] for v in values))
    audit["passed"] = all(c["all_repeats_bitwise_identical"] for c in audit["cases"].values())
    a.output.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({k: {x: v[x] for x in ("all_repeats_bitwise_identical", "all_hf_bitwise_identical")}
        for k, v in audit["cases"].items()}, indent=2))
    return 0 if audit["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
