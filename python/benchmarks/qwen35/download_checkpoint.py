#!/usr/bin/env python3
"""Pin and download the original BF16 checkpoint, prioritizing the four-layer gate.

Run inside a conda environment with huggingface_hub. No CUDA allocation is made.
The endpoint may be a mirror; revision and LFS hashes still come from Hub metadata.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--destination", type=Path, required=True)
    p.add_argument("--repo-id", choices=("Qwen/Qwen3.5-122B-A10B", "Qwen/Qwen3.6-27B"),
                   default="Qwen/Qwen3.5-122B-A10B")
    p.add_argument("--endpoint", default="https://huggingface.co")
    p.add_argument("--revision", default="main")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--four-layers-only", action="store_true")
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")
    os.environ["HF_ENDPOINT"] = args.endpoint
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
    from huggingface_hub import HfApi, hf_hub_download

    repo = args.repo_id
    target = args.destination.resolve()
    target.mkdir(parents=True, exist_ok=True)
    manifest_path = target / "download_manifest.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if previous and previous.get("repo") != repo:
        raise ValueError("destination belongs to a different checkpoint repository")
    revision = previous.get("revision", args.revision)
    info = HfApi(endpoint=args.endpoint, token=False).model_info(
        repo, revision=revision, files_metadata=True)
    revision = info.sha
    tree = target / ".cache/huggingface/trees"
    tree.mkdir(parents=True, exist_ok=True)
    files = {f.rfilename: f for f in info.siblings}
    metadata = {name: {"bytes": f.size,
                "sha256": f.lfs.sha256 if f.lfs else None}
                for name, f in files.items()}
    atomic_json(tree / f"{revision}.json", metadata)
    report = {"repo": repo, "revision": revision, "endpoint": args.endpoint,
              "started_unix": time.time(), "status": "downloading",
              "files": previous.get("files", {})}
    atomic_json(manifest_path, report)

    def fetch(name):
        meta = metadata[name]
        saved = report["files"].get(name, {})
        path = target / name
        if (saved.get("sha256_verified") and path.is_file() and
                path.stat().st_size == meta["bytes"]):
            return name, saved
        started = time.monotonic()
        for attempt in range(5):
            try:
                path = Path(hf_hub_download(repo, name, revision=revision,
                    endpoint=args.endpoint, local_dir=target, token=False))
                if path.stat().st_size != meta["bytes"]:
                    raise ValueError(f"wrong size: {name}")
                sha = digest(path)
                if meta["sha256"] and sha != meta["sha256"]:
                    raise ValueError(f"LFS hash mismatch: {name}")
                print(f"READY {name} bytes={path.stat().st_size}", flush=True)
                return name, {"bytes": path.stat().st_size, "sha256": sha,
                              "sha256_verified": bool(meta["sha256"]),
                              "elapsed_seconds": time.monotonic() - started}
            except Exception as exc:
                if attempt == 4:
                    raise
                print(f"RETRY {name}: {type(exc).__name__} attempt={attempt+1}", flush=True)
                time.sleep(min(5 * (attempt + 1), 20))

    def phase(names, label):
        print(f"PHASE {label}: {len(names)} files revision={revision}", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for name, result in pool.map(fetch, sorted(names)):
                report["files"][name] = result
                atomic_json(manifest_path, report)
        report["last_completed_phase"] = label
        atomic_json(manifest_path, report)

    try:
        small = {name for name in files if "/" not in name and
                 name.endswith((".json", ".jinja", ".txt")) and
                 name != "download_manifest.json"}
        phase(small, "metadata_and_tokenizer")
        index = json.loads((target / "model.safetensors.index.json").read_text())
        wanted = {value for key, value in index["weight_map"].items()
                  if key in ("model.language_model.embed_tokens.weight",
                             "model.language_model.norm.weight") or
                  any(key.startswith(f"model.language_model.layers.{i}.")
                      for i in range(4))}
        phase(wanted, "four_layer_weights")
        if not args.four_layers_only:
            phase(set(index["weight_map"].values()) - wanted, "full_model_weights")
        report["status"] = "complete"
        report["completed_unix"] = time.time()
        atomic_json(manifest_path, report)
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        atomic_json(manifest_path, report)
        raise


if __name__ == "__main__":
    main()
