# `tests/golden/real/` — real-checkpoint reference artifacts

Almost everything under this directory is **gitignored**. The captured
activations are hundreds of megabytes and are regenerated, not versioned.

That creates a trap this file exists to close: several tools that *are* merged
into `vllm_qwen3-6-27B_dev` take `--reference-dir` and `--prompts` pointing
here, so they look runnable anywhere while in fact depending on data that
exists on exactly one machine. `scripts/benchmark/prefill_core_profile.py` and
`scripts/benchmark/prefill_per_sop_profile.py` are both in that category.

**What is tracked:** this README, and the prompt files — they are under 7 KB
each, they are the input that determines everything else, and without them a
reference capture cannot be reproduced at all.

**What is not tracked:** every `reference/` tree (`*.safetensors` +
`manifest.json`), every captured result tree, every report.

## Current contents on gpu_node

`gpu_node:/data/ljy/software/gpu_daemon/golden/real`, 73 MB total as of
2026-08-20. This directory is gitignored, so the Phase 4 relayout (`golden/`
→ `tests/golden/`) did not move it: a machine that already holds this data
under the old `golden/real/` path must run `mv golden/real/* tests/golden/real/`
once by hand (never `git clean -x`, which would delete this gitignored data
instead of moving it):

| Path | Size | What |
|---|---|---|
| `issue122-core-profile-prompts.json` | 855 B | **tracked** — 10 prompts, 4/32/64/1/2/3/5/6/7/8 words |
| `issue122-core-profile/reference/` | 5.9 M | Transformers FP32 capture for prompts 0–2 |
| `issue122-megasop-1024/prompts-1024.json` | 6.5 K | **tracked** — 10 prompts, 1024 words each |
| `issue122-megasop-1024/reference/` | 61 M | Transformers FP32 capture for prompt 0 |
| `issue127-verify/`, `issue127-verify-b/` | 2.7 M | #127 verification runs |
| `abc-e9949ce/`, `bench-e9949ce/`, `bench2-e9949ce/`, `bench3-e9949ce/` | 3.5 M | captured A/B result sets at `e9949ce` |

## Path gotcha

The issue #122 prompt file is a **sibling** of the reference directory, not a
child of it:

```
tests/golden/real/issue122-core-profile-prompts.json     <-- actual
tests/golden/real/issue122-core-profile/prompts.json     <-- does not exist
```

`tests/st/real_weights/README.md` documents the second form. The
first is what `--prompts` must be given.

Note also that `--prompts` **defaults** to
`tests/st/real_weights/prompts.json`, which is a different, tracked
10-prompt set. Passing no `--prompts` silently captures against that set
instead, and the resulting manifest will not match anything here. Always pass
it explicitly.

## Verifying a prompt file against a capture

Every `reference/manifest.json` records `prompts_sha256`. It hashes the
*parsed JSON list*, not the file bytes — `sha256sum` on the file will not
match. Reproduce it with the tool's own rule:

```bash
python3 -c '
import json,hashlib,sys
p=json.load(open(sys.argv[1]))
print(hashlib.sha256(json.dumps(p,ensure_ascii=False,separators=(",",":")).encode()).hexdigest())
' tests/golden/real/issue122-core-profile-prompts.json
```

Confirmed 2026-08-20 for both tracked files:

| Prompt file | `prompts_sha256` |
|---|---|
| `issue122-core-profile-prompts.json` | `6374f099c4138a31768f844ddec0fda3be2d991376756f77c2cf7a7939ee0109` |
| `issue122-megasop-1024/prompts-1024.json` | `a6a5e72db38f8dd44718eface7746abf813bb61e392b2bdb8fe06677fdfd7e09` |

## Regenerating a reference capture

Checkpoint (recorded in every manifest):

```
/data/models/models--Qwen--Qwen3.6-27B/snapshots/6a9e13bd6fc8f0983b9b99948120bc37f49c13e9
```

The `issue122-core-profile` capture was produced under `transformers 5.14.1`,
`torch 2.11.0+cu130`, CUDA 13.0, two L20X, `activation_dtype: float32`,
manifest schema `tapid.qwen36.prefill.reference_manifest.v1`.

Capture is a CUDA process — it must go through `gpu run`, which owns the
reservation, `CUDA_VISIBLE_DEVICES`, the timeout, and the release. Never
launch it directly on `gpu_node`.

```bash
gpu run --gpus 2 --wait 60m --timeout 90m \
  --note "issue122 Qwen27B Transformers FP32 prefill reference" -- bash -lc '
cd /data/ljy/software/gpu_daemon
PYTHONPATH=python:. python3 \
  tests/st/real_weights/qwen36_prefill_reference.py \
  --checkpoint /data/models/models--Qwen--Qwen3.6-27B/snapshots/6a9e13bd6fc8f0983b9b99948120bc37f49c13e9 \
  --prompts tests/golden/real/issue122-core-profile-prompts.json \
  --output-dir tests/golden/real/issue122-core-profile/reference
'
```

Then verify the new `manifest.json` carries the `prompts_sha256` in the table
above. If it does not, the wrong `--prompts` was used.

Consumers of the result — see `tests/st/real_weights/README.md` and
`scripts/benchmark/README.md` for full invocations:

- `scripts/benchmark/prefill_core_profile.py` — `--profile-mode off|aggregate|sampled`
- `scripts/benchmark/prefill_per_sop_profile.py` — per-SOP breakdown, `--repeats N`
- `qwen36_prefill_tapid.py` / `qwen36_prefill_compare.py` — correctness replay

## Note on wall-clock comparability

`gpu_node` is shared. Wall-clock numbers are only comparable **within a single
reservation**, and the host-command gates time out under external CPU load
(issue #65) — check `/proc/loadavg` before trusting any timing, and capture
both sides of an A/B inside one `gpu run`.
