# #187 / #188 continuation handoff for hp-laptop

**Date:** 2026-09-25  
**Purpose:** continue the agreed #187-before-#188 integration and finish the #188 EP gates. The source-of-truth implementation branches are `origin/codex/issue187-tp2` and `origin/codex/issue188-ep`.

## GPU queue rule — read first

> **DO NOT run `gpu reserve`. Queue every GPU-consuming build/test through `gpu run`; `gpu run` is the only GPU allocation path.**

Compile without acquiring a GPU where possible. For every test that launches CUDA, submit through the shared queue, for example:

```bash
gpu run --gpus 1 --wait --timeout 90m -- /abs/path/to/run-one-gate.sh
```

Use the actual number of GPUs needed (1 for G2.1, 2 for G2.2, 4 for G2.6); do not bypass the queue, kill other users' processes, or run a CUDA test directly from a shell. Run `gpu run` on `gpu_node` after syncing the tested commit there. Keep checkpoints, golden tensors, and run logs under `/data/ljy/...`, outside Git.

## Repository state and safe worktrees

- Current #188 branch: `codex/issue188-ep`, pushed through `a2f997b`, including the Qwen3.5 SOP package and its review fixes. This branch already contains the merged #187 S1–S3 base (PR #191), the #188 C-EP2/C-EP3/core/model work, E7 goldens, GDN metadata fix, and Python expert-weight binding.
- Current #187 TP branch: `origin/codex/issue187-tp2` at `6f0df6a`. Its plan records S4/S5, TP2/TP4 model variants and sharding, G1.1–G1.5, and the rebuilt full gate as complete. This is newer than the earlier handoff pasted into the chat, which said TP model variants and the TP GPU path were still missing. Inspect this branch and its recorded evidence before redoing any work.
- `origin/multicard/issue188-ep-moe` is the old #188 line at `4f102fc`; do not continue from it.
- Preserve hp-laptop's existing `~/wt/mc-tp` (it has stale uncommitted S3 edits) and `~/wt/mc-ep` (old #188 branch at `4f102fc`). Create fresh worktrees for both current branches; do not clean or overwrite the old worktrees.
- This handoff environment could not query PR state because `gh` is not authenticated. Check the GitHub PR/CI state in the normal authenticated UI before integrating. The agreed order remains: finish/merge #187 before #188.

Suggested fresh worktrees on hp-laptop:

```bash
git fetch origin
git worktree add --track -b codex/issue187-tp2 ~/wt/mc-tp2-next origin/codex/issue187-tp2
git worktree add --track -b codex/issue188-ep ~/wt/mc-ep-next origin/codex/issue188-ep
```

If either local branch already exists, use a new local branch name at the same remote commit. Do not force-reset a worktree with changes.

## Agreed sequencing

1. #187 S1–S3 were verified on GPU and merged as their own PR (#191), so #188 can build on that shared base.
2. TP4 was held until TP2 G1.1 passed. The current `codex/issue187-tp2` plan records TP2 and TP4 acceptance gates complete; retain that ordering in the final PR evidence.
3. Merge #187 before #188 because both touch core files. Rebase/update `codex/issue188-ep` on the resulting dev tip after #187 lands, resolve overlaps, and rerun affected gates before opening/merging #188.

## Work queue

### A. Close #187 integration

1. Inspect `docs/superpowers/plans/2026-09-24-multicard-tp.md` at `origin/codex/issue187-tp2`, latest commits (including `2b0a5ea`, `32b4539`, `6f0df6a`), and available gate logs. Confirm the plan's recorded G1.1–G1.5 and full-gate evidence matches this branch; do not infer completion from an older handoff.
2. Check whether a TP2/TP4 PR already exists. If so, review/update it; otherwise open one from `codex/issue187-tp2`. Keep the PR based on the S1–S3/PR #191 dev base and show TP2 G1.1 passing before TP4 evidence.
3. Once CI/evidence is green, land #187 first. Record the resulting dev merge SHA. Do not merge #188 ahead of it.

### B. Finish and verify the current #188 model package

The pending Qwen3.5 model package registers GDN/FA/final-norm and router SOPs, adds model/capacity contracts, and raises `TOKEN_COL_CAP` to fit the 20,612-wide GDN scratch row. The focused registration test is `make qwen35-sop-registration-test`; it passed after the FA dependency assertion was added. The package and review fixes were committed as `a2f997b` and pushed to `origin/codex/issue188-ep`.

Before model E2E, close these integration gaps on `codex/issue188-ep`:

1. **Worker registration for MODEL=qwen3_5_122b_moe.** The current wildcard only picks `models/workerop/qwen3_5_122b_moe/*.cu`, while the mixer SOPs reuse Qwen3.6 WorkerOP bodies. Link the required Qwen3.6 worker TUs for the Qwen3.5 build and build `tapid-pyshim` plus registry tests with `MODEL=qwen3_5_122b_moe`. Avoid registering unrelated duplicate operations.
2. **Router-map placement.** `AllocateSharedRouterMap()` seeds a legacy 64-expert/device home map. `BindExpertWeights()` currently binds an `ExpertWeightTable` but does not publish its placement into `ExpertRouterMap`; a one-card Qwen3.5 router can therefore select IDs 64–255 that are not marked local. Update the map column only after a successful table bind while admission is quiesced. Because the map has no layer dimension, validate that all layers have a consistent local expert set (or explicitly design a layer-aware representation); preserve other devices' columns and test failure/no-mutation behavior. The 256 routed experts and shared expert 256 must resolve locally for the four-layer `{dev0}` fixture.
3. **Load-model integration.** `Session.load_model()` currently binds dense weights only; `Session.bind_expert_weights()` is separate. Extend the loader result with an explicit dense/expert bundle per logical device, keeping the legacy dense sequence/mapping behavior compatible. Test ordering: all binds succeed before `load_program(deployment=...)` installs the pipeline.
4. **Fixture loader and pipeline.** Materialize the selected four-layer HF tensors using the role/layout rules in the EP plan (including `(1+w)` norms and K-major dense matrices). Build the logical pipeline with EP marks on router/expert nodes so lowering inserts `core_ep_dispatch`, `core_ep_return`, and `core_ep_combine`; do not manually add both logical and lowered core nodes.
5. **G2.1 acceptance.** On `{dev0}`, compare the 4-layer fixture against `/data/ljy/g2_1/qwen35-122b-4layer-reference-20260925/` at 4/32/64/1024 tokens. Check the per-layer dumps and final hidden state with the specified strict tolerances, finite values, and repeat determinism. The reference artifacts are external and must remain out of Git.

**Capacity boundary:** the current table has 4,096 expert entries. Four fixture layers with 256 routed + shared per layer need 1,028 entries and fit. A full 48-layer all-local table would need 12,336 and does not fit. G2.1 is deliberately the fixture; do not claim full 122B single-card support. G2.6's intended EP4 placement is about 3,120 local expert entries/device (64 routed + shared across 48 layers), within the table capacity; validate the exact placement and memory budget there.

### C. Continue #188 gates in order after G2.1

Use `docs/superpowers/plans/2026-09-24-multicard-ep-moe.md` and design spec §8 as the detailed plan. E1–E7 and G2.0 are recorded complete. C-EP2 commits `51dea86`/`c0b3211` record differing and zero destination-row fan-out coverage; verify the regression is present on the checked-out branch because the earlier handoff called it missing. C-EP3 commit `246515c` implements segment-aware tile jobs and buckets segment jobs into at most 120 lists; retain the 258-segment regression and never fall back to one-list-per-expert.

Run and record:

- **G2.1:** `{dev0}`, 4-layer golden, 4/32/64/1024 tokens (first runtime target above).
- **G2.2:** EP2 + DP attention, 128 experts/card, four-layer golden.
- **G2.3:** skewed placement/input where one card receives zero routed rows; request completes and quota/budget is returned.
- **G2.4:** Mode T, K=2 and configured in-flight quota; no hangs and quota returns.
- **G2.5:** one process loads `{dev0}`, EP2, then AFD 1A+1F; each run matches golden without restart/rebuild.
- **G2.6:** EP4 four-layer gate, then full 48 layers with streamed golden and payload v2 (plan estimates about 61 GB/card).
- **G2.7:** AFD 2A+2F four-layer golden. Full-model AFD remains Stage 3; plan estimates at least three F cards for 232 GB of routed experts.

EP8 and TP×EP belong to Stage 3 and need a separate placement spec after these gates. Do not expand scope to them while G2.1–G2.7 are open.

## Resume checkpoint — 2026-09-25 (post-d98b8c5 continuation)

This file is the authoritative continuation record. The line above was the previous dispatch; the work since `d98b8c5` is now pushed through `fd02d48` (`origin/codex/issue188-ep`). **Do not restart completed work.**

Done and pushed in this continuation (all on `origin/codex/issue188-ep`):

- `13a1ec7` — the four-layer `qwen3_5_122b_moe.loader` + memory-safe unit test. `tests/ut/python` (minus `real_weights`) 169 passed / 8 skipped on hp-laptop (torch 2.14 CPU, no transformers). Loader `--check-only`/shape check against the real checkpoint passes: 71 raw tensors, 44 dense, 1028 expert pairs, 10,811,662,592 params.
- `f98ae05` — `ComputeExpertPlacement` (pure host helper in `buffer_types.cuh`) + `expert_placement_test` covering the layer-agnostic consistency rule, shared-256 self-lane, old-column reset, and peer-column preservation. gpu_node gate `5 passed, 0 failed` (host-only, no GPU).
- `fd02d48` — `python/tapid/bench/qwen35/qwen35_122b_g2_1.py` G2.1 runner (final-hidden golden compare + `--check-only`).

Previously pushed (already in this branch, worth one sentence each before this shift): `08136bf` (mixer TU linking), `538d052` (router-map publish on bind), `d98b8c5` (load-model dense+expert bundles). All are reflected in the EP plan progress table.

### Remaining to *complete* G2.1 (the only open gate before G2.2–G2.7)

1. **Rebuild the Qwen3.5 pyshim** (stale: `buffer_types.cuh` changed). A detached `ARCH=sm_89 make -j32 tapid-pyshim MODEL=qwen3_5_122b_moe` is already queued on gpu_node under `/data/ljy/g2_1/build_pyshim_*.log`; verify it linked `/data/ljy/worktrees/mc-ep/build/libtapid_py.so` before running. If it did not finish, rerun the same command in the gpu_node worktree (compile-only, no GPU allocation).
2. **Run the GPU golden pass** — never `gpu reserve`:
   ```
   ssh gpu_node 'cd /data/ljy/worktrees/mc-ep && PYTHONPATH=python \
     gpu run --gpus 1 --wait --timeout 90m -- \
       python3 python/tapid/bench/qwen35/qwen35_122b_g2_1.py \
         --checkpoint /data/models/Qwen3.5-122B-A10B \
         --reference-dir /data/ljy/g2_1/qwen35-122b-4layer-reference-20260925 \
         --lib /data/ljy/worktrees/mc-ep/build/libtapid_py.so --gpu 0'
   ```
   Preserve the full `gpu run` command, queue/job id, commit SHA, and the report JSON/log path (`/data/ljy/g2_1/...`) in the EP plan.
3. **Per-layer dump compare is still unwired.** The current runner only compares the final hidden state; the standard `submit`/`fetch` path does not surface the `layer.N.*` intermediates the reference captured. Wire a layer-dump readback (or a prefix-steps variant of the EP pipeline) before claiming the "per-layer" half of G2.1. Do **not** mark G2.1 complete on final-hidden alone.
4. De-risk before/while running: expert tensors are ~19 GB BF16 moved to GPU by `build_expert_bindings`; the four-layer table needs 1,028 of 4,096 slots (fits). 1024 tokens × 10 contributions = 10,240 rows = `kMaxTokens` exactly — do not exceed.

### Live GPU attempt (first E2E, evidence)

The pyshim was rebuilt for `MODEL=qwen3_5_122b_moe` (all 11 mixer TUs + core host TUs linked; `build/libtapid_py.so`, 10.2 MB, 23:49) and the SOP registry resolves the full pipeline (19 SOPs; `ep_pipeline` → kinds `[85,80,81,86,80,81,87]`, 13 steps). A queued `gpu run --gpus 1` on GPU `[7]` loaded the checkpoint/`Session.load_model` correctly (dense+expert bind, launch, `DeviceConfig` upload) but `load_program` rejected the program:

```
[Host] set_program: program cannot be templated (graph build status 16) — rejected
ERROR: load_program rejected — program invalid for the plan, or the plan's launch pools are too small
```

`graph build status 16` = `GraphBuildStatus::InvalidTileChoice` (`include/core/host_side/graph_builder.cuh`): a stage's tiling strategy rejected its tile choice for the fixture shape at load-time templating (before any token is submitted). Next job: isolate which stage — the candidate suspects are the MoE expert segment tiling (`MoeExpertSegmentTiling` returns `{32,256,true}` unconditionally) and the EP core-SOP / reused Qwen3.6 mixer tilings at the 122B hidden/carrier widths — and confirm the mark-driven lowering inserted `core_ep_dispatch`/`core_ep_return`/`core_ep_combine` without producing a second, conflicting flattening. The runner, loader, and bind path are otherwise proven to this point (weight prep + bind + launch all reach `load_program`).

Once G2.1 passes, continue G2.2–G2.7 strictly in roadmap order; do not start TP×EP / EP8 (Stage 3) before their separate spec.

## Evidence and commit hygiene

- Keep code changes and progress-record changes in separate conventional commits; include the WHY in code commit bodies and append one dated row to each branch's plan after each verified step.
- Push both branches after each coherent gate. Do not include `.scratch_*.sh`, downloaded model weights, or reference dumps in Git.
- Prefer focused CPU/build checks first. For GPU results, preserve the complete `gpu run` command, queue/job ID, commit SHA, test summary, and log path in the plan.
- A code/test pass is not an end-to-end model pass: mark G2.1 only after the real-weight fixture comparison completes.
