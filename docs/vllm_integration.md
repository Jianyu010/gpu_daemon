# Running TAPID Qwen3.6-27B prefill under vLLM

This integration drives TAPID's prefill program from vLLM through TAPID's
existing host-side door (the pyshim C ABI + `tapid.bench`). It is **purely
additive**: no kernel, SOP, or core file changes. Every piece is portable as
TAPID evolves; the only pinned surface is the pyshim ABI, which
`tapid_abi_sizes` already version-checks at import.

## Pieces

| Side | File | Role |
| --- | --- | --- |
| TAPID (additive) | `python/tapid_vllm/__init__.py` | Generic door session: `TapidVllmSession` (submit staging + numpy fetch). No model knowledge. |
| TAPID (additive) | `models/model_assembly/qwen3_6_27b_dense/vllm_adapter.py` | Model contract: checkpoint → 752-tensor decoder bundle, skeleton tensors, prefill program payload. |
| vLLM (branch `v2-e2e`) | `vllm/v1/worker/tapid_model_runner.py` | `TapidGPUModelRunnerV2`: single-weight-copy load, door session lifecycle, prefill gating, decode mode (issue #190). |
| vLLM | `run_tapid_vllm.py`, `run_e2e.sh` | Launch script; `TAPID_REPO` points at this repo. |

## The contract

1. **One weight copy.** vLLM dummy-loads the model, restores real values for
   only `embed_tokens` / final norm / `lm_head` (~5 GB), and frees every other
   parameter. The full decoder lives once, in TAPID's arena, uploaded via
   `bind_weights_from_host` from host tensors converted by the adapter.
2. **Only TAPID's host-side instructions are called**: `tapid_open`,
   `bind_weights_from_host_v2`, `launch`, `set_program`, `submit_v2` (F32),
   `fetch`. No runtime/KV-cache binding — the pyshim submit/fetch path owns
   its own device buffers, so vLLM's KV caches are untouched (and unused by
   TAPID).
3. **Prefill only.** The program boundary is the decoder output; vLLM applies
   the final norm and samples. Decode, chunked prefill, multi-request batches,
   and speculative decoding are refused with explicit errors. Freeing the
   decoder weights means there is no vLLM fallback path either.

## Build & run (cloud) — verified flow, 2026-09-21

### 1. Environment (one-time)

```bash
git clone -b vllm_integration https://github.com/tong493/gpu_daemon
git clone -b v2-e2e https://github.com/tong493/lirx-pd-vllm

cd lirx-pd-vllm
python -m venv .venv && source .venv/bin/activate
# vLLM editable install so source edits take effect. Took ~90 min on the
# cloud box; `pip install -v -e .` shows progress. The cloud image exports a
# PIP_CONSTRAINT pointing at a nonexistent file — unset it first. Huawei
# mirror is much faster than pypi.org there.
(unset PIP_CONSTRAINT)
pip config set global.index-url https://repo.huaweicloud.com/repository/pypi/simple
pip config set global.trusted-host repo.huaweicloud.com
pip install -e .
```

Model weights are expected at `/data/models/Qwen3.6-27B`.

### 2. Build the TAPID pyshim library (A100 = sm_80)

```bash
cd ../gpu_daemon
make -j32 tapid-pyshim ARCH=sm_80 PROFILE=a100   # produces build/libtapid_py.so
```

`PROFILE=a100` is required for this target: it carries the deployment
values (99 workers per device, 2560-row capacity, 8 token buffers, 16
slabs); without it the 120-worker core default trips `DeviceAgent`'s
residency guard on a 108-SM A100 before launch.

If a `config.cuh` change was made but behavior is stale, see the pitfall log
item 7: check `TAPID_PY_LIB` for a stale path and `make clean` first.

Shim slab count: `SETFLAGS_pyshim` passes
`-DTAPID_TEST_WORK_SLABS=$(PYSHIM_SLABS)`, which beats the `config.cuh`
default via its `#ifdef`. The `PYSHIM_SLABS` knob defaults to 4 (the
normal configuration) and `PROFILE=a100` raises it to 16 for the
concurrency bench. And since make does not recompile objects when only
a `-D` flag changed, a bump requires `make clean && make -j32
tapid-pyshim ARCH=sm_80 PROFILE=a100`, not just `make`.

### 3. Single-GPU functional check (1 of the 8 cards)

```bash
cd ../lirx-pd-vllm
export TAPID_REPO=$PWD/../gpu_daemon     # REQUIRED, the script validates it
export CUDA_VISIBLE_DEVICES=6
./run_e2e.sh     --model /data/models/Qwen3.6-27B     --max-model-len 2048     --max-tokens 1     --prompt "The capital of France is"     --dump-tokens first_run.json
#    Optional env: TAPID_PY_LIB (out-of-tree .so), TAPID_PYTHON, TAPID_TIMEOUT.
```

Measured: 2 min 44 s from command to the `TAPID prefill #1` log line
(checkpoint load + 752-tensor conversion + ~53 GiB arena upload + set_program).
The run then wedges in sampling (see "Known issue"); either Ctrl-C or wrap the
whole command in `timeout -k 15 1800 ...` — the `door=` line is the result and
is printed before the wedge.

### 4. Prefill performance sweep

```bash
# One generate call per prompt = one fresh full prefill; read door= per line.
for P in "short prompt ..." "long prompt ..."; do
  ./run_e2e.sh --model /data/models/Qwen3.6-27B --max-model-len 2048       --max-tokens 1 --prompt "$P"
done
```

Sizing constraints (the runner validates them):

* `--max-num-batched-tokens` >= longest prompt (chunked prefill is refused)
  and <= 2560 (`MAX_PREFILL_TOKENS`, the kernel's row buffer = capacity.cuh
  kMaxTokens; lowered from 10240 on 2026-09-22 — workloads stay at or below
  ~2500 prompt tokens, and 2560 = 20 x 128 keeps the 128-row micro-tile
  multiple).
* `--max-num-seqs 1`, `--max-tokens 1`, `--enforce-eager`, dtype bf16,
  TP=PP=1, no quant/LoRA/spec-decode.
* `run_tapid_vllm.py` sets these defaults (`--model` is required); prefix
  caching must stay off.

Memory (single 80GB A100, measured from config.cuh): TAPID device pools
~4 GiB (8 term_in + 8 term_out + 8 work buffers of 2560x17408xF32 =
170 MiB each; the row count is kMaxTokens=2560 since 2026-09-22 — was
10240x680 MiB = ~16 GiB; `N_TOKEN_BUFFER` is 8 — at 15 the near-full
device stops the persistent-kernel launch from going resident) + weight
arena ~45 GiB (BF16) + vLLM skeleton ~3 GiB + context/workspace ~1.5 GiB
= ~54 GiB, leaving ~25 GiB for KV cache and headroom (the auto-computed
gpu-memory-utilization still caps the free-at-arm floor at 10 GiB). The arena is allocated during `load_model` (before vLLM's memory
profiling), so KV-cache sizing automatically accounts for it. Host RAM
peaks near 2x the checkpoint (~110 GiB) while the layout conversion holds
raw shards and converted tensors side by side; it drops back to the
converted bundle afterward.

## Numeric configuration

The proven configuration is **BF16 weights / F32 activations** — exactly the
`tests/st/real_weights/qwen36_prefill_tapid.py` path (752-tensor decoder
bundle, `DTYPE_F32` submit, hidden-state in/out). RMSNorm scales are
materialized `1 + w` (zero-centered checkpoint semantics). The final norm is
deliberately excluded from the program; the engine applies
`model.norm` to the fetched decoder output before sampling.

## What is deliberately unsupported

* Decode steps without decode mode (row count 1 with prior context): raises;
  with `decode: true` in the tapid config they are handled by the device-side
  loop (see the decode mode section).
* Chunked prefill (`num_computed_tokens != 0` on a prefill step): raises in
  both modes; run with `max_num_batched_tokens >= max_model_len`.
* Batches with more than one scheduled request: raises (the submit path is a
  single fresh prefill rectangle).
* Verify/probe/state-audit modes from the previous integration are gone: with
  one weight copy there is no vLLM model left to compare against. Numerics are
  validated offline by the st test suite.

## Extending to decode (future work reference)

**DONE 2026-09-28 (issue #190)** — see the "Decode mode" section below. The
notes here are kept as the original design rationale.

The prefill-only design was chosen to be extensible, not terminal. When TAPID
gains decode, this integration extends without touching the kernel — the work
is a new host-side instruction set from TAPID plus one dispatch branch in the
vLLM runner.

Reusable as-is (no changes needed):

* The door architecture (`python/tapid_vllm`): decode walks the same
  submit/fetch instructions; only the program payload differs.
* The weight bundle: decode reuses the same 752-tensor arena — the single
  weight copy survives decode.
* Kernel-launch discipline (`_warm_tapid_kernels`, stream-only syncs): keep
  warming any new kernel the decode path will launch before `tapid_arm`.

Built exactly this way: TAPID owns state (kv_cache_mgr slot pool, vLLM's
caches stay idle) + three new host instructions
(`tapid_kv_configure/alloc/release`, `tapid_fetch_with_token_ids`).

## Decode mode (issue #190, implemented 2026-09-28)

### Contract

Additional config gate: `additional_config["tapid"]["decode"] = true`
(`run_tapid_vllm.py --decode`, or auto-on with `--max-tokens > 1`).

1. **Program**: `decoder_program_payload(abi, output_head=True)` — the 64-layer
   program ends on the 3-stage head SOP (final RMSNorm → lm_head → argmax), so
   the terminal output is `[T, 2]` (token id at col 1) instead of `[T, hidden]`.
   The engine no longer applies the final norm or samples.
2. **Weights**: `load_decode_tail_weights` adds 3 tensors to the arena upload
   (final norm riding layer-63 GdnNormScale, lm_head K-major, embed table
   native [vocab, hidden]) — +~4.9 GiB arena. The decode daemon gathers fed
   tokens' embedding rows from the EmbedTable binding itself, so the host
   never sends per-token data.
3. **Slots** (TAPID-side, vLLM's KV/mamba caches stay idle):
   `configure_decode(session, max_slots=N_TERMINAL, max_len=max_model_len,
   eos_id)` arms the kv_cache_mgr + decode-loop daemon. A decode sequence's
   TAPID request_id IS its slot, stable for the generation. `kv_alloc(slot,
   prompt_len, budget)` must precede the prefill submit (alloc-before-submit;
   the prefill's qk_norm_rope commits K/V into the slot's regions). Budget is
   `max_model_len - prompt_len` — the runner cannot see SamplingParams, so
   vLLM finishing earlier (its own max_tokens / stop strings) is the real
   limit; the released slot's undrained device tokens are discarded.
4. **Decode steps are never submitted.** The device-side daemon feeds the
   last token back through the entry stage autonomously (GPU self-loop) and
   queues each step's `[1, 2]` head output in the ResultStore. The runner's
   decode forward only embeds the scheduled rows and submits FRESH prefills
   (continuous batching may mix both in one step); it returns a dummy tensor.
5. **Sampling replaced**: `sample_tokens` in decode mode drains
   `fetch_with_token_ids(slot)` — first token of a fresh prefill blocks on
   the prefill itself (heartbeats every 30 s, stall → double
   `tapid_debug_dump`); later tokens pop the per-slot backlog buffer first,
   then a fresh drain (5 s chunks, 120 s deadline → dump + raise). Exactly
   one token per request per engine step is reported; the rest buffer.
   Greedy argmax ON DEVICE — temperature/top-p are ignored.
6. **Lifecycle**: vLLM finishing a request (eos/max_tokens/abort, seen via
   `finished_req_ids`) → `kv_release(slot)` + slot back to the free list.
   `--max-num-seqs` must stay ≤ 8 (= N_TERMINAL = the slot pool).

### Paged KV (2026-09-30, own page table + pluggable filler)

The FA segment of the kv_cache_mgr pool is now a **page pool**: one page =
`KV_PAGE_SIZE = 16` tokens × all FA layers (wide page), addressed through a
per-slot page table `KvCacheState::slot_pages[slot]` shared by every FA layer
of the sequence. GDN regions stay contiguous overwrite blocks. The device
contract is TAPID's own table; **who fills it is pluggable**:

* **Standalone** (decode_smoke): the built-in host allocator hands out pages
  at `kv_alloc` (`ceil((prompt_len + max_new_tokens) / 16)` pages) and takes
  them back at `kv_release`. `TAPID_KV_SCRAMBLE=1` makes the allocator hand
  out a fixed-seed scattered permutation — an end-to-end exercise of the
  paged gather; outputs must be byte-identical either way.
* **vLLM filler** (`tapid_model_runner._tapid_fill_pages`): each decode step
  copies the full-attention cache group's block ids
  (`input_batch.block_table[0]`, group 0) into the slot's row via the new
  `tapid_kv_set_pages(slot, ids, n)` — the engine owns page-allocation
  decisions, the device never sees a vLLM data structure. `kv_set_pages`
  zeroes only pages new to the slot (vLLM reuses freed blocks with stale
  content) and hands back any pages the internal allocator gave the slot.

Invariants worth remembering when touching this:

* **Publish order is page row BEFORE region row** — the device must never
  see a cap/in_use covering page ids that are not yet visible. Release goes
  region row first (in_use=0 stops new reads), then pages return.
* The FA region `cap` narrows to `allocated_pages × 16` at alloc/fill, so the
  device's `pos < cap` guard can never map a position through an unpublished
  page entry.
* v0 does **not** save device memory: the pool still covers the worst case
  (`max_slots × ceil(max_len/16)` pages). The wins are the interface (prefix
  caching becomes possible later), the per-admission memset dropping from
  the full max_len span to the allocated pages, and the scramble testability.
* The runner still passes `budget = max_model_len - prompt_len` (it cannot
  see SamplingParams), so in vLLM mode `kv_alloc` still zero-touches the full
  span before `kv_set_pages` replaces the row — same admission cost as
  pre-paging. Threading the request's real max_tokens into `kv_alloc` is the
  follow-up that removes it.

### Cloud verification (M0 → M3)

Prereqs: same as the prefill flow, plus rebuild the shim (new ABI):
`make clean && make -j32 tapid-pyshim ARCH=sm_80 PROFILE=a100`, unset any stale
`TAPID_PY_LIB`. Decode needs ~2.3 GiB more device memory (slot regions at
max_model_len=2048) + ~4.9 GiB arena tail; the auto gpu-memory-utilization
already keeps a 10 GiB free-at-arm floor.

* **M0 (no code)**: superseded — the assumptions it guarded are implemented
  and unit-probed by the st suite instead.
* **M1a/M1b/M1c (device-only, no vLLM)**: kernel-side st probes — mgr
  alloc→write→release→reuse, per-layer state round-trip vs torch reference,
  daemon single-sequence self-loop with EOS/budget/cancel. Run the repo's
  st targets for `kv_cache_mgr` / `decode_loop_daemon` first; do not bring
  up vLLM until these pass.
* **M2 prefill contract (vLLM, --max-tokens 1)**:
  `./run_e2e.sh --model /data/models/Qwen3.6-27B --max-model-len 2048
  --max-tokens 1 --prompt "..." --dump-tokens m2.json` — with decode mode
  OFF the payload must stay `output_head=False` and behavior must be
  byte-identical to the 2026-09-22 prefill measurements (door= lines).
* **M3 decode closed loop**:
  `./run_e2e.sh --model /data/models/Qwen3.6-27B --max-model-len 2048
  --decode --max-tokens 32 --prompt "The capital of France is"`.
  Expect per token: `TAPID decode: slot N token #k = id (prefill)` first,
  then `(next tokens)`; compare text against `run_vllm_baseline.py` greedy
  (temperature=0, same prompts — the acceptance口径 is per-token fork
  count). Then: two prompts (`--max-num-seqs 2`), eos early stop (a prompt
  that finishes before --max-tokens), and slot reuse (second wave of
  prompts after the first finishes — regions must be zeroed).

Failure signatures: decode steps hang in vLLM's pre-forward (prepare_attn /
mamba state copy — the §1.2 risk; these kernels run for the first time
post-arm, EAGER module loading should cover them) → dump shows the stall;
`no free slots` → a leak (a finish path missed kv_release — check
`kv_audit()` via the session); residency failure at launch → decode daemon
block count (N_DAEMON_BLOCKS=7) pushed residency over the ~8 GiB free floor
— drop `kWorkersPerDevice` 99 → 98.

### Known limitations

* Greedy sampling only (device argmax); no logprobs, no stop strings inside
  TAPID (vLLM applies stop strings host-side after detokenization).
* Chunked prefill still refused; prompt must fit one step.
* Concurrent prefill + decode share the 8 terminal input blocks — a large
  prefill lengthens decode tail latency (observation point, not a bug).


## Fixed: hang after the first prefill

2026-09-21, root-caused and fixed on tong493/lirx-pd-vllm `v2-e2e`
(commit dabc29a7a): the engine's sampler warmup runs temperature=0.9,
which marks the batch all_random and never exercises greedy_sample — so
`torch.argmax` stayed lazily unloaded, and the first real request
(temperature=0) launched it after the persistent kernel went resident.
Under CUDA_MODULE_LOADING=LAZY that first launch blocks on a device-wide
sync the resident kernel never allows.

Fix (two layers): `run_tapid_vllm.py` sets `CUDA_MODULE_LOADING=EAGER`
before CUDA init so every torch kernel loads pre-arm (closes the whole
class of missed-kernel deadlocks), and `_warm_tapid_kernels` additionally
launches argmax on a dummy logits tensor. Multi-prompt runs in one process
work again: each `--prompt` prefills serially (max_num_seqs=1) and prints
its own `door=` line — no per-prompt process or `timeout` wrapper needed
for the measurement itself.

## Fixed: hang after the first prefill, round 2 — cuBLAS lazy-loads too

2026-09-22, root-caused on tong493/lirx-pd-vllm `v2-e2e` (probe commit
65309a1ad, fix commit 1f00d2889). The argmax fix closed the torch-kernel
class but the freeze returned, pinned by py-spy inside `sample()` between
`compute_logits` and the next stream drain: everything before it drained,
so the unfinished work was exactly the lm_head GEMM.

Root cause, one library layer deeper: cuBLAS selects a different kernel
per (M, N, K) and loads that kernel's module *inside the library*, which
`CUDA_MODULE_LOADING=EAGER` does not cover (it only governs the CUDA
runtime's module system). The real request samples M=1 rows
(`logits_indices` = last token per request); warmup exercised a different
M, so post-arm the first M=1 GEMM launch blocked forever on a module load
against the resident persistent kernel.

Fix: `_warm_tapid_kernels` now runs `model.compute_logits` for
M in (1, 2, 4, 8) with a sync after each, pre-arm. Lesson: warming by
shape must also sweep the shapes a third-party dispatch layer
(cuBLAS/cuDNN/Triton) turns into its own lazy-loaded kernels.

## Cloud bring-up pitfall log (2026-09-21, chronological)

Each item: symptom -> root cause -> fix (commit).

1. `variable.set_data incompatible tensor type` freeing decoder params ->
   mm-shell nesting `language_model.model.layers.*` + DTensor subclass
   params -> suffix-matched skeleton + `setattr` whole-param replacement
   (ca36bad5c).
2. `DenseWeight arena exceeds free device memory` -> freed 45.4 GiB sat in
   the torch caching allocator -> `gc.collect()+torch.cuda.empty_cache()`
   before bind.
3. `decoder bundle must contain 768 keys, got 752` -> count formula ->
   `sum(11 if full_attn else 12 per layer)` (ddaf29e).
4. OOM inside profile_run's vision tower -> mm shell profiles dummy images
   (unspecified modality defaults to 999 per prompt) ->
   `limit_mm_per_prompt={"image":0,"video":0}` empties the encoder budget.
5. `AssertionError: qkv_dim=10240 != 2*H*K + HV*V` in qwen_triton_warmup ->
   those kernels are never invoked on the TAPID path -> early return for
   Tapid* runners (cc8acc50d).
6. set_program hung 600 s then "rejected" -> NOT a program rejection
   (invalid programs are rejected in <1 s with stderr); the device ack never
   arrived -> persistent kernel never went resident. Bisected with torch
   ballast: 45 GiB OK, 50 GiB hang -> **residency fails below ~8 GiB free**.
   Fix: `N_TOKEN_BUFFER` 15 -> 8, pools shrink ~9.3 GiB (a6f7547).
7. Config change had no effect -> stale `TAPID_PY_LIB` env var pointed at
   the old .so; run_e2e.sh honors it over the default path -> unset it and
   `make clean` rebuild. Kernel-side owners must be told about the
   N_TOKEN_BUFFER change.
8. `ValueError: Free memory ... less than desired GPU memory utilization`
   with a 1 GiB foreign process on the card -> auto-compute
   gpu_memory_utilization from measured free memory (run_tapid_vllm.py).
9. After the pool shrink the hang returned: the freed memory was eaten by
   KV cache (free-at-arm = total x (1 - util) holds exactly) -> cap util at
   `min(free/total - 0.01, 1 - 10 GiB/total)` ~ 0.874 so ~10 GiB stays free
   at arm time.
10. Post-prefill hang: see "Known issue" above.

## Plain-vLLM baseline (no TAPID): bf16, TF32 off

`run_vllm_baseline.py` in the vLLM repo (commits 457a18865, bc48d6f3f) is
the comparison point. It mirrors the TAPID door's constraints — one request
per generate call, prefix caching off, enforce-eager, mm limits 0 — and
prints a `BASELINE prefill: tokens=N wall=Xs (Y tok/s)` line per prompt.

```bash
cd $VLLM_REPO && source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=6          # same single card as the TAPID run
python run_vllm_baseline.py --model /data/models/Qwen3.6-27B     --max-model-len 2048 --max-tokens 1     --prompt "The capital of France is"     --prompt "$(python -c "print('hello ' * 1020)")"
```

dtype is bfloat16, matching the TAPID door's weight config; **float32 is
refused** — the model's GDN layers hard-reject FP32
(ChunkGatedDeltaRuleFunction does not support float32; observed on the
cloud 2026-09-22). bf16 27B (~54 GiB) fits one 80 GB card, so the default
`--tp 1` keeps the baseline on the same one-card footprint as TAPID. TF32
is killed by `NVIDIA_TF32_OVERRIDE=0` (set before CUDA init, inherited by
TP workers) plus `torch.backends` toggles.

Reading the numbers: `wall=` includes a few ms of engine
scheduling/sample overhead that the TAPID `door=` line does not.

## Measurement mode: lm_head bypass + concurrency bench (2026-09-22)

The post-prefill sampling freeze (lm_head GEMM never executes under the
resident persistent kernel) is UNSOLVED and closed: SM starvation was ruled
out by a 64-worker build freezing identically, and no device-level debugger
is available on the box. Measurement proceeds around it:

* `TAPID_SKIP_LM_HEAD=1` (tapid_model_runner.py, armed only): replaces
  `compute_logits` with a zeros tensor. Sampled tokens are meaningless; the
  sampler/output machinery runs unmodified and the engine survives past the
  first prefill. `_TAPID_PREFILL_LOG_EVERY` is 1, so every prefill prints its
  `door=` line.
* `N_WORK_SLABS` 3 -> 16 (config.cuh): covers 4 concurrent prefill pipelines
  (per-batch slab sets x 4 in flight; ~2.7 GiB). Revert after the campaign.

### Serial (vLLM path, TAPID arms once, 3 lengths x 3 reps)

Launch through run_e2e.sh: it sets PYTHONPATH
($VLLM_REPO:$TAPID_REPO:$TAPID_REPO/python), TAPID_PY_LIB and
VLLM_LOGGING_LEVEL=INFO (without it the door= lines are swallowed).
run_tapid_vllm.py re-derives those from $TAPID_REPO when invoked directly,
and fails fast if TAPID_REPO is unset.

```bash
export TAPID_REPO=/path/to/gpu_daemon   # the vllm_integration checkout
cd $VLLM_REPO && source .venv/bin/activate
TAPID_SKIP_LM_HEAD=1 CUDA_VISIBLE_DEVICES=6 \
./run_e2e.sh --model /data/models/Qwen3.6-27B \
    --max-model-len 2048 --bench-tokens 4,64,1024 --bench-reps 3
```

Read the `TAPID prefill #N: rows=... door=...` lines (rows = length). The
`BENCH serial length=... wall=` line is whole-call wall including engine
overhead.

### Parallel (direct TAPID, no vLLM: 4 prefills in flight)

```bash
cd $TAPID_REPO
python models/model_assembly/qwen3_6_27b_dense/prefill_bench.py \
    --model /data/models/Qwen3.6-27B --lengths 4,64,1024 --reps 3 --width 4
```
(no PYTHONPATH needed: the script locates the repo from its own path)

Rebuild first (`make -j32 tapid-pyshim ARCH=sm_80 PROFILE=a100` — N_WORK_SLABS changed).
The script launches the persistent kernel once, then per length runs 3 serial
prefills (`SERIAL rows=... door=`) and 3 rounds of 4 back-to-back submits
into the terminal/input pools followed by 4 fetches (`PARALLEL w=4 ...
per-batch=[...]`); per-batch arrival times show how much the pipelines
actually overlap inside the kernel.

### Parallel (vLLM path: 4 concurrent requests, one TAPID batch EACH)

The door splits a step per request: every request becomes its own TAPID
batch with its own request_id, landing in its own input buffer / terminal
slot. All submits are queued before any fetch waits (submit_v2 only
enqueues), so the N pipelines overlap inside the kernel — the vLLM-level
equivalent of the kernel-side in-flight test. Each request is still checked
computed==0 (decode/chunked stay refused) and bounded by the 2560-row
buffer individually. The door= log shows submit= and the cumulative
per-request arrival list batches=[...]: if the arrivals cluster well below
N x the serial door, the pipelines really overlapped.

The scheduler budget is necessary but NOT sufficient for one step:
V1 scheduling is greedy and never waits to batch — an idle engine runs
a step with the FIRST request alone, so N submissions become a 1 +
(N-1) pair of steps (measured: 4 requests -> prefill with reqs=[x]
then prefill with reqs=[x, x, x]). To get N requests in ONE step,
submit N+1 (the first one is sacrificed to the idle-engine race):
--bench-parallel 5 -> a step with 4 batches. Budget must still cover
the step: --max-model-len >= N x the largest length.

Constraint on the multi-request path: after the door, the stream
recipe must match the serial path exactly — concat on HOST (numpy),
ONE H2D copy, ONE norm. torch.cat and back-to-back per-request H2D
copies never ran post-arm and wedge the main stream (py-spy pinned
the stall to the drain sync with all fetches already returned). The
`TAPID: submitted reqs=` marker separates submit-phase from
fetch-phase stalls; fetches heartbeat every 30s and a stalled fetch
ends in two tapid_debug_dump device snapshots before raising.

```bash
export TAPID_REPO=/path/to/gpu_daemon
cd $VLLM_REPO && source .venv/bin/activate
TAPID_SKIP_LM_HEAD=1 CUDA_VISIBLE_DEVICES=6 \
./run_e2e.sh --model /data/models/Qwen3.6-27B \
    --max-model-len 4096 --bench-tokens 4,64,1024 --bench-reps 3 \
    --bench-parallel 4
```

Per length: 3 serial rounds (1 request each) then 3 parallel rounds (4
concurrent requests, 4 separate terminals). Compare `BENCH serial` vs
`BENCH parallel` wall=; rows= is the step total, batches=[...] the
per-request arrivals.

Failure signature: `[gpu0] budget starve: pc=0 req=N want=4 free=0`
at the 2nd concurrent submit means the work-pool budget is 4, i.e. the
loaded libtapid_py.so predates b82260b (Makefile `SETFLAGS_pyshim`
overrode N_WORK_SLABS back down; serial prefills still work because a
finished batch returns its reserved set, so the run degrades to one
pipeline at a time). Fix: pull, `make clean && make -j32 tapid-pyshim
ARCH=sm_80 PROFILE=a100`, unset a stale `TAPID_PY_LIB`.
