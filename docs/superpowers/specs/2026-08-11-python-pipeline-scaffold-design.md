# Python Pipeline Scaffold — design

Date: 2026-08-11
Branch: `pipeline_scaffold` (from `4af218a`)
Status: design, approved approach A

## 1. Problem

Two open PRs (#84 GDN, #86 FFN/RMSNorm, #87 GDN prefill fixes) are landing the WorkerOP
bodies and SOPs for the Qwen3.6-27B GDN and FFN layers. Testing them today costs a C++
recompile per case and a C++ oracle lambda.

The two existing loops cover different halves and neither is the pipeline test:

| Loop | Binary | What it proves | Cost per case |
|---|---|---|---|
| `kdev.sh` | `qwen27b_kernel_test` | one WorkerOP body against a `.tapidgold`, hand-built `TileCtx`, no scheduler | row in `kKernels[]` + recompile |
| `sdev.sh` | `sop_gate_test` | one SOP through the real daemons: `SopFor`, per-stage extents, scratch claim/release, WaitList edges, weight stamping, terminal publication | TU + row in `kCases[]` + C++ oracle + recompile |

We want a third loop where authoring a case is **one python file**: input, weights and
oracle together, no harness recompile, real GPUs, real output.

## 2. Goal and non-goals

**Goal.** After an SOP author builds once, adding a pipeline test is adding one python
case file. The case supplies real weights from torch, installs a pipeline of one or more
registered SOP node kinds, feeds input, fetches real output, and diffs against a real
oracle.

**Non-goals.**

- `sop_gate_test` is **not** replaced or deprecated. It stays as the C++ acceptance gate
  and as the faithfulness reference the python scaffold is checked against (§8).
- No IPC/socket work. The scaffold is in-process by decision (§3).
- No multi-machine support. "Multi-node pipeline" here means a pipeline with several
  `Step`s (GDN alone, then GDN→FFN chained), not several machines. TAPID has no
  cross-machine transport.

## 3. Decision: python owns the weights, in-process

`HostScheduler::BindExpertPool(logical_id, void* base, ids, offsets_elems, n, dtype, ...)`
takes a **raw CUDA device pointer** and borrows the caller's allocation. From
`include/synthetic_expert_pool.cuh`:

> "In deployment the expert matrices are allocated and filled by somebody else: vLLM, a
> user PyTorch script, an HF loader. That owner hands TAPID a base pointer plus addressing
> metadata and keeps the allocation."

A Unix socket carries bytes, not device pointers, so this ownership model is inherently
in-process. Rather than fight it, the scaffold **takes the owner role**: python allocates
weights with torch and hands `tensor.data_ptr()` to the same door vLLM will use. That is
the design's intent, exercised.

Consequence: the scaffold links the engine as a shared library and holds `HostScheduler`
in the python process. It tests the library, not the `tapid start` daemon. The daemon
path stays available and unchanged; a socket-based variant (`cudaIpcMemHandle_t` over a
new verb) is a possible later addition and is explicitly out of scope here.

`ctypes` over a small `extern "C"` surface is chosen over pybind11: no new build
dependency, no artifact bound to a python version, and the repo already has precedent for
hand-mirrored ABI structs (`python/tapid/protocol.py` guarded by
`python/tests/test_protocol_abi.py`).

## 4. Findings that shape the design

1. **No layer-level golden exists.** Every case in `python/tapid/phase5b/golden_cases.py`
   is per-kernel (`case_rmsnorm`, `case_gdn_scan_prep`, `case_gdn_conv_silu`, …). A
   pipeline test needs `x → whole layer out`. `python/tapid/phase5b/golden_gdn.py` already
   imports the real HF module, so a layer golden can come from upstream transformers
   rather than from re-composing our own `ref_*` helpers — a stronger oracle than either
   existing loop has.
2. **`sop_gate_test` does not link the WorkerOP bodies.** `QWEN27B_KERNEL_SRCS`
   (`tests/qwen27b_ops/*.cu`) is referenced only by the `qwen27b_kernel_test` target
   (`Makefile:326`); `sop_gate_test` links `QWEN27B_SOP_SRCS` only. A SOP whose stages
   name bodies defined under `tests/qwen27b_ops/` resolves them to nothing there. The
   shim target links **both** sets.
3. **Node-kind ids are compile-time.** `BlockClass` values come from `REGISTER_SOP`, and
   `TapidRuntime::dump_config()` that lists them is C++-only. Python must not hardcode
   them; the shim exposes `tapid::RegistryList()` so a case names a SOP by string.
4. **Program caps are small.** `MAX_PROGRAM_SECTIONS=3`, `MAX_SECTION_STEPS=7` →
   `sizeof(SetProgramPayload)` = 296 B, at most 21 literal steps per install. Ample for
   1–2 layer tests; repeats multiply layers, not distinct kinds.
5. **A resident `omni_entry` blocks every later kernel launch on that device.** Found on
   hardware, not by reading: the `ffn` case wedged for 600 s with no error from either
   side. `omni_entry` is a persistent grid that holds the device and never yields, so a
   CUDA kernel launched after `LaunchAll` is never scheduled —
   `torch.zeros(..., device='cuda')` is a fill *kernel*, so it hangs forever.
   `sop_gate_test` stages weights after launch and is fine only because its poke is a
   `cudaMemcpy`: a copy-engine DMA proceeds alongside a resident kernel; a kernel does
   not. Any staging that runs torch ops must therefore happen **before** `LaunchAll`,
   which is also the first of the two safe windows `BindExpertPool` documents. This is
   why the runner opens one session per case (§5.3) rather than sharing one.

## 5. Architecture

Five components. Each is independently testable.

### 5.1 `src/tapid/pyshim.cu` — the `extern "C"` boundary

Opaque session handle; no C++ type crosses the boundary; nothing throws (every entry is
wrapped in a catch-all that records a thread-local message and returns non-zero).

```c
typedef struct TapidSession TapidSession;

/* lifecycle */
TapidSession* tapid_open(const int* gpu_ids, uint32_t n, int synthetic_experts);
int           tapid_launch(TapidSession*);
void          tapid_close(TapidSession*);

/* weights — python owns the allocation and keeps it alive */
int tapid_bind_expert_pool(TapidSession*, int logical_id, void* base,
                           const uint32_t* ids, const uint32_t* offsets_elems,
                           uint32_t n, uint32_t dtype);
int tapid_expert_pool_bound(TapidSession*);

/* program */
int tapid_set_program(TapidSession*, const void* payload, size_t nbytes,
                      uint32_t timeout_ms);

/* data */
int     tapid_submit(TapidSession*, uint64_t rid, const float* data, size_t n,
                     uint32_t n_rows, uint32_t n_cols, uint32_t expert_hint);
int64_t tapid_fetch(TapidSession*, uint64_t rid, uint32_t timeout_ms,
                    float* out, size_t cap, uint32_t* out_rows,
                    uint32_t* out_cols);       /* active elements, <0 on error */

/* introspection */
int         tapid_registry_list(char* buf, size_t cap);  /* "plane\tid\tname\n" lines */
int         tapid_abi_sizes(uint32_t* out, size_t n);    /* pure; no CUDA */
const char* tapid_last_error(void);
```

Two entries earn their place beyond mere plumbing:

- **`tapid_abi_sizes`** returns `sizeof(Step)`, `sizeof(ProgramSection)`,
  `sizeof(SetProgramPayload)`, `MAX_PROGRAM_SECTIONS`, `MAX_SECTION_STEPS`,
  `MAX_PROGRAM_STEPS`, `MAX_DEVICES`, `N_TOKEN_BUFFER`, `EXPERT_DIM_0`. Python asserts its
  ctypes mirror against these at import, so a `config.cuh` change fails loudly at startup
  instead of corrupting a payload silently. This checks against the *compiled binary*,
  which `test_protocol_abi.py`'s hardcoded constants cannot do.
- **`tapid_registry_list`** removes the last reason for python to know a `BlockClass`
  number (finding 3).

### 5.2 Makefile target `tapid-pyshim` → `build/libtapid_py.so`

TU set = `SOP_TEST_LIB_CU_SRCS` + `CPP_SRCS` + `tests/sop_test_sops.cu` +
`$(QWEN27B_SOP_SRCS)` + `$(QWEN27B_KERNEL_SRCS)` + `src/tapid/pyshim.cu`. Including
`sop_test_sops.cu` lets a python case reuse the Step-3 gate SOPs (`chain`, `ffn`,
`residual`) as porting references; including `QWEN27B_KERNEL_SRCS` fixes finding 2 for
this target.

The project builds with `-rdc=true`, so a shared library needs its own `-fPIC` object set
and a device-link step. This follows the existing flag-set idiom (`build/o-trace/` via
`setobj`/`LINK_SET`) with a new `pyshim` set:

```
nvcc … -Xcompiler -fPIC -dc  <each>.cu     -o build/o-pyshim/<each>.o
nvcc … -Xcompiler -fPIC -dlink build/o-pyshim/*.o -o build/libtapid_py_dlink.o
nvcc … -Xcompiler -fPIC -shared build/o-pyshim/*.o build/libtapid_py_dlink.o \
        -o build/libtapid_py.so
```

Static targets keep their own object sets, so existing binaries are byte-for-byte
unaffected.

### 5.3 `python/tapid/bench/` — the scaffold package

| Module | Responsibility |
|---|---|
| `abi.py` | ctypes mirrors of `Step`, `ProgramSection`, `SetProgramPayload`; import-time check against `tapid_abi_sizes` |
| `session.py` | `Session` — ctypes bindings, context manager, `bind_expert_pool(tensor, ids, offsets)`, raises `TapidError` from `tapid_last_error` |
| `pipeline.py` | `Pipeline(["gdn", "ffn"])` — resolves names to ids via `registry_list`, emits a `SetProgramPayload`, marks the last step `TERMINAL\|TERMINAL_META` |
| `golden.py` | reads `.tapidgold`, mirroring `include/models/golden_loader.cuh` |
| `case.py` | `Case` dataclass: name, blurb, pipeline, `weights()`, `make_input()`, `expect()`, tol |
| `runner.py` | CLI: `python -m tapid.bench [case…] --gpus 1,2,5 --list` |
| `cases/` | **one file per case — the only thing an SOP author adds** |

`Pipeline` deliberately mirrors `BuildProgram` in `tests/sop_gate_test.cu:277` so the two
runners install identical programs for the same node-kind list. That equivalence is what
makes §8's cross-check meaningful.

### 5.4 `scripts/pdev.sh` — the third loop

Same ergonomics as `kdev.sh`/`sdev.sh`: `--list`, `--clean`, case selectors, `ARCH`/`GPUS`
/`TIMEOUT` env, exit code never taken through a pipe. `./scripts/pdev.sh gdn` builds the
shim then runs the python runner.

### 5.5 Layer-level goldens

New `case_gdn_layer` and `case_ffn_layer` in `golden_cases.py`, generated from the real HF
module through the machinery `golden_gdn.py` already has. Each emits `x`, every weight
tensor, and `expected` into one `.tapidgold`. This answers the oracle question and the
weight-source question with one artifact, and the same file remains readable by
`kdev.sh`'s loader.

## 6. Data flow

```
python case file
  ├─ weights  torch.Tensor (device) ──data_ptr()──→ tapid_bind_expert_pool
  ├─ pipeline ["gdn"] ──registry_list──→ ids ──→ SetProgramPayload ──→ tapid_set_program
  ├─ input    x ─────────────────────────────────────────────────────→ tapid_submit
  └─ oracle   expected ←── .tapidgold (HF reference)
                                                       tapid_fetch ──→ diff ──→ PASS/FAIL
```

Lifetime rule, enforced in `Session`: a bound weight tensor must outlive the session.
`bind_expert_pool` keeps a python reference to the tensor so a case cannot let torch free
an allocation the engine is still reading.

## 7. Error handling

- Every shim entry returns `int` (`0` = ok) or a negative count; python raises
  `TapidError(tapid_last_error())`. No exception crosses the C boundary.
- `Session.submit` refuses when `tapid_expert_pool_bound()` is false, naming
  `BindExpertPool` — otherwise an unbound pool surfaces as a silent wrong answer.
- `fetch` timeout is reported as a FAIL carrying `sdev.sh`'s diagnosis text: a stage `dep`
  too weak to gate the next stage leaves the WaitList holding tiles forever.
- `set_program` rejection names the likely cause: an unregistered node kind, or declared
  demand exceeding `N_WORK_SLABS`.
- ABI mismatch at import aborts with both the compiled and the expected sizes.

## 8. Testing

1. **`python/tests/test_bench_abi.py`** — ctypes struct sizes against `tapid_abi_sizes`.
   Needs the `.so` but no GPU, since `tapid_abi_sizes` touches no CUDA.
2. **Faithfulness cross-check.** Port the existing `example`, `chain`, `residual` and
   `ffn` cases from `kCases[]` to python. `pdev.sh <case>` must agree with
   `sdev.sh <case>` — same program, same input, same numbers. This is the acceptance
   criterion for the scaffold itself: it proves the python path is not a parallel
   half-truth, and it is why `sop_gate_test` must survive.
3. **Real target.** `gdn` and `ffn` layer cases against the HF-derived layer goldens.

## 9. Landing order

Each step ends compiled and GPU-verified before the next begins.

1. **DONE** — shim + Makefile target + `abi.py`. `-fPIC` device-link into a `.so` works;
   7/7 ABI tests pass without a GPU.
2. **DONE** — `set_program` + `submit` + `fetch`; ported `example`, `chain`, `residual`.
   All three PASS at max|err| = 0.000e+00, and `sdev.sh` gives the identical result on
   the same four GPUs. The scaffold is faithful to the C++ gate.
3. **DONE** — `bind_expert_pool` from torch; ported `ffn`. PASS at max|err| = 1.077e-06
   (tol 1e-4) over a 16 GiB pool this python process allocated and owns. Full suite
   4/4 in 49.7 s.
4. **TODO** — layer goldens from HF (`case_gdn_layer`, `case_ffn_layer`); `gdn` case.
   Blocked on nothing in this repo; wants PR #84/#87 merged so the GDN SOP and its
   bodies are in the tree.
5. **TODO** — `pdev.sh` docs pass, and a `--compare-sdev` mode that runs both runners
   and diffs, so the faithfulness check is one command rather than two.

Verified on 4× L20X, CUDA 13.0, `ARCH=sm_89`.

## 10. Device-count note

`MAX_DEVICES` is 4, but `HostScheduler::Initialize` accepts 1..`MAX_DEVICES`, so the
scaffold runs on fewer. `sop_gate_test` hard-requires exactly `MAX_DEVICES` devices and
SKIPs below that — use 4 when cross-checking the two runners against each other.

## 11. Review hardening

The initial scaffold is hardened at the three boundaries identified during PR review:

1. FFN weight staging allocates and synchronizes torch tensors on the physical GPU mapped
   to logical device 0 (`session.gpu_ids[0]`), so `--gpus 1` never binds a `cuda:0`
   allocation to the worker running on physical GPU 1.
2. Oracle comparison rejects non-finite results, expected values, and derived errors at
   the first affected index. A NaN can therefore never leave `max_err` at zero and report
   `PASS`.
3. `tapid_submit` rejects `expert_hint >= MAX_EXPERT_ID` before forwarding to
   `HostScheduler::SubmitToken`, preventing `RouteToDevice` from indexing the routing map
   out of bounds. This validation remains in the C boundary because ctypes converts
   negative Python integers to `uint32_t` before the call.

Each rule receives a focused regression test. The FFN and comparison tests exercise
Python behavior without a GPU; the shim rule is pinned by a source-boundary contract and
the rebuilt shared library.
