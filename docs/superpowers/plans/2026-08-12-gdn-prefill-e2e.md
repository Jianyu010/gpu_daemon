# GDN Prefill Numerical E2E Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the seven-stage GDN prefill SOP pass both `sdev.sh gdn` and `pdev.sh gdn` against one deterministic, independent PyTorch numerical oracle, while importing PR #86's RMSNorm WorkerOP and leaving TAPID core untouched.

**Architecture:** A reduced-width 257-row fixture registers a separate test node kind but reuses the production GDN WorkerOP IDs. A public model/test header carries the packed dimension word and deterministic expert-weight offsets; all weighted bodies retain their direct-pointer `kdev` path and add a packed-base path selected through `ctx.params`. Two custom developer tile strategies provide full-row RMSNorm jobs and sequence-wide scan jobs, while one shared `.tapidgold` file supplies input, packed weights, metadata, and expected output to both C++ and Python pipeline runners.

**Tech Stack:** CUDA C++17, TAPID public WorkerOP/SOP SDK, PyTorch FP32, pytest, Make, `canhazgpu` (`gpu run`) on `gpu_node`.

---

## File map

- Create `include/models/gdn_prefill_e2e.cuh`: reduced fixture dimensions, packed `split_k` encoding/decoding, weight-pack offsets, padded pack size, and the test node kind.
- Create `python/tapid/phase5b/cases_dev/gdn_prefill_e2e.py`: deterministic synthetic tensors, packed weights, and the independent full-prefill PyTorch oracle.
- Create `python/tests/test_gdn_prefill_e2e.py`: numerical, determinism, sensitivity, shape, and pack-layout tests.
- Create `python/tests/test_gdn_sop_source.py`: source-level guard for stage count, scratch depth, weight source, dependencies, custom strategies, build wiring, and no core changes.
- Create `python/tapid/bench/cases/gdn.py`: `pdev` case that reads the shared golden and binds a compact torch-owned expert allocation.
- Create `tests/qwen27b_ops/rmsnorm_workerop.cu`: exact WorkerOP body from PR #86.
- Modify `tests/qwen27b_kernel_test.cu`: enable the existing RMSNorm golden row.
- Modify `tests/qwen27b_ops/gdn_input_proj.cu`: decode dimensions, append metadata, and resolve qkvz/ba from the packed base.
- Modify `tests/qwen27b_ops/gdn_conv_silu.cu`: use decoded QKV width and packed convolution offset.
- Modify `tests/qwen27b_ops/gdn_scan_prep.cu`: use decoded dimensions and packed `A_log`/`dt_bias` offsets.
- Modify `tests/qwen27b_ops/gdn_scan.cu`: validate decoded dimensions and support the sequence-wide scan strategy.
- Modify `tests/qwen27b_ops/gdn_gate_norm.cu`: use decoded value-head dimensions and packed norm-scale offset.
- Modify `tests/qwen27b_ops/gdn_out_proj_accum.cu`: use the packed output-projection offset.
- Modify `tests/qwen27b_sops/gdn_sop.cuh`: expose the reduced fixture node kind.
- Modify `tests/qwen27b_sops/gdn_sop.cu`: register tile strategies plus corrected production and reduced E2E SOPs.
- Modify `tests/sop_gate_test.cu`: replace the stale placeholder with a golden-driven GDN case and stage its packed weights.
- Modify `Makefile`: link WorkerOP TUs into `sdev`, use four work slabs for the two GDN pipeline runners, and keep object flag sets ABI-consistent.
- Modify `python/tapid/phase5b/golden_gdn.py`: replace the accidental C++ `//` token with valid Python syntax so the Python test suite can import the module.
- Generate `golden/tiny/gdn_prefill_e2e.tapidgold`: shared, deterministic fixture consumed by both runners.

## Invariants for every task

- Do not modify any file under `src/`, `include/tapid/`, or any TAPID core header.
- Run GPU work only through `gpu run`; do not launch a bare CUDA process and do not borrow a reservation.
- Keep isolated `kdev` cases in direct-pointer mode by leaving the packed flag clear.
- Keep all acceptance math FP32 and compare the final 257×128 tensor, not an identity/zero surrogate.

### Task 1: Lock the reduced fixture and packed-weight contract

**Files:**
- Create: `include/models/gdn_prefill_e2e.cuh`
- Create: `python/tests/test_gdn_sop_source.py`

- [ ] **Step 1: Write the failing source-contract test**

```python
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_gdn_fixture_contract_is_public_and_core_free():
    contract = (ROOT / "include/models/gdn_prefill_e2e.cuh").read_text()
    assert "kRows = 257u" in contract
    assert "kHidden = 128u" in contract
    assert "kKeyHeads = 2u" in contract
    assert "kKeyHeadDim = 16u" in contract
    assert "kValueHeads = 6u" in contract
    assert "kValueHeadDim = 16u" in contract
    assert "kPackedFlag" in contract
    assert "EncodeParams" in contract and "DecodeParams" in contract
    assert "WeightLayout" in contract and "kPaddedWeightElements = 131072u" in contract
    assert "include/tapid/" not in contract
```

- [ ] **Step 2: Run the test and verify the missing-header failure**

Run: `PYTHONPATH=python pytest -q python/tests/test_gdn_sop_source.py::test_gdn_fixture_contract_is_public_and_core_free`

Expected: FAIL with `FileNotFoundError: ... include/models/gdn_prefill_e2e.cuh`.

- [ ] **Step 3: Add the complete public fixture contract**

Use this bit allocation in `KernelParams.gemm.split_k`: bit 31 packed-mode flag, bits 0–5 key heads, 6–13 key width, 14–19 value heads, and 20–27 value width. Reject zero dimensions and values that exceed their fields.

```cpp
#ifndef MODELS_GDN_PREFILL_E2E_CUH
#define MODELS_GDN_PREFILL_E2E_CUH

#include <cstddef>
#include <cstdint>
#include "buffer_types.cuh"

namespace qwen27b::gdn_e2e {

inline constexpr uint32_t kRows = 257u;
inline constexpr uint32_t kHidden = 128u;
inline constexpr uint32_t kKeyHeads = 2u;
inline constexpr uint32_t kKeyHeadDim = 16u;
inline constexpr uint32_t kValueHeads = 6u;
inline constexpr uint32_t kValueHeadDim = 16u;
inline constexpr uint32_t kConvWidth = 4u;
inline constexpr uint32_t kQkv = 2u * kKeyHeads * kKeyHeadDim +
                                 kValueHeads * kValueHeadDim;
inline constexpr uint32_t kValue = kValueHeads * kValueHeadDim;
inline constexpr uint32_t kBa = 2u * kValueHeads;
inline constexpr uint32_t kProjected = kQkv + kValue + kBa + 4u;
inline constexpr uint32_t kScanned = 2u * kValue;
inline constexpr uint32_t kPaddedWeightElements = 131072u;
inline constexpr BlockClass kNodeKind = (BlockClass)41;
inline constexpr DirectiveType kFullRowDirective = (DirectiveType)202;
inline constexpr DirectiveType kSequenceScanDirective = (DirectiveType)203;

inline constexpr uint32_t kPackedFlag = 0x80000000u;
struct Dims { uint32_t nk, dk, nv, dv; };

__host__ __device__ constexpr uint32_t EncodeParams(Dims d, bool packed) {
    return (packed ? kPackedFlag : 0u) | (d.nk & 0x3fu) |
           ((d.dk & 0xffu) << 6u) | ((d.nv & 0x3fu) << 14u) |
           ((d.dv & 0xffu) << 20u);
}

__host__ __device__ constexpr bool DecodeParams(uint32_t word, Dims* d) {
    if (d == nullptr) return false;
    *d = Dims{word & 0x3fu, (word >> 6u) & 0xffu,
              (word >> 14u) & 0x3fu, (word >> 20u) & 0xffu};
    return d->nk != 0u && d->dk != 0u && d->nv != 0u && d->dv != 0u &&
           d->nv % d->nk == 0u;
}

__host__ __device__ constexpr bool IsPacked(uint32_t word) {
    return (word & kPackedFlag) != 0u;
}

struct WeightLayout {
    size_t rms, qkvz, ba, conv, a_log, dt_bias, gate_norm, out_proj, used;
};

__host__ __device__ constexpr WeightLayout MakeWeightLayout(uint32_t hidden, Dims d) {
    const size_t qkv = 2u * d.nk * d.dk + d.nv * d.dv;
    const size_t value = d.nv * d.dv;
    WeightLayout o{};
    o.rms = 0u;
    o.qkvz = o.rms + hidden;
    o.ba = o.qkvz + (size_t)hidden * (qkv + value);
    o.conv = o.ba + (size_t)hidden * (2u * d.nv);
    o.a_log = o.conv + qkv * kConvWidth;
    o.dt_bias = o.a_log + d.nv;
    o.gate_norm = o.dt_bias + d.nv;
    o.out_proj = o.gate_norm + value;
    o.used = o.out_proj + value * hidden;
    return o;
}

inline constexpr Dims kDims{kKeyHeads, kKeyHeadDim, kValueHeads, kValueHeadDim};
static_assert(MakeWeightLayout(kHidden, kDims).used == 47468u);
static_assert(MakeWeightLayout(kHidden, kDims).used < kPaddedWeightElements);

}  // namespace qwen27b::gdn_e2e
#endif
```

- [ ] **Step 4: Run the source-contract test**

Run: `PYTHONPATH=python pytest -q python/tests/test_gdn_sop_source.py::test_gdn_fixture_contract_is_public_and_core_free`

Expected: `1 passed`.

- [ ] **Step 5: Commit the contract**

```bash
git add include/models/gdn_prefill_e2e.cuh python/tests/test_gdn_sop_source.py
git commit -m "test: define reduced GDN prefill fixture"
```

### Task 2: Import and prove PR #86 RMSNorm

**Files:**
- Create: `tests/qwen27b_ops/rmsnorm_workerop.cu`
- Modify: `tests/qwen27b_kernel_test.cu`

- [ ] **Step 1: Enable the existing RMSNorm kernel row before adding the body**

```cpp
{"rmsnorm", qwen27b::op::RmsNorm, 1, 1,
 {"x", nullptr}, {"weight", nullptr, nullptr}, "expected", 1e-4f, 1e-4f},
```

- [ ] **Step 2: Run the GPU test and verify registration is absent**

Run on `gpu_node` through `gpu run`:

```bash
gpu run --gpus 1 --wait 60m --timeout 15m --note "PR87 RMSNorm red gate" -- \
  bash -lc 'cd "$HOME/software/gpu_daemon" && PATH=/usr/local/cuda/bin:$PATH ARCH=sm_89 GPUS=0 ./scripts/kdev.sh rmsnorm'
```

Expected: FAIL/`NOT REGISTERED` for op 64.

- [ ] **Step 3: Copy the WorkerOP from the fetched PR #86 ref exactly**

Run locally: `git show origin/pr-86:tests/qwen27b_ops/rmsnorm_workerop.cu`

Use the displayed blob as the complete input to `apply_patch` at `tests/qwen27b_ops/rmsnorm_workerop.cu`. Do not cherry-pick PR #86; its core ABI changes are out of scope. Preserve the body’s full-row refusal:

```cpp
ctx.K != ctx.N || ctx.col_beg != 0u || ctx.col_end != ctx.N
```

- [ ] **Step 4: Re-run RMSNorm through `gpu run`**

Expected: `[PASS] rmsnorm` with a finite golden diff below `1e-4`.

- [ ] **Step 5: Commit the isolated import**

```bash
git add tests/qwen27b_ops/rmsnorm_workerop.cu tests/qwen27b_kernel_test.cu
git commit -m "feat: import RMSNorm WorkerOP from PR 86"
```

### Task 3: Build the independent numerical oracle and shared golden

**Files:**
- Create: `python/tapid/phase5b/cases_dev/gdn_prefill_e2e.py`
- Create: `python/tests/test_gdn_prefill_e2e.py`
- Modify: `python/tapid/phase5b/golden_gdn.py`
- Generate: `golden/tiny/gdn_prefill_e2e.tapidgold`

- [ ] **Step 1: Add failing oracle tests**

```python
import torch
from tapid.phase5b.cases_dev.gdn_prefill_e2e import build_case, ref_gdn_prefill


def test_fixture_shapes_and_nontrivial_output():
    case = build_case()
    assert case["x"].shape == (257, 128)
    assert case["packed_weights"].shape == (131072,)
    assert case["dims"].tolist() == [257, 128, 2, 16, 6, 16]
    assert case["expected"].shape == (257, 128)
    assert torch.isfinite(case["expected"]).all()
    assert not torch.allclose(case["expected"], case["x"], atol=1e-6, rtol=0)
    assert case["expected"].abs().max().item() > 1e-3


def test_oracle_is_deterministic_and_weight_sensitive():
    a = build_case()
    b = build_case()
    assert all(torch.equal(a[k], b[k]) for k in a)
    changed = a["packed_weights"].clone()
    changed[128] += 0.01
    perturbed = ref_gdn_prefill(a["x"], changed)
    assert not torch.allclose(perturbed, a["expected"], atol=1e-6, rtol=0)
```

- [ ] **Step 2: Run the tests and verify import failure**

Run: `PYTHONPATH=python pytest -q python/tests/test_gdn_prefill_e2e.py`

Expected: collection ERROR with `ModuleNotFoundError` for `gdn_prefill_e2e`.

- [ ] **Step 3: Implement deterministic input/weights and the vectorized reference**

Use only fixed index formulas (no unseeded RNG):

```python
ROWS, HIDDEN, NK, DK, NV, DV = 257, 128, 2, 16, 6, 16
QKV, VALUE, BA = 160, 96, 12
PACKED = 131072


def wave(n: int, scale: float, phase: int) -> torch.Tensor:
    i = torch.arange(n, dtype=torch.int64)
    return ((((i * 37 + phase) % 101).float() - 50.0) / 50.0) * scale
```

Fill every logical region with a distinct phase and bounded scale: input `0.20`, RMS scale `1 + wave(..., 0.08, 3)`, qkvz/ba matrices `0.035`, convolution `0.12` plus a positive current-tap bias, `A_log` around `-2.0`, `dt_bias` around `-1.0`, gate scale around `1.0`, and output projection `0.04`. Keep the unused tail of the packed tensor zero.

Implement `ref_gdn_prefill(x, packed)` as mathematically separate PyTorch operations:

```python
rms = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * rms_scale
qkvz = rms @ w_qkvz
ba = rms @ w_ba
qkv = qkvz[:, :QKV]
z = qkvz[:, QKV:]
padded = torch.nn.functional.pad(qkv.T.unsqueeze(0), (3, 0))
conv = torch.nn.functional.conv1d(padded, conv_weight.unsqueeze(1), groups=QKV).squeeze(0).T
conv = torch.nn.functional.silu(conv)
q, k, v = torch.split(conv, [NK * DK, NK * DK, NV * DV], dim=-1)
q = torch.nn.functional.normalize(q.view(ROWS, NK, DK), dim=-1, eps=1e-6)
k = torch.nn.functional.normalize(k.view(ROWS, NK, DK), dim=-1, eps=1e-6)
b, a = ba.chunk(2, dim=-1)
g = -torch.exp(a_log) * torch.nn.functional.softplus(a + dt_bias)
beta = torch.sigmoid(b)
```

For the zero-state recurrence, loop only over sequence rows; vectorize all heads and dimensions. Expand q/k from two key heads to six value heads with `repeat_interleave(NV // NK, dim=1)`, keep `state` shaped `[NV, DV, DK]`, compute `kv_mem = einsum("hdk,hk->hd", state, k_t)`, update with `einsum("hd,hk->hdk", delta, k_t)`, and emit `einsum("hdk,hk->hd", state, q_t / sqrt(DK))`. Finish with per-head RMSNorm, `silu(z)` gating, `@ w_out`, and `+ x`.

Export:

```python
def build_case(_dims=None):
    x, packed = make_fixture()
    return {
        "x": x,
        "packed_weights": packed,
        "dims": torch.tensor([ROWS, HIDDEN, NK, DK, NV, DV], dtype=torch.int32),
        "layout": torch.tensor(layout_offsets(), dtype=torch.int64),
        "expected": ref_gdn_prefill(x, packed),
    }

CASES = {"gdn_prefill_e2e": build_case}
EXTRA_DIMS = {"tiny": {"gdn_prefill_rows": ROWS}}
```

- [ ] **Step 4: Fix the existing Python syntax error needed for collection**

In `python/tapid/phase5b/golden_gdn.py`, change:

```python
"x": torch.cat([q, k, v, g, beta, dim_tail], dim=-1).contiguous(),  // alias for test
```

to:

```python
"x": torch.cat([q, k, v, g, beta, dim_tail], dim=-1).contiguous(),  # alias for test
```

- [ ] **Step 5: Run numerical tests and generate the shared golden**

Run:

```bash
PYTHONPATH=python pytest -q python/tests/test_gdn_prefill_e2e.py
PYTHONPATH=python python scripts/gen_golden.py --tier tiny --case gdn_prefill_e2e
sha256sum golden/tiny/gdn_prefill_e2e.tapidgold
PYTHONPATH=python python scripts/gen_golden.py --tier tiny --case gdn_prefill_e2e
sha256sum golden/tiny/gdn_prefill_e2e.tapidgold
```

Expected: tests PASS; both SHA-256 lines are identical.

- [ ] **Step 6: Commit oracle and golden**

```bash
git add python/tapid/phase5b/cases_dev/gdn_prefill_e2e.py \
  python/tests/test_gdn_prefill_e2e.py python/tapid/phase5b/golden_gdn.py \
  golden/tiny/gdn_prefill_e2e.tapidgold
git commit -m "test: add numerical GDN prefill oracle"
```

### Task 4: Add packed-mode dimension and weight resolution to WorkerOPs

**Files:**
- Modify: `tests/qwen27b_ops/gdn_input_proj.cu`
- Modify: `tests/qwen27b_ops/gdn_conv_silu.cu`
- Modify: `tests/qwen27b_ops/gdn_scan_prep.cu`
- Modify: `tests/qwen27b_ops/gdn_scan.cu`
- Modify: `tests/qwen27b_ops/gdn_gate_norm.cu`
- Modify: `tests/qwen27b_ops/gdn_out_proj_accum.cu`
- Modify: `python/tests/test_gdn_sop_source.py`

- [ ] **Step 1: Add a failing source test for dual-mode body resolution**

```python
def test_every_weighted_gdn_body_supports_the_packed_fixture():
    files = ["gdn_input_proj.cu", "gdn_conv_silu.cu", "gdn_scan_prep.cu",
             "gdn_gate_norm.cu", "gdn_out_proj_accum.cu"]
    for name in files:
        src = (ROOT / "tests/qwen27b_ops" / name).read_text()
        assert 'models/gdn_prefill_e2e.cuh' in src
        assert "IsPacked(ctx.params.gemm.split_k)" in src
        assert "MakeWeightLayout" in src
```

- [ ] **Step 2: Verify the test fails on the current hardcoded bodies**

Run: `PYTHONPATH=python pytest -q python/tests/test_gdn_sop_source.py::test_every_weighted_gdn_body_supports_the_packed_fixture`

Expected: FAIL first on `gdn_input_proj.cu`.

- [ ] **Step 3: Add the same decode preamble to all six GDN bodies**

```cpp
#include "models/gdn_prefill_e2e.cuh"

const uint32_t packed_word = ctx.params.gemm.split_k;
qwen27b::gdn_e2e::Dims dims{};
const bool packed = qwen27b::gdn_e2e::IsPacked(packed_word);
if (packed && !qwen27b::gdn_e2e::DecodeParams(packed_word, &dims)) return false;
```

When `packed == false`, preserve the existing tail/fallback dimension logic exactly so all current per-WorkerOP goldens remain valid.

- [ ] **Step 4: Generalize input projection**

In packed mode derive `QKV_DIM`, `V_DIM`, `QKVZ_DIM`, and `BA_DIM` from `dims`, use `MakeWeightLayout(ctx.K, dims)`, set `w_qkvz = ctx.weight(0) + layout.qkvz` and `w_ba = ctx.weight(0) + layout.ba`, and treat the final four output columns as metadata rather than GEMM columns:

```cpp
if (col_end > QKVZ_DIM + BA_DIM) {
    for (uint32_t i = ctx.tl.linear_id;
         i < (row_end - row_beg) * 4u; i += ctx.tl.stride) {
        const uint32_t r = row_beg + i / 4u;
        const uint32_t j = i % 4u;
        const float meta[4] = {(float)dims.nk, (float)dims.dk,
                               (float)dims.nv, (float)dims.dv};
        ctx.out()[(uint64_t)r * N + QKVZ_DIM + BA_DIM + j] = meta[j];
    }
}
```

Clip both GEMM ranges before the metadata tail. Use `weight_stride=QKVZ_DIM` for qkvz and `BA_DIM` for ba.

- [ ] **Step 5: Generalize convolution and scan preparation**

For convolution, set `QKV_DIM = 2*dims.nk*dims.dk + dims.nv*dims.dv` and packed weight `ctx.weight(0) + layout.conv`; pass through z, ba, and metadata unchanged. For scan preparation, obtain dimensions from the preserved input tail, validate them against decoded packed dimensions, and use:

```cpp
const float* a_log = packed ? ctx.weight(0) + layout.a_log : ctx.weight(0);
const float* dt_bias = packed ? ctx.weight(0) + layout.dt_bias : ctx.weight(1);
```

Keep the output layout `[qkv_normed | z | g | beta | NK | DK | NV | DV]`.

- [ ] **Step 6: Generalize scan, gated norm, and output projection**

For scan, require `ctx.row_beg == 0`, `ctx.row_end > 0`, `DK <= 128`, `NV % NK == 0`, and decoded dimensions equal the input tail in packed mode. Keep the zero local `state[128]` per value-output lane.

For gated norm, derive `NV/DV` from packed params instead of falling back to production constants when `K == 2*N`; choose `ctx.weight(0) + layout.gate_norm` only in packed mode.

For out projection, derive dimensions, validate `ctx.K == dims.nv*dims.dv`, and choose:

```cpp
const auto layout = qwen27b::gdn_e2e::MakeWeightLayout(ctx.N, dims);
const float* w_out = packed ? ctx.weight(0) + layout.out_proj : ctx.weight(0);
```

Use `w_out` inside the existing GEMM and keep `ctx.in(1)` as the residual carrier.

- [ ] **Step 7: Run source tests and all isolated kernels**

Run locally: `PYTHONPATH=python pytest -q python/tests/test_gdn_sop_source.py`

Run on `gpu_node` through one reservation:

```bash
gpu run --gpus 1 --wait 60m --timeout 25m --note "PR87 GDN WorkerOP regressions" -- \
  bash -lc 'cd "$HOME/software/gpu_daemon" && PATH=/usr/local/cuda/bin:$PATH ARCH=sm_89 GPUS=0 ./scripts/kdev.sh rmsnorm gdn_input_proj gdn_conv_silu gdn_scan_prep gdn_scan gdn_gate_norm out_proj_accum'
```

Expected: all seven selected kernels PASS their existing direct-pointer goldens.

- [ ] **Step 8: Commit dual-mode WorkerOPs**

```bash
git add tests/qwen27b_ops/gdn_*.cu python/tests/test_gdn_sop_source.py
git commit -m "feat: support packed GDN prefill weights"
```

### Task 5: Correct the SOP and register reduced-width tiling

**Files:**
- Modify: `tests/qwen27b_sops/gdn_sop.cuh`
- Modify: `tests/qwen27b_sops/gdn_sop.cu`
- Modify: `python/tests/test_gdn_sop_source.py`

- [ ] **Step 1: Add the failing SOP structure test**

```python
def test_gdn_sop_has_two_scratch_slabs_real_dependencies_and_test_fixture():
    src = (ROOT / "tests/qwen27b_sops/gdn_sop.cu").read_text()
    assert "REGISTER_TILE_STRATEGY(qwen27b_gdn_full_row" in src
    assert "REGISTER_TILE_STRATEGY(qwen27b_gdn_sequence_scan" in src
    assert "s.n_pingpong = 2u" in src
    assert "s.weight_src = WeightSource::RoutedExpert" in src
    assert "MakeGdnSop(qwen27b::gdn_e2e::kHidden" in src
    assert "REGISTER_SOP(qwen27b_gdn_e2e" in src
    deps = ["RowStripe", "FullBarrier", "FullBarrier", "FullBarrier",
            "FullBarrier", "RowStripe", "RowStripe"]
    for dep in deps:
        assert dep in src
```

- [ ] **Step 2: Run and observe the one-scratch failure**

Run: `PYTHONPATH=python pytest -q python/tests/test_gdn_sop_source.py::test_gdn_sop_has_two_scratch_slabs_real_dependencies_and_test_fixture`

Expected: FAIL at the first absent strategy or `n_pingpong` assertion.

- [ ] **Step 3: Register the full-row and sequence-scan strategies**

```cpp
__device__ bool FullRowPlan(const tapid::TileStrategyInput& in,
                            tapid::StageTilePlan& out) {
    out = tapid::PlanRect2D(in.rows, in.cols, ROW_DIM_PER_BLOCK, in.cols);
    return out.job_count != 0u;
}

__device__ bool FullRowDecode(const tapid::TileStrategyInput& in,
                              const tapid::StageTilePlan& plan,
                              uint32_t tile, tapid::DecodedTile& out) {
    return tapid::DecodeRect2D(in.rows, in.cols, ROW_DIM_PER_BLOCK, in.cols,
                               plan, tile, &out) &&
           tapid::ResolveRectDependencies(in.previous_plan, in.previous_stage, &out);
}

__device__ bool SequenceScanPlan(const tapid::TileStrategyInput& in,
                                 tapid::StageTilePlan& out) {
    qwen27b::gdn_e2e::Dims d{};
    if (!qwen27b::gdn_e2e::DecodeParams(in.stage->params.gemm.split_k, &d)) return false;
    out = tapid::PlanRect2D(in.rows, in.cols, in.rows, d.dv);
    return out.job_count != 0u;
}
```

The scan decoder uses `DecodeRect2D(in.rows, in.cols, in.rows, d.dv, ...)` followed by `ResolveRectDependencies`. Register IDs 202 and 203 with `REGISTER_TILE_STRATEGY`.

- [ ] **Step 4: Parameterize and register both SOPs**

Create `MakeGdnSop(hidden, dims, packed, node_is_fixture)` and set:

```cpp
s.n_stages = 7u;
s.n_pingpong = 2u;
s.weight_src = WeightSource::RoutedExpert;
```

Compute widths from `dims`, put `EncodeParams(dims, packed)` into every stage’s `params.gemm.split_k`, and use this exact stage contract:

| stage | directive | K | N | produced dependency |
| --- | --- | ---: | ---: | --- |
| RMSNorm | full-row | hidden | hidden | RowStripe |
| InputProj | Standard2D | hidden | qkv+value+2nv+4 | FullBarrier |
| ConvSiLU | Standard2D | projected | projected | FullBarrier |
| ScanPrep | Standard2D | projected | projected | FullBarrier |
| Scan | sequence-scan | projected | 2value | FullBarrier |
| GateNorm | Standard2D | 2value | value | RowStripe |
| OutProjAccum | Standard2D | value | hidden | RowStripe |

Register production `qwen27b::node::LinearMixer` with production dimensions and packed flag false, then register the reduced fixture `qwen27b::gdn_e2e::kNodeKind` with the reduced dimensions and packed flag true.

- [ ] **Step 5: Run source and SDK-boundary gates**

```bash
PYTHONPATH=python pytest -q python/tests/test_gdn_sop_source.py
bash tests/sdk_boundary_lint.sh --extra-dropin-dir tests/qwen27b_sops
```

Expected: all tests PASS and boundary lint prints PASS.

- [ ] **Step 6: Commit corrected SOP definitions**

```bash
git add tests/qwen27b_sops/gdn_sop.cu tests/qwen27b_sops/gdn_sop.cuh \
  python/tests/test_gdn_sop_source.py
git commit -m "feat: register reduced GDN prefill SOP"
```

### Task 6: Make both pipeline binaries contain the bodies and four work slabs

**Files:**
- Modify: `Makefile`
- Modify: `python/tests/test_gdn_sop_source.py`

- [ ] **Step 1: Add a failing Makefile contract test**

```python
def test_sdev_links_workerops_and_gdn_runners_have_four_work_slabs():
    makefile = (ROOT / "Makefile").read_text()
    assert "SETS := coord trace wheel full sopdev pyshim" in makefile
    assert "SETFLAGS_sopdev := -DTAPID_TEST_PIPELINE_TRACE -DTAPID_TEST_WORK_SLABS=4" in makefile
    assert "SETFLAGS_pyshim := -DTAPID_TEST_PIPELINE_TRACE -DTAPID_TEST_WORK_SLABS=4 -Xcompiler -fPIC" in makefile
    link = makefile[makefile.index("# Registered-SOP acceptance runner"):makefile.index("# Python pipeline scaffold")]
    assert "QWEN27B_KERNEL_SRCS" in link
    assert "LINK_SET,sopdev" in link
```

- [ ] **Step 2: Run the test and verify `trace`/missing-body failure**

Run: `PYTHONPATH=python pytest -q python/tests/test_gdn_sop_source.py::test_sdev_links_workerops_and_gdn_runners_have_four_work_slabs`

Expected: FAIL because `sopdev` is absent.

- [ ] **Step 3: Add an ABI-consistent `sopdev` object set**

Make these exact flag changes:

```make
SETS := coord trace wheel full sopdev pyshim
SETFLAGS_sopdev := -DTAPID_TEST_PIPELINE_TRACE -DTAPID_TEST_WORK_SLABS=4
SETFLAGS_pyshim := -DTAPID_TEST_PIPELINE_TRACE -DTAPID_TEST_WORK_SLABS=4 -Xcompiler -fPIC
```

Change only `SOP_GATE_TEST_TARGET` to `LINK_SET,sopdev`, and add `$(QWEN27B_KERNEL_SRCS)` to its source list. Leave ordinary `trace` targets at the default three work slabs.

- [ ] **Step 4: Run Makefile tests and compile-only gates**

Run locally: `PYTHONPATH=python pytest -q python/tests/test_gdn_sop_source.py`

Run on `gpu_node` through a CPU-only SSH command (no reservation needed because no CUDA process launches):

```bash
ssh gpu_node 'cd "$HOME/software/gpu_daemon" && PATH=/usr/local/cuda/bin:$PATH make -j8 sop-gate-test tapid-pyshim ARCH=sm_89'
```

Expected: both targets link with no missing WorkerOP registrations or `d_config` size mismatch.

- [ ] **Step 5: Commit build wiring**

```bash
git add Makefile python/tests/test_gdn_sop_source.py
git commit -m "build: link GDN bodies into pipeline gates"
```

### Task 7: Replace the C++ placeholder with the shared golden case

**Files:**
- Modify: `tests/sop_gate_test.cu`

- [ ] **Step 1: Compile the existing placeholder and capture the stale initializer failure**

Run: `ssh gpu_node 'cd "$HOME/software/gpu_daemon" && PATH=/usr/local/cuda/bin:$PATH make -j8 sop-gate-test ARCH=sm_89'`

Expected before editing the row: compile failure around the obsolete `n_rows_submit` initializer.

- [ ] **Step 2: Add a reusable expert-base lookup and packed-copy helper**

Refactor the pointer lookup currently inside `PokePackedWeights` into:

```cpp
static float* FindResidentExpert(int gpu0, uint32_t expert) {
    if (cudaSetDevice(gpu0) != cudaSuccess) return nullptr;
    DeviceConfig cfg{};
    if (cudaMemcpyFromSymbol(&cfg, d_config, sizeof(cfg)) != cudaSuccess ||
        cfg.local_eml == nullptr) return nullptr;
    ExpertMapLocal eml{};
    if (cudaMemcpy(&eml, cfg.local_eml, sizeof(eml), cudaMemcpyDeviceToHost) != cudaSuccess)
        return nullptr;
    for (int i = 0; i < (int)N_LOCAL_EXPERT_PER_DEVICE; ++i)
        if (eml.ids[i] == expert) return eml.matrices + eml.offsets[i];
    return nullptr;
}
```

Add `LoadGdnGolden()` as a function-local static using `tapid_golden::LoadGoldenCase("golden/tiny/gdn_prefill_e2e.tapidgold")`. `StageGdnWeights` verifies F32, exactly 131072 elements, finds expert 1, and `cudaMemcpy`s the entire `packed_weights` tensor into that expert base.

- [ ] **Step 3: Replace the GDN row with real input/expected callbacks**

```cpp
SopCase{
    "gdn",
    "GDN 7-stage reduced-width prefill against shared PyTorch golden",
    {qwen27b::gdn_e2e::kNodeKind},
    qwen27b::gdn_e2e::kRows, qwen27b::gdn_e2e::kHidden,
    /*expert_hint=*/1u, /*tol=*/3e-4,
    [](int gpu0) { return StageGdnWeights(gpu0, 1u); },
    [](const SopCase&, std::vector<float>& in) {
        const auto& x = LoadGdnGolden().at("x");
        std::copy(x.f32(), x.f32() + x.numel(), in.begin());
    },
    [](const SopCase&, const std::vector<float>&, std::vector<float>& want) {
        const auto& expected = LoadGdnGolden().at("expected");
        std::copy(expected.f32(), expected.f32() + expected.numel(), want.begin());
    },
},
```

Include `models/gdn_prefill_e2e.cuh` and `models/golden_loader.cuh`. The setup remains a `cudaMemcpy` after launch, which the runner explicitly permits.

- [ ] **Step 4: Build and list the C++ case**

Run: `ssh gpu_node 'cd "$HOME/software/gpu_daemon" && PATH=/usr/local/cuda/bin:$PATH make -j8 sop-gate-test ARCH=sm_89 && ./build/sop_gate_test --list'`

Expected: build succeeds and list contains `gdn` with the numerical-oracle blurb.

- [ ] **Step 5: Commit the C++ runner**

```bash
git add tests/sop_gate_test.cu
git commit -m "test: drive GDN SOP from numerical golden"
```

### Task 8: Add the Python runner using the same golden

**Files:**
- Create: `python/tapid/bench/cases/gdn.py`
- Create: `python/tests/test_gdn_bench_case.py`

- [ ] **Step 1: Add a failing discovery test**

```python
from tapid.bench.abi import Abi


def test_gdn_pipeline_case_is_discovered():
    from tapid.bench.runner import discover
    cases = {case.name: case for case in discover(Abi())}
    case = cases["gdn"]
    assert (case.rows, case.cols) == (257, 128)
    assert case.nodes == ["qwen27b_gdn_e2e"]
    assert case.ports_from == "gdn"
```

- [ ] **Step 2: Run and verify missing case**

Run: `PYTHONPATH=python pytest -q python/tests/test_gdn_bench_case.py::test_gdn_pipeline_case_is_discovered`

Expected: FAIL with `KeyError: 'gdn'`.

- [ ] **Step 3: Implement the golden-backed case and compact pre-launch bind**

In `gdn.py`, resolve the repository root from `Path(__file__).resolve().parents[4]`, read `golden/tiny/gdn_prefill_e2e.tapidgold`, and retain the case data in a function-local `lru_cache`.

```python
def _setup(session):
    import torch
    packed = _golden()["packed_weights"].to(
        device=f"cuda:{session.gpu_ids[0]}", dtype=torch.float32
    )
    session.bind_expert_pool(0, packed, [EXPERT], [0], dtype=DTYPE_F32)
    return True


def build(_abi):
    return [Case(
        name="gdn",
        blurb="GDN 7-stage reduced-width prefill against shared PyTorch golden",
        nodes=["qwen27b_gdn_e2e"], rows=257, cols=128,
        expert_hint=EXPERT, tol=3e-4, setup=_setup,
        make_input=lambda _case: _golden()["x"].reshape(-1).tolist(),
        expect=lambda _case, _submitted: _golden()["expected"].reshape(-1).tolist(),
        ports_from="gdn",
    )]
```

Keep the CUDA tensor alive through `Session.bind_expert_pool`’s existing keepalive. Bind before the persistent kernel launch via the case `setup` hook.

- [ ] **Step 4: Run discovery tests and registry listing**

```bash
PYTHONPATH=python pytest -q python/tests/test_gdn_bench_case.py
ssh gpu_node 'cd "$HOME/software/gpu_daemon" && PYTHONPATH=python python3 -m tapid.bench --list | grep gdn'
```

Expected: pytest PASS; listing names `gdn` and ports `sop_gate_test 'gdn'`.

- [ ] **Step 5: Commit Python runner**

```bash
git add python/tapid/bench/cases/gdn.py python/tests/test_gdn_bench_case.py
git commit -m "test: add Python GDN pipeline case"
```

### Task 9: Execute numerical GPU gates and regressions

**Files:**
- Modify only developer/test files already listed if a numerical mismatch exposes an implementation defect.
- Do not modify TAPID core to make a gate pass.

- [ ] **Step 1: Sync the branch to `gpu_node` without pushing the contributor branch**

Use `git diff --name-only pr87-source/gdn-prefill-fixes...HEAD` to enumerate changed files, then copy only those explicit paths with `rsync -aR`; do not use a deletion flag. Verify the node copies have the same generated-golden hash and that `git diff --stat` names only the intended developer/test files before running.

- [ ] **Step 2: Run the one-GPU Python E2E through the scheduler**

```bash
ssh gpu_node 'gpu run --gpus 1 --wait 60m --timeout 20m \
  --note "PR87 GDN prefill pdev E2E" -- bash -lc '\''cd "$HOME/software/gpu_daemon" && \
  PATH=/usr/local/cuda/bin:$PATH ARCH=sm_89 GPUS=0 TIMEOUT=900 ./scripts/pdev.sh --clean gdn'\'''
```

Expected: `[PASS] gdn`, finite max absolute error `<= 3e-4`, `ALL PASS 1 passed`.

- [ ] **Step 3: Run the four-GPU C++ E2E through the scheduler**

```bash
ssh gpu_node 'gpu run --gpus 4 --wait 60m --timeout 20m \
  --note "PR87 GDN prefill sdev E2E" -- bash -lc '\''cd "$HOME/software/gpu_daemon" && \
  PATH=/usr/local/cuda/bin:$PATH ARCH=sm_89 GPUS="0 1 2 3" TIMEOUT=900 ./scripts/sdev.sh gdn'\'''
```

Expected: `[PASS] gdn`, finite max absolute error `<= 3e-4`, `ALL PASS`.

- [ ] **Step 4: Run kernel and scaffold regression controls**

Use two separate reservations because the GPU counts differ:

```bash
ssh gpu_node 'gpu run --gpus 1 --wait 60m --timeout 25m \
  --note "PR87 GDN kernel and pdev regressions" -- bash -lc '\''cd "$HOME/software/gpu_daemon" && \
  PATH=/usr/local/cuda/bin:$PATH ARCH=sm_89 GPUS=0 ./scripts/kdev.sh rmsnorm gdn_input_proj \
  gdn_conv_silu gdn_scan_prep gdn_scan gdn_gate_norm out_proj_accum && \
  GPUS=0 ./scripts/pdev.sh example'\'''

ssh gpu_node 'gpu run --gpus 4 --wait 60m --timeout 20m \
  --note "PR87 GDN sdev example regression" -- bash -lc '\''cd "$HOME/software/gpu_daemon" && \
  PATH=/usr/local/cuda/bin:$PATH ARCH=sm_89 GPUS="0 1 2 3" ./scripts/sdev.sh example'\'''
```

Expected: every selected case PASS.

- [ ] **Step 5: Run CPU/source verification and prove core stayed untouched**

```bash
PYTHONPATH=python pytest -q python/tests/test_gdn_prefill_e2e.py \
  python/tests/test_gdn_sop_source.py python/tests/test_gdn_bench_case.py
bash tests/sdk_boundary_lint.sh --extra-dropin-dir tests/qwen27b_sops
git diff --name-only pr87-source/gdn-prefill-fixes...HEAD | \
  rg '^(src/|include/tapid/)' && exit 1 || true
git status --short
```

Expected: tests and lint PASS; the core-path query prints nothing; status is clean after the final commit.

- [ ] **Step 6: Record the result and commit any final test-only corrections**

If GPU-driven corrections were needed, rerun Steps 2–5 and then:

```bash
git add Makefile include/models/gdn_prefill_e2e.cuh tests/qwen27b_ops \
  tests/qwen27b_sops tests/sop_gate_test.cu python golden/tiny/gdn_prefill_e2e.tapidgold
git commit -m "fix: complete GDN prefill numerical E2E"
```

Do not create an empty commit when no corrections remain.

## Final evidence to report

- The exact `pdev gdn`, `sdev gdn`, seven-WorkerOP `kdev`, `pdev example`, and `sdev example` pass lines with maximum errors.
- The SHA-256 of `golden/tiny/gdn_prefill_e2e.tapidgold`.
- The PR #86 source SHA used for RMSNorm: `f97c180392e29bff20ab97c91d226a1fd4e0b187`.
- `git diff --name-only` evidence that no `src/` or `include/tapid/` file changed.
- A conclusion framed narrowly: whether this reduced numerical GDN path works through existing TAPID core; do not claim decode/state-cache coverage.
