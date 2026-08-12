# GDN Prefill Numerical E2E Design

## Goal

Make PR #87's complete seven-stage Gated DeltaNet prefill SOP execute through the
real TAPID scheduler and compare its final output against an independent PyTorch
reference, using deterministic synthetic weights rather than model weights. Import
the RMSNorm WorkerOP from PR #86. Do not modify TAPID core.

Decode-time recurrent-state persistence and vLLM cache integration are outside this
slice. The test starts from a zero recurrent state and validates one full prefill
sequence.

## Scope boundary

Allowed changes are developer and acceptance surfaces:

- `tests/qwen27b_ops/`
- `tests/qwen27b_sops/`
- a GDN-specific model/test contract under `include/models/`
- `tests/sop_gate_test.cu`
- the Python golden and benchmark cases
- Makefile test-target wiring
- test documentation

The implementation must not modify scheduler, registry, worker, buffer-substrate,
runtime, or public TAPID SDK implementation files under `src/`, `include/tapid/`, or
the other TAPID core headers.

## Slab terminology

TAPID has two physical allocation pools relevant here:

- Terminal slabs carry host-facing inputs and outputs.
- Work slabs are reusable HBM `DataBlock` allocations used by pipelines.

`Scratch` is a temporary role, not a third pool. When the GDN SOP declares
`n_pingpong = 2`, the scheduler leases two work slabs and marks them as scratch for
the SOP lifetime. Intermediate stages alternate between those two work slabs. They
return to the work pool after completion.

The reduced-width GDN acceptance build therefore provides four work slabs. The SOP's
declared block-set demand is source + sink + two scratch roles, which is four under
the current reservation model.

## Reduced-width E2E fixture

“Reduced-width” refers only to tensor dimensions. It does not mean fewer stages or
one SOP per WorkerOP.

The fixture is one seven-stage SOP:

1. RMSNorm
2. fused qkvz + ba input projections
3. causal depthwise convolution + SiLU
4. q/k normalization and g/beta preparation
5. recurrent GDN prefill scan
6. per-head gated RMSNorm
7. output projection + residual

It uses these deterministic dimensions:

| Dimension | Value |
| --- | ---: |
| sequence rows | 257 |
| hidden width | 128 |
| key heads | 2 |
| key head width | 16 |
| value heads | 6 |
| value head width | 16 |
| qkv width | 160 |
| z/value width | 96 |
| ba width | 12 |
| input-projection output plus metadata | 272 |
| scan output plus z | 192 |

The 257 rows deliberately produce three 128-row scheduler groups. Projection and
intermediate widths also produce multiple column groups. This exercises concurrent
tile issue, waiting-list parking, row-stripe promotion, full-barrier promotion, and a
partial final row group.

The recurrent scan is the intentional exception: its tiling strategy covers all 257
rows in a job and partitions only by value head/output region. Splitting the sequence
across independent jobs would reset or race recurrent state and would not represent
GDN prefill semantics.

The production-width SOP remains registered separately. The reduced-width SOP is a
test fixture that names the same WorkerOP IDs and therefore executes the same bodies.

## Dimension and tiling contract

PR #86's RMSNorm body correctly refuses partial-column jobs because RMSNorm needs the
entire row. The GDN developer layer will register a full-row RMSNorm tile strategy and
bind it in both the production and reduced-width SOPs.

The GDN scan will use a second developer-registered strategy with one sequence-wide
row group and one column group per value head/output slice. Other stages continue to
use `Standard2D`.

GDN dimensions are packed into the existing `StageDirective.params.gemm.split_k`
word. A GDN-specific helper header owns the encoding, decoding, validation, and the
bit indicating that the stage reads the packed E2E weight layout. This uses the
already-public body-visible `ctx.params`; it adds no TAPID ABI or core behavior.

The input projection appends `[NK, DK, NV, DV]` metadata to its output. Convolution
preserves it, scan preparation consumes and rewrites it, and the scan consumes it.
This keeps the bodies usable at both reduced and production widths without relying on
hardcoded real-model constants.

The dependency sequence is:

- RMSNorm → input projection: `RowStripe`
- input projection → causal convolution: `FullBarrier`
- convolution → scan preparation: `FullBarrier`
- scan preparation → recurrent scan: `FullBarrier`
- recurrent scan → gated norm: `FullBarrier`
- gated norm → output projection: `RowStripe`

The input-projection barrier is required because a convolution tile reads preceding
sequence rows, including rows owned by an earlier row group.

## Scratch data flow

With two scratch work slabs, the stages alternate as follows:

```text
terminal source
  -> scratch A  RMSNorm
  -> scratch B  input projection
  -> scratch A  convolution
  -> scratch B  scan preparation
  -> scratch A  recurrent scan
  -> scratch B  gated norm
  -> terminal sink  output projection + original-source residual
```

No stage reads and writes the same matrix. The final stage continues to receive the
SOP source as `ctx.in(1)`, exercising the real residual-carrier path.

## Synthetic packed weights

All weighted stages resolve the same expert base in the current public execution
contract. The GDN developer layer therefore defines one compact packed layout:

1. RMSNorm scale
2. qkvz projection matrix
3. ba projection matrix
4. convolution filters
5. `A_log`
6. `dt_bias`
7. gated-norm scale
8. output-projection matrix

Each body uses `ctx.weight(0)` as the pack base when the GDN packed-layout flag is
present and derives its own offset from the decoded dimensions. Isolated `kdev.sh`
cases omit the flag and keep using their directly supplied weight pointers, so their
existing per-WorkerOP goldens remain valid.

The fixture uses deterministic, nonzero, distinct values generated from integer index
formulas. Values are bounded to prevent recurrent-state explosion. The pack is padded
enough that every pointer stamped from the existing WorkerOP descriptors remains
inside the bound CUDA allocation even when a body deliberately ignores the secondary
stamped pointer in packed mode.

## Independent oracle and shared golden

Python generates `golden/tiny/gdn_prefill_e2e.tapidgold` containing:

- the 257×128 input;
- the padded packed weights;
- fixture dimensions and layout metadata;
- the final 257×128 expected output.

The oracle is a separate vectorized PyTorch implementation of the complete prefill
path. It computes RMSNorm, both projections, causal convolution, q/k normalization,
g/beta preparation, the sequential zero-state delta recurrence, gated per-head norm,
and output projection plus residual. It does not call the CUDA WorkerOP bodies or copy
their loop structure.

Both runners consume the same golden:

- `sdev.sh gdn` loads its input, weights, and expected output in the C++ acceptance
  runner, stages the packed weights with `cudaMemcpy`, and runs the reduced-width SOP
  through four real daemons.
- `pdev.sh gdn` loads the same tensors, binds a torch-owned CUDA weight allocation
  before launching the persistent worker, and runs the same reduced-width SOP by
  registry name.

A pass therefore requires both runners to reproduce the same nontrivial expected
tensor within an explicit FP32 tolerance. An all-zero or residual-identity result is
not accepted.

## Test-first verification

The implementation proceeds through observable failing boundaries:

1. Source/CPU tests first require the PR #86 RMSNorm registration, reduced SOP,
   two-scratch declaration, packed layout, correct dependency sequence, and shared
   golden case. They fail on the current PR #87 branch.
2. Existing `kdev.sh` GDN cases and the imported RMSNorm case must stay green, proving
   direct-pointer behavior was preserved.
3. `pdev.sh gdn` must match the shared numerical golden on one GPU.
4. `sdev.sh gdn` must match the same golden on four GPUs.
5. Existing `pdev.sh example` and `sdev.sh example` remain regression controls.

## GPU execution convention

Every GPU command runs through `canhazgpu` rather than a bare process or manual
reservation. Representative commands are:

```bash
gpu run --gpus 1 --wait 60m --timeout 20m \
  --note "PR87 GDN prefill pdev E2E" -- \
  bash -lc 'cd "$HOME/software/gpu_daemon" && PATH=/usr/local/cuda/bin:$PATH \
    ARCH=sm_89 GPUS=0 ./scripts/pdev.sh gdn'

gpu run --gpus 4 --wait 60m --timeout 20m \
  --note "PR87 GDN prefill sdev E2E" -- \
  bash -lc 'cd "$HOME/software/gpu_daemon" && PATH=/usr/local/cuda/bin:$PATH \
    ARCH=sm_89 GPUS="0 1 2 3" ./scripts/sdev.sh gdn'
```

`gpu run` owns allocation, `CUDA_VISIBLE_DEVICES`, timeout enforcement, queueing, task
annotation, and release. No command uses an unreserved physical GPU.

## Completion criteria

The slice is complete when:

- no TAPID core file changed;
- the imported RMSNorm and existing GDN WorkerOP goldens pass;
- the reduced-width SOP executes as one seven-stage multi-tile SOP;
- `pdev.sh gdn` and `sdev.sh gdn` both match the same numerical E2E golden;
- the example control cases still pass;
- the local and GPU-node worktrees contain no uncommitted diagnostic edits or orphaned
  GPU processes/reservations.
