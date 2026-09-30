# ws-sopmerge — two SOPs (GDN then MLP) vs one merged SOP (GDN+MLP), and FA+MLP

Branch `claude/ws-sopmerge` (from `origin/claude/worker-size`). Session prompt:
`docs/superpowers/prompts/2026-09-30-hplaptop-ws-sopmerge.txt`.

## Summary

- **Status**: RUNNING (S1–S3 done: mechanism implemented + builds green, colouring verified host-side;
  S4 correctness + S5 A/B/profile running on gpu_node GPU 5).
- **Hypothesis (the owner's question)**: merging each layer's mixer SOP and MLP SOP into a single
  SOP removes 64 of the 129 SOP boundaries. At K=1 T=1 each boundary costs ≈ 190 µs while an
  intra-SOP stage handoff costs ≈ 20–25 µs, so the predicted saving is ≈ 64 × (190 − 25) µs ≈
  10.5 ms per T=1 request (≈ −16% of the ≈ 67 ms production wall), and ≈ the same absolute saving
  at T=4 (≈ −12.5% of ≈ 86 ms). Verdict pending S4/S5 measurement.
- **Implementation (all default OFF)**: `SOP::residual_src_stage[MAX_PIPELINE_STAGES]` (0 = source
  residual, r>0 = output of stage r), honoured only by `AssignStaticSlabs`; `TAPID_MAX_STAGES_PER_NODE`
  override; merged SOPs `qwen27b_gdn_mlp`/`qwen27b_fa_mlp` (kinds 52/56) gated behind the override;
  `--merged` flag in sb_bench/tp_k1_profile/prefill_core_profile. Merged SOPs colour to **4 slabs**
  (M_MAX unchanged) — the source slot dies when the retained mixer out_proj is born and is reused.
- **Verdict**: none yet.
- **Branch / final commit**: `claude/ws-sopmerge` @ `303816a`.
- **Evidence dir**: `/data/ljy/ws-sopmerge/` (run in progress).

## S1 — how a SOP binds operands, how the program is assembled, how weights reach stages

### S1.1 The SOP descriptor and the stage chain

`SOP` (include/core/shared/buffer_types.cuh:305) is a POD: `n_stages`, `n_pingpong`, `n_pinned`,
`fetch`, `fanout`, `weight_src`, `handler`, `out_pc`, `has_combine`, `combine_rule`, and
`stage[MAX_PIPELINE_STAGES]` of `StageDirective`. `StageDirective` (buffer_types.cuh:158) = `func`
(FuncType) + `shape` (StageShape) + `dep` (StageDependency) + `dtype_code` + `KernelParams` (16 B,
union; the final word is `weight_roles` for DenseWeight role packing). `MAX_PIPELINE_STAGES = 16`
(config.cuh:129); the per-node stage cap is separate and SMALLER: `tapid::capacity::kMaxStagesPerNode
= 7` (include/core/shared/capacity.cuh:34), which is what actually sizes the graph-builder storage.

### S1.2 How each stage's in/out/residual buffers are bound — the interval colouring

The authority is **not** `n_pingpong` (it is a "documented redundancy", checked to agree with the
derivation at registries.cu:227) and **not** a runtime ping-pong search. It is a load-time
**interval colouring**:

- `AssignStaticSlabs` (include/core/host_side/graph_builder.cuh:181) builds one
  `LogicalBufferRange` per buffer: `ranges[0]` = the SOP source, `ranges[1+s]` = the output of stage
  `s` (defined at `s`, last consumer `s+1`), `ranges[n_stages]` = the final sink (dedicated), plus
  extra fan-out sinks. `ColorSlabIntervals` (graph_builder.cuh:143) assigns each range the lowest
  colour not conflicting with a live prior range; the count is `n_slabs`.
- The **source residual carrier** (issue #68): `source_last_consumer` = the largest stage index `s>0`
  whose worker op declares `n_inputs > 1` (graph_builder.cuh:200-201). For every such stage the
  residual slot is the SOURCE colour: `res_slot[stage] = slots[0]` (graph_builder.cuh:233-235). So
  today `in(1)` **always** resolves to the SOP source — this is exactly the obstacle the merge hits.
- The colour table is baked into the immutable graph: `res_slot[]` → `ListGroupTemplate.residual_slot`
  (graph_builder.cuh:427-438, graph_orchestration.cuh:219-228), re-read by `ReadNodeSlabSlots`
  (graph_orchestration.cuh:257) into `NodeSlabSlots.res_slot[]`.

Runtime binding (src/core/device_side/daemon/scheduler_daemons.cu), all colour-driven:

- `BuildGraphSlabTable` (scheduler_daemons.cu:1403): pins `source` to `in_slot[0]`, `sink` to
  `out_slot[n_stages-1]`, and fills every other colour from the ReservedSet ledger in order.
  `BindNodeWorkSlabs` (1472) wraps it and labels scratch roles.
- Per-stage operands: `graph_in = graph_slabs[in_slot[stage]]`, `graph_out =
  graph_slabs[out_slot[stage]]` (3214-3218).
- **Residual** `in(1)` (3283-3294): only when `program_path && stage > 0 && j.n_in >= 2`, resolved as
  `graph_slabs[res_slot[stage]]`, falling back to `this_buffer_in->matrix`. `j.n_in` comes from the
  worker descriptor `wdesc->n_inputs` (3275). So the issuer itself has **no** hard-coded "source":
  it trusts `res_slot[stage]`. The only place "residual = source" is fixed is
  `AssignStaticSlabs` (graph_builder.cuh:233-235).

### S1.3 Scratch demand and the block-set caps

- `SopChainScratchSlabs` (include/core/shared/sop_registry.cuh:182) returns the interior-buffer
  bound **descriptor-free**: 0 (1 stage), 1 (2 stages), 2 (3+ stages).
- `SopWorkDemand` (registries.cu:691) = fetch_sources + fanout_sinks + `SopChainScratchSlabs` +
  `n_pinned`. This is the per-node demand the load-time `ValidateAndUnrollProgram`
  (pipeline_validate.cuh:56) suffix-max's into `reserve_peak`, which admission charges
  (`TryReserveWorkBudget`, scheduler_daemons.cu:2504) and `ReserveSetClaim` checks against `M_MAX`
  (scheduler_daemons.cu:1753).
- `M_MAX = 4` (config.cuh:240) is the linear reserved-set cap ("source + sink + scratch + reversal
  spare"); it sizes `ReservedSet.slab[M_MAX]` (buffer_types.cuh:727), `graph_slabs[M_MAX]`
  (scheduler_daemons.cu:2107), and is enforced by the colouring (`n_slabs > M_MAX`, graph_builder.cuh:244)
  and `ReadNodeSlabSlots` (graph_orchestration.cuh:288).
- `n_pinned` must be 0 (reserved for the PINNED held-source lease; validated at registries.cu:215).

For the shipped 7-stage GDN SOP this colours to **source(1) + 2 scratch + sink(1) = 4 slabs**,
exactly `M_MAX`. The merged SOP also colours to 4 (verified in S2): the source slot dies exactly
when the retained mixer out_proj output is born, so it is reused for the MLP half's ping-pong and
no `M_MAX` override is needed.

### S1.4 Program assembly and install

- Node kinds: `qwen27b::node::{LinearMixer=35, FullMixer=36, Mlp=38, FinalNorm=39}`
  (models/model_assembly/qwen3_6_27b_dense/model_spec.cuh:196-207). A `BlockClass` is a "position
  kind" in the flat pc-program, and one SOP is registered per kind (`REGISTER_SOP`, tapid/sop.cuh:41).
- `production_pipeline(abi, include_final_norm=True)` (models/model_assembly/qwen3_6_27b_dense/prefill.py:229)
  builds the 64-layer program: one `Repeat(group, count=15, stride=4, base=0)` where `group` is
  `[gdn, mlp, gdn, mlp, gdn, mlp, fa, mlp]` with `delta` 0..3 (a 3-linear:1-full cadence group), then
  the tail layers 60..63 (mixer + mlp), then `qwen27b_final_norm`. `Pipeline.payload()`
  (python/tapid/bench/pipeline.py:223) folds nodes into `SetProgramPayload` sections
  (`MAX_SECTION_STEPS=8`, config.cuh:236).
- Install: `Session.set_program` → `tapid_set_program` (python/tapid/bench/session.py:322); the host
  fail-fast `ValidateAndUnrollProgram` (host_scheduler.cu:728) and the device `ApplySetProgram`
  (coordinate_daemons.cu:66) run the same `ValidateAndUnrollProgram`, which unrolls REPEAT sections
  into `PipelineProgram.steps[]` + `reserve_peak[]` and builds the immutable `GraphProgram` group
  templates. `sb_bench.py` calls `common.production_pipeline(...)` and `session.set_program(...)`
  (sb_bench.py:165).

### S1.5 How per-layer weights reach the stages

Each GEMM/norm stage packs its DenseWeight **roles** into `StageDirective.params.gemm.split_k` (the
shared final `KernelParams` word; e.g. `s.stage[6].params.gemm.split_k =
PackDenseWeightRoles(role::GdnOut)` in gdn_sop.cu:99). At issue time the issuer iterates the
descriptor's `n_weights`, extracts `DenseWeightStageRoleSlot(sd, wi)`, and calls `ResolveWeight` with
`ref.layer_idx = frontier.step.layer_idx` and `ref.role = role` (scheduler_daemons.cu:3318-3359), so
every stage resolves weights per (layer, role) against the bound `dense_weights` table. Role ids are
the frozen contract in model_spec.cuh:39-57 and mirrored in python
(`qwen27b.py` `QWEN27B_WEIGHT_ROLES`, lines 64-84).

### S1.6 The residual consumers (what the merge must reproduce)

| body (FuncType) | n_inputs | residual use |
|---|---|---|
| `DownAccum` (68, MLP) | 2 | `out = acc + in(1)`; in(1) must be the MIXER out_proj output in a merged SOP |
| `OutProjAccum` (69, GDN) | 2 | `out = acc + in(1)` = SOP source (x) |
| `FaOutProjAccum` (79, FA) | 2 | `out = acc + in(1)` = SOP source (x) |
| `FullAttnPrefill` (71, FA) | 2 | in(1) declared but **unused** (full_attn_prefill.cu:10) |

## S2 — design (measurement-only, default OFF) and prediction

### Mechanism

1. **`kMaxStagesPerNode` override** (`capacity.cuh`): `TAPID_MAX_STAGES_PER_NODE`, default 7; the
   merged build passes `-DTAPID_MAX_STAGES_PER_NODE=10`. All storage sized by it
   (`GroupNodeStorage.groups[]`, `ranges[]/slots[]`, `kDeviceGraphGroupCap`, `kDynamicMaxGroups`)
   grows with it; the shipped default is untouched.

2. **Per-stage residual-source selector** — one new byte-per-stage field on `SOP`
   (`uint8_t residual_src_stage[MAX_PIPELINE_STAGES]`, default 0 = "residual is the SOP source",
   which is byte-for-byte today's behaviour for the existing zero-initialised SOPs). A stage `s`
   with `residual_src_stage[s] = r > 0` takes `in(1)` from the **output of stage `r`** (an interior
   buffer) instead of the source. `AssignStaticSlabs` then:
   - extends `ranges[1+r].last_consumer` to `s` (the stage-output retention rule, replacing the
     "overwritten two stages later" hazard), and
   - sets `res_slot[s] = slots[1+r]` instead of `slots[0]`.
   The issuer and every other runtime path are **unchanged**: they already bind `in(1)` from
   `res_slot[stage]`. Only `AssignStaticSlabs` learns the selector.

3. **Colouring check for the merged GDN+MLP (10 stages)** — VERIFIED with a host-side
   `AssignStaticSlabs` harness (see below): residual consumers are stage 6 (GDN OutProjAccum →
   source) and stage 9 (MLP DownAccum → stage 6 output). The colouring gives **4 slabs**, not 5:
   source {0,6} dies exactly when stage 6 writes the retained mixer output {6,9}, so the freed
   source slot is reused for the MLP half's ping-pong, and the retained mixer output only needs its
   own slot. `res_slot[9] = slot of stage 6's output`, `res_slot[6] = slot 0`. Hence **no
   `M_MAX` override is needed** — the merged SOPs fit the shipped `M_MAX = 4`. FA+MLP is the same
   (source {0,4}, s4 out {4,7}, `res_slot[7] = slot of stage 4`).

4. **Merged SOPs** are new node kinds (`qwen27b_gdn_mlp` = BlockClass 52, `qwen27b_fa_mlp` = 56)
   compiled only when `TAPID_MAX_STAGES_PER_NODE >= 10`; the existing SOPs/kinds/program are
   untouched. `REGISTER_SOP_TILING` is extended to accept 10 stage functions. A python flag
   (`--merged`, threaded into `production_pipeline(..., merged=...)`) selects a merged program
   variant; default is today's program.

### Prediction (stated before coding)

Boundary removal saves `(190 − 25) µs = 165 µs` per merged layer, × 64 layers:

- **T=1**: predicted −10.5 ms on the ≈ 67 ms wall (≈ −16%; ~67 → ~56.5 ms).
- **T=4**: predicted −10.5 ms on the ≈ 86 ms wall (≈ −12%; boundary cost is ~T-independent at these T,
  small-batch doc: "T=4 identical within 3%").
- Refutation rule (from prompt): **REFUTED if measured saving < 30% of prediction**, i.e. T=1 < −3.2 ms.

## 进度记录

| date | step | commit | evidence |
|---|---|---|---|
| 2026-09-30 | S1 documented (operand colouring, residual in(1), program assembly, weight resolution); S2 design + prediction written | `5939037` | this doc |
| 2026-09-30 | S3 implemented: residual_src_stage selector, TAPID_MAX_STAGES_PER_NODE, merged SOPs, --merged flag; merged + default builds green; host-side colouring check n_slabs=4 | `9854394` `bfe41fc` `303816a` | `/data/ljy/worktrees/ws-sopmerge/build-merged/`, `/tmp/slab_check` output (below) |
