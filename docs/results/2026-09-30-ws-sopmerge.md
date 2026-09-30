# ws-sopmerge — two SOPs (GDN then MLP) vs one merged SOP (GDN+MLP), and FA+MLP

Branch `claude/ws-sopmerge` (from `origin/claude/worker-size`). Session prompt:
`docs/superpowers/prompts/2026-09-30-hplaptop-ws-sopmerge.txt`.

## Summary

- **Status: DONE (S1–S5); S6 (4-GPU gates) NOT run.** The hp-laptop agent stopped on an API budget limit after the
  gpu_node chain `/data/ljy/ws-sopmerge/run_sopmerge.sh` had finished (`run_meta.txt`: all steps rc=0, DONE
  2026-09-30 11:09 UTC, commit `303816a`, GPU 5). The coordinator (Claude, 2026-10-01) wrote S4/S5 and this
  Summary from the raw JSONs; decompositions `s5/decompose-T{1,4}.txt` were produced by the coordinator.
- **Verdict: VERIFIED — merging each layer's mixer SOP and MLP SOP into one SOP makes small batches faster,
  bit-identically; the saving is 57% of the prediction.** Production K=1: T=1 67.23 → 61.24 ms (**−8.9%**,
  −6.0 ms; prediction −10.5 ms, refutation bar −3.2 ms), T=4 86.78 → 80.88 (**−6.8%**), T=16 −3.5%, T=64 −4.1%,
  T=1024 −0.9%; K=4 throughput flat (T=4 +1.0%, 32/64/1024 −0.2…−0.8%). Every output bit-identical; strict G1.0 PASS
  (rel_rms 0.003905662999636448 = expected).
- **Per layer (profile build, T=1):** GDN then MLP = 373.8 (GDN body) + 156.8 (boundary: MLP pickup 58.5 + gap 98.3)
  + 407.6 (MLP body) = 938.2 µs; GDN+MLP merged body = 799.6 µs → **−138.6 µs per layer**; the new intra-SOP
  handoff at the merge point costs +18.2 µs (799.6 − 781.4). FA then MLP = 871.7 µs vs FA+MLP 731.6 µs → −140.1 µs
  (+16.7 µs merge handoff). T=4: −144 µs (GDN) / −143 µs (FA) per layer.
- **Why 57% of the prediction:** the removed boundary is ≈ 157 µs, not 190 µs, the merge handoff is ≈ 17 µs, and
  the 65 remaining boundaries got dearer (merged-SOP pickup 86 → 107 µs, gap 107 → 120 µs: the issuer plans and
  stamps 10 stages instead of 7). Profile accounting: pickup 9.1 → 6.7 ms, boundary gap 13.1 → 7.6 ms, bodies
  48.9 → 50.1 ms, wall 72.1 → 65.5 ms.
- **Mechanism (all default OFF, nothing merged):** `SOP::residual_src_stage[]` (0 = the SOP source as today; r > 0 =
  output of stage r) honoured by `AssignStaticSlabs`' interval colouring, so the MLP's DownAccum residual is the
  retained mixer out_proj output; `TAPID_MAX_STAGES_PER_NODE` override (≥ 10); merged SOPs `qwen27b_gdn_mlp` /
  `qwen27b_fa_mlp` (node kinds 52/56) registered only under the override; `--merged` flag in sb_bench,
  tp_k1_profile and prefill_core_profile. Merged SOPs colour to 4 slabs (the source slot is reused once the
  retained out_proj output is born), so no extra buffer capacity.
- **Branch:** `claude/ws-sopmerge` (measured code `303816a`). **Evidence:** `/data/ljy/ws-sopmerge/` (`s4/` correctness,
  `g10/` strict G1.0, `s5/` A/B JSONs + profiles + decompositions, `run_sopmerge.sh`, `run_meta.txt`).

## S4 — correctness (GPU 5, 2026-09-30 10:44–11:09 UTC, `/data/ljy/ws-sopmerge/s4/`, `g10/`)

- `sb_bench` K=1 T=1/4/16/64/1024 and K=4 T=4/32/64/1024, flag OFF and ON: `all_bit_identical=True`,
  `max_rel_delta=0.0` vs `/data/ljy/sb/base/ref` (`s4/{OFF,ON}.log`).
- `prefill_core_profile.py --expect-rel-rms strict --merged`, 4 tokens × 3 repeats: `correct: true`,
  `rel_rms 0.003905662999636448` = `rel_rms_expected` (`g10/tokens-0004-mode-off-repeat-0*.json`; "mode-off" is the
  profiler mode, the program is the merged one).

## S5 — A/B (same build, flag OFF vs ON, interleaved ×3, fresh process each; `/data/ljy/ws-sopmerge/s5/`)

Median of 3 per-process medians [per process] (`sb_summary.py --ref OFF`):

| arm | K=1 T=1 ms | T=4 | T=16 | T=64 | T=1024 | K=4 T=4 tok/s | T=32 | T=64 | T=1024 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OFF (two SOPs/layer) | 67.23 [66.70/67.23/67.31] | 86.78 | 173.95 | 572.38 | 2925.3 | 87.82 | 149.52 | 139.47 | 415.57 |
| ON (merged) | **61.24** (−8.9%) [61.25/61.04/61.24] | **80.88** (−6.8%) | 167.80 (−3.5%) | 548.77 (−4.1%) | 2900.2 (−0.9%) | 88.67 (+1.0%) | 149.21 (−0.2%) | 138.31 (−0.8%) | 413.86 (−0.4%) |

Profile build (`tp_k1_profile.py --repeats 5`, `tp_k1_decompose.py` → `s5/decompose-T{1,4}.txt`):

| T=1 | wall ms | bodies | pickup | boundary gap | SOP boundaries |
|---|---:|---:|---:|---:|---:|
| OFF | 72.12 | 48.95 | 9.12 | 13.05 | 129 |
| ON | 65.49 | 50.09 | 6.71 | 7.63 | 65 |

| per class, T=1 (µs, mean) | body | pickup | gap |
|---|---:|---:|---:|
| qwen27b_gdn / qwen27b_mlp / qwen27b_fa (OFF) | 373.8 / 407.6 / 307.3 | 86.2 / 58.5 / 74.2 | 107.5 / 98.3 / 101.7 |
| qwen27b_gdn_mlp / qwen27b_fa_mlp (ON) | 799.6 / 731.6 | 107.2 / 94.7 | 120.2 / 116.6 |

T=4 (same files): OFF wall 92.4 ms / 129 boundaries, ON 86.2 ms / 65; gdn 550.6 + mlp 553.8 + boundary 160.0 µs vs
gdn_mlp 1120.1 µs; fa 423.5 + mlp 553.8 + 160.0 vs fa_mlp 994.2 µs.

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
| 2026-10-01 | (coordinator) S4/S5 results + verdict written from `/data/ljy/ws-sopmerge/` after the agent hit its API budget; decompositions run | this commit | `s4/`, `g10/`, `s5/`, `s5/decompose-T{1,4}.txt` |
