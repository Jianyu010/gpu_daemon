# Issue #187: parallel_strategies module + load-time deployment + TP (Qwen3.6-27B)

> Job `mc-tp`, branch `multicard/issue187-tp` (base dev `8eccc54` + spec commit
> `6351dab`). This job owns the shared prerequisites (S1-S3) and track 1 (TP);
> job `mc-ep` owns everything in #188 (ExpertWeightTable, routed carrier, C-EP*,
> TOKEN_COL_CAP, 122B fixture/golden). Do not implement the #188 items.

## Reference

- Design spec: `docs/superpowers/specs/2026-09-24-multicard-tp-ep-design.md` (line
  numbers below cite this file).
- Baseline harness: `scripts/benchmark/prefill_core_profile.py --profile-mode off
  --expect-rel-rms strict` (documented in
  `docs/results/2026-09-23-baseline-d77242d.md`).
- Model: `/data/models/Qwen3.6-27B`, revision `6a9e13bd…` (64 layers, hidden 5120).

## ID allocation (this job)

- `MAX_BLOCK_CLASS` raised 64→128 (identical one-line edit shared with mc-ep).
- BlockClass ids **64-79** and FuncType ids **160-179** belong to mc-tp. Before
  using an id, grep both `(FuncType)N`/`static_cast<FuncType>(N)` and the same
  for BlockClass, plus the registry lists.

## Environment

- hp-laptop (CPU-only): author/commit only. gpu_node (8×L20X, sm_89) builds + runs.
- Sync: `git -C ~/wt/mc-tp push --force ssh://gpu_node/data/ljy/software/gpu_daemon
  HEAD:refs/heads/multicard/issue187-tp`, then on gpu_node
  `git -C /data/ljy/software/gpu_daemon worktree add --detach /data/ljy/worktrees/mc-tp
  multicard/issue187-tp` (first time) / `checkout --detach` (later syncs).
- Build flags: `ARCH=sm_89`, `make -j32`; `export PATH=/usr/local/cuda/bin:$PATH`.
- GPU runs via `gpu run --gpus N --wait 60m --timeout 90m --note "mc-tp: …" -- script.sh`.

## Steps

### S1 — launch-time pools (`work_slabs`, `recv_ring_depth`)

Files: `include/core/shared/config.cuh`, `include/core/shared/device_config.cuh`,
`include/core/host_side/device_agent.cuh`, `src/core/host_side/device_agent.cu`,
`src/core/host_side/host_scheduler.cu` (+cuh), `src/core/device_side/daemon/
scheduler_daemons.cu`, `src/core/device_side/daemon/coordinate_daemons.cu`,
`include/core/shared/pipeline_validate.cuh`, `src/core/host_side/tapid_runtime.cu`,
`src/core/host_side/pyshim.cu`, `python/tapid/bench/abi.py`,
`python/tapid/bench/session.py`.

Plan (same shape as #63 `active_device_count`):
1. config.cuh: add compile-time caps `MAX_WORK_SLABS_CAP = 16`,
   `MAX_RECV_RING_DEPTH_CAP = 8`; derive `MAX_RECV_SLABS = MAX_DEVICES *
   MAX_RECV_RING_DEPTH_CAP`, `MAX_WORK_POOL_TOTAL = MAX_WORK_SLABS_CAP +
   MAX_RECV_SLABS`. `N_WORK_SLABS` / `N_RECV_RING_DEPTH` become the launch
   DEFAULT sources (`TAPID_TEST_*` overrides stay). One-line `MAX_BLOCK_CLASS`
   64→128 (shared with mc-ep).
2. `DeviceConfig` (d_config): add `uint32_t work_slabs; uint32_t recv_ring_depth;`.
3. `DeviceAgent` ctor gains `uint32_t work_slabs, uint32_t recv_ring_depth` (defaults
   `N_WORK_SLABS`/`N_RECV_RING_DEPTH`); store members; replace active-alloc derivation
   (`active_recv_slabs_`, `active_work_pool_total_`), the work-pool carve/ring
   `recv_src_device` marking, the `free_init`, and all `N_WORK_SLABS`/`N_RECV_RING_DEPTH`
   runtime uses with the members (array extents keep the `MAX_*` caps).
4. `HostScheduler::Initialize` gains defaulted `work_slabs`/`recv_ring_depth`; validates
   against caps; threads into each `DeviceAgent` and into the uploaded `cfg`.
5. `pipeline_validate.cuh` + `tapid_runtime.cu`: replace the `N_WORK_SLABS` budget gate
   with the launch `work_slabs` (passed in; host uses scheduler's value).
6. `coordinate_daemons.cu` `ApplySetProgram`: reset `work_pool_free` to `d_config.work_slabs`.
7. `scheduler_daemons.cu`: `recv_src_device`/slot math and masked-fanout ring math use
   `d_config.recv_ring_depth`/`d_config.work_slabs` (spec §3 list: 534-593, 1593, 3711).
8. pyshim: `tapid_open` delegates to `tapid_open_with_pools(gpu_ids, n, synth,
   work_slabs, recv_ring_depth)`; add ABI constants for the caps. Python `Session`
   gains `work_slabs=None, recv_ring_depth=None` (None → today's values from abi).

Evidence / build+test:
- `make -j32 ARCH=sm_89 tapid-pyshim` on gpu_node (BUILD WITHOUT GPU RESERVATION).
- `scripts/run_gates.sh --arch sm_89 --gpus 0 1 2 3` (pipeline/wheel/movement/sop
  exercise the pools). Source contracts (`make test-phase5a-step2-source-contracts`
  etc.) on gpu_node.
- G1.0 regression: `prefill_core_profile.py --profile-mode off --expect-rel-rms strict`
  on 4-token 27B, rel_rms bit-identical to dev (measure dev baseline FIRST).

### S2 — parallel_strategies skeleton + ParallelPlan + Placement + Deployment/load_model

Files: `include/core/shared/parallel_strategies.cuh` (new),
`src/core/shared/parallel_strategies.cu` (new), `include/tapid/layer_shape.cuh`,
`include/tapid/runtime_api.cuh`, `src/core/host_side/tapid_runtime.cu`,
`src/core/host_side/host_scheduler.cu`(+cuh), `src/core/host_side/pyshim.cu`,
`python/tapid/bench/session.py`, `python/tapid/bench/pipeline.py`, `python/tapid/types.py`.

Plan:
1. `parallel_strategies.cuh`: `struct ParallelPlan` (16 B, spec §4.2) + flag
   `PLAN_VERIFY_REPLICAS=0x1`; pure `__host__ __device__` helpers (`GatherLanes`,
   `TerminalAction`, `FanoutMask`, `FeedTargets`, `EntryAdmit`, `ValidatePlan`,
   `LowerProgram` — ValidatePlan/LowerProgram bodies land in S3). Declare
   `ValidatePlan(plan, launch, program, weight_manifest)` with I1-I3 checks (spec §5).
2. `Placement` (layer_shape.cuh) gains a `ParallelPlan plan;` field.
3. Python: `Deployment` dataclass (mirrors ParallelPlan + `expert_placement`),
   `Node.marks`, `Session.load_model(pipeline, loader, deployment=None)`,
   pyshim `tapid_load_program(payload, plan)`; `deployment=None` == today's path.
4. `TapidRuntime::load_model` reads plan from `manifest.placement.plan`; both Python
   and C++ entries converge on one install path in host_scheduler (ValidatePlan →
   install → switch feed policy).

Evidence: build pyshim; `sdk-dropin` + `runtime_api_test` gates; source contracts
(`test-core-model-boundary`, `test-python-unit`); G1.0 unchanged (rel_rms identical).

### S3 — LowerProgram + variant registry + PP lowering

Files: `parallel_strategies.cuh/.cu`, `pipeline_validate.cuh`,
`src/core/shared/registries.cu`, `sop_registry.cuh`, `graph_builder.cuh`,
`graph_orchestration.cuh`, `src/core/device_side/daemon/coordinate_daemons.cu`,
core comm SOPs (`core_tp_bcast`/`core_tp_sum`/`core_pp_route`), model route SOPs.

Plan:
1. `LowerProgram(plan, logical_steps, physical_steps)` — `__host__ __device__` pure,
   bounded loops; inserts `core_tp_bcast`/`core_tp_sum` at `STEP_FLAG_TP_PARTIAL`
   (tp>1), `core_pp_route` at `plan.pp_split`; replaces logical kinds via the
   `(logical kind, tp_degree)` variant table. Step.flags gain
   `STEP_FLAG_TP_PARTIAL=0x08` (EP bits reserved for mc-ep).
2. Variant registry: `REGISTER_SOP_VARIANT(logical_kind, tp_degree, sop)` + device
   upload of the variant table (uploaded like `g_sop_table`).
3. `ValidateAndUnrollProgram` calls LowerProgram; keep old `qwen27b_route_to_dev1`
   working (legacy PP SOP kept until migration).

Evidence: build; `graph-builder-test`/`sop-test`/`runtime-shape-test`; G1.0 unchanged.

### S4 — TP runtime: core_tp_* + N-way gather + admission + terminal + ResultStore

Files: `scheduler_daemons.cu`, `workers.cu`, `graph_orchestration.cuh`,
`graph_builder.cuh`, `buffer_types.cuh` (DataBlock `feed_seq`, ScoreBoard
`gather_in[]`), `io_interface.cu`, `result_store.cuh`, core comm SOP bodies.

Plan (spec §7.2/§7.3 + §5):
1. `core_tp_bcast` (Single,Bulk; dest tp_group incl. self; expected=1) and
   `core_tp_sum` (Gather,SingleSink; expected=tp_degree; **fixed rank order** sum).
2. `Job` keeps only `in[0]`; graph stores static lane set; NodeRuntime/sb stores
   per-batch `gather_in[MAX_DEVICES]`; worker smem cache keyed `(sb, stage)` when
   `n_in>1`; `ClaimGatherInputs` scans only TP lanes; `TileCtx.n_inputs()/input(i)/
   input_src_rank(i)`.
3. Admission: in-flight quota counts only `POOL_TERMINAL` admissions; landed blocks
   re-admit without quota; TP admits only `feed_seq == next_seq` (strict); release at
   terminal publish/drop; `DataBlock.feed_seq` stamped by host.
4. `RouteToAllRanks` (FeedTargets under TP); terminal policy (default only
   `residual_owner` publishes; `PLAN_VERIFY_REPLICAS` → all ranks publish, host
   bitwise-compares N copies); `ResultStore` holds N replicas per request_id.

Evidence: build; movement/wheel gates; new TP unit cases (G1.1 on TP2).

### S5 — 27B sharded loader + TP variants + residual owner

Files: `models/workerop/qwen3_6_27b_dense/*_accum.cu`, `models/sop/qwen3_6_27b_dense/*.cu`,
`models/model_assembly/qwen3_6_27b_dense/*.py` (sharded loader), GDN/FA/MLP tiling.

Plan (spec §7.4):
1. Sharded loader driven by `Deployment`: column-shard (q/k/v/o/gate/up/in_proj_*),
   row-shard (down/out_proj), replicate norms; GDN v-head i ↔ k-head i//3.
2. Register TP variants for {1,2,4,8}; `*_accum` bodies add residual only on
   `residual_owner`; logical pipeline carries `TP_PARTIAL` marks.

Evidence: G1.0 (deployment=None & tp=1 bit-identical), G1.1 TP2 (4/32/64/1024
1% relative rel_rms tolerance + replica bit-identity), G1.2 TP2 Mode-T K=2, G1.3
single→TP2→single one process, G1.4 `run_gates.sh` 4-GPU green, G1.5 TP4 G1.1-G1.2.

### S5b — TP4 gather without growing the Job ABI

The `Job.in` array is deliberately fixed at two pointers and participates in the
queue-slot layout. Keep `MAX_JOB_INPUTS` and `Job` unchanged. Add a separate
`MAX_GATHER_INPUTS = MAX_DEVICES` capacity, expand only the batch-scoped
`ScoreBoard.input_blocks` gather table, and let `BuildTileCtx` resolve TP sum
operands beyond the two legacy Job pointers from that table. General WorkerOP
descriptors remain capped at two inputs. `core_tp_sum` obtains its active arity
from the installed plan and accumulates sources in ascending logical-device
order on every rank.

Tasks:
1. Add host tests for TP4 plan validation, TP4 lowering/variant lookup, gather
   arity four, and rejection above the launched/device capacity.
2. Add the independent gather-input capacity and use it for gather claims,
   release, ScoreBoard storage, `TileCtx` source metadata, and ordered summation;
   retain the `sizeof(Job) <= 128` ABI assertion.
3. Register Qwen3.6 TP4 SOP variants and enable the already parameterized
   per-rank weight sharder for degree four.
4. Extend the real-weight gate to run TP4 golden cases at 4/32/64/1024 tokens
   with replica verification and a quota=2 request pair, using four GPUs.

Verification: `parallel-strategies-test`; `op-body-catalog-test`;
`pytest -q tests/ut/python`; TP4 G1.1/G1.2 on four L20X GPUs; full
`run_gates.sh --arch sm_89 --gpus "0 1 2 3"` after the runtime changes.

## Verification summary (exit conditions)

- G1.0: `deployment=None` + tp=1 with marks → bit-identical to dev (rel_rms).
- G1.1: TP2 4/32/64/1024 rel_rms vs HF golden with a 1% relative rel_rms
  tolerance (NOT strict: partitioned accumulation reorders FP32 sums; worst
  measured delta 0.047%), replicas bit-identical.
- G1.2: TP2 Mode-T K=2, quota=2, `work_slabs>=10`, budget returned, no timeout.
- G1.3: PASS, one process: single → TP2 → single on three L20X GPUs (logical 0 for single; 1/2 for TP2). A two-GPU trial could not reload single-card weights because retired arenas are intentionally retained until teardown; using a spare third device preserves that lifetime policy.
- G1.4: PASS, rebuilt full 4-GPU `run_gates.sh`; all suites passed. Movement reported 25 passed, 0 failed, 1 blocked, which the runner records as PASS.
- G1.5: PASS on four L20X GPUs. TP4 4/32/64/1024-token golden checks passed with replica verification; quota=2 accepted two in-flight requests, both matched the reference, then a third request succeeded after terminal quota return. Relative RMS deltas were within 0.033% of dev baselines.

## 进度记录

| date | step | commit | evidence |
|---|---|---|---|
| 2026-09-24 | S1 | c735f5d, 648f745 | pyshim + gates build clean; source contracts ALL PASS; python 194 passed; gates: pipeline 42/0, sop 43/0, sop_gate 8/0, wheel 23/0, movement 25/0/1blocked; G1.0 4-token prefill rel_rms 0.003905662999636448, relative_delta 0.0 (bit-identical vs dev), correct=true |
| 2026-09-24 | S2 | 9b7671c, 29430e9 | parallel_strategies.cuh/.cu + ParallelPlan(16B) + Placement.plan + Deployment/Node.marks/Session.load_model + host_scheduler set_program(plan)+ValidatePlan; build clean (parallel_strategies.o linked), sdk-boundary/core-model-boundary OK, python 194 passed, runtime_api gate 23/0, G1.0 deployment=None rel_rms 0.003905662999636448 delta 0.0 bit-identical |
| 2026-09-24 | S3 | 1f0d361, 4920335, 5159d74, 3fe63eb | (coordinator takeover; hp-laptop API budget exhausted) LowerProgram rewritten as in-place `__host__ __device__` (fixed WIP: host-only, wrong TP order [bcast,compute,sum] -> [compute,bcast,sum], PP route inserted per step of split layer, lax PP check, plan never reached device -> mailbox/installed globals); core_tp_bcast/core_tp_sum/core_pp_route registered in core with kFanoutMaskFromPlan sentinel; `parallel_strategies_test` 31/0 (GPU-free); full 4-GPU gates: datablock 18/0, workerop 5/0, expert_ffn ok, model_format 4/0, sdk_* all pass, graph_runtime 3/0, group_runtime 3/0, pipeline 42/0, runtime_api 23/0, denseweight 19/0, sop_gate 8/0, wheel 23/0/0, movement 25/0/1blk (pre-existing), step6p5 31/0, coord 16 cases; sop + sop_unsupported 43/0 after H1 stale-literal fix (3fe63eb); G1.0 27B 4-token strict correct=true; PP: 1-card vs plan-lowered PP2 (split layer 2) **bit-identical**, legacy route_to_dev1 also max_abs 0.0 |
| 2026-09-24 | S4 | bea3af3 | DataBlock.feed_seq + host RouteToAllRanks (TP) + strict feed_seq admission + in-flight quota (EntryAdmissible / NoteEntryAdmitted / NoteTerminalReached) + counters reset on install + ResultStore replica policy (N copies, VERIFY bitwise compare, returns owner copy; every rank publishes for now) + TileCtx tp_degree/tp_rank/adds_residual; ParallelPlan POD moved to leaf header `core/shared/parallel_plan.cuh` (include cycle); `parallel_strategies_test` 31/0; pyshim builds; G1.0 (deployment=None, S4+S5a together) rel_rms 0.003905662999636448, identity_ok, delta 0.0. Full gates NOT yet re-run after S4 |
| 2026-09-24 | S5a | 69ed7e3 | fa/gdn out_proj_accum + down_accum add the residual only when `ctx.adds_residual()`; pyshim builds; covered by the S4 G1.0 run (bit-identical). Remaining S5: TP variant SOPs, sharded loader, per-device bind, marks, TP check — see handoff doc |
| 2026-09-25 | S5b / G1.5 | TP4 implementation (this follow-up) | Separate `MAX_GATHER_INPUTS` ScoreBoard table preserves `Job.in[2]` and `sizeof(Job)<=128`; TP4 SOP variants, model sharding and four-GPU golden/quota gate pass. Host strategy test 37/0; op-body catalog 0 failures; Python 215 passed; rebuilt full gate plus final no-build rerun ALL PASS. The first Python-gate run used an older remote `prefill.py`; after syncing all changed files the complete suite passed. |
