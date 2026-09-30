// sop_test.cu — Phase 5a · Step 3 SOP gate (IMPLEMENT_step3 Gates B/C/D).
//
// Gate H (host, no GPU): registry mirror + declared-demand + load-time budget floor —
//   the host-visible Step-3 logic (HostSopFor, SopWorkDemand, reserve_peak from
//   declared block-sets, fat-demand rejection, hook-id selection, descriptor ABI).
// Gate B (device): SopFor availability/unavailable sentinel, SOP contents on-device,
//   hook selection, WorkerDescFor/WorkerBodyFor for the drop-in StageTag op.
// Gate B unit (device, pre-launch): BuildGraphSlabTable / ReleaseScratchToSpare
//   all-or-nothing + rollback over the real pool/ledger (behavioral §6 proof the
//   Gate C value oracle cannot give).
// Gate C (device, real daemons): TestA→TestB(RowStripe)→kind5(FullBarrier)→TestA
//   TERMINAL through SetProgram + SubmitToken/FetchResult. Value oracle
//   out = in + 222 proves per-SOP stage lists + claimed-scratch chaining + BOTH
//   M4 predicate shapes + WaitList/PromotionQueue + Tier-2 body dispatch, end to
//   end; the trace additionally pins pc advance and node_kind/layer_idx caches.
// Gate F (device, real daemons): Step-4 FFN WorkerOP client — kind-6 SOP
//   GateUpSwiGLU→Down with NON-SQUARE per-stage descriptor extents and
//   distinct-constant [Wg|Wu|Wd] regions; closed-form Y oracle falsifies
//   per-stage grids, cross-extent RowStripe promotion, and issuer weight
//   offset stamping.
// Gate D (device, LAST — stops the daemons; ONE error case per process):
//   default        → SOP-absent program refused at load (payload validation),
//                    the previously installed program keeps running
//   --unsupported  → reserved-capability SOP (D_SOP_UNSUPPORTED, never silent)
//   Run both invocations on the node.
//
// The SOPs and test WorkerOPs used here are registered in tests/st/core/sop_test_sops.cu — a
// developer TU restricted to the public tapid/*.cuh SDK surface (Gate A source
// contract enforces that); the builtin MatrixSum WorkerOP that SOP_A names comes
// from models/workerop/common/matrix_sum.cu. This binary must NOT link models/sop/common/builtin_sops.cu.

#include "models/workerop/common/op_ids.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"
#include "sop_test_ids.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "core/shared/config.cuh"
#include "core/shared/buffer_types.cuh"
#include "core/shared/pipeline_validate.cuh"
#include "core/shared/sop_registry.cuh"     // harness-side probes (the developer TU never includes this)
#include "core/shared/parallel_strategies.cuh"  // harness-side: admission bookkeeping (issue #187 F1)
#include "core/device_side/daemon/scheduler_daemons.cuh"  // harness-side: colour-bind unit (Gate B)
#include "core/shared/device_config.cuh"
#include "tapid/pipeline.cuh"
#include "tapid/registry.cuh"
#include "tapid/weights.cuh"
#include "core/host_side/graph_builder.cuh"
#ifdef TAPID_TEST_PIPELINE_TRACE
#include "core/host_side/host_scheduler.cuh"
#endif

static int g_pass = 0, g_fail = 0;
static void report(const char* name, bool ok) {
    printf("  %s %s\n", ok ? "[PASS]" : "[FAIL]", name);
    if (ok) g_pass++; else g_fail++;
}

bool VerifyBuiltinMatrixSumRegistration();

// ---- programs ----

// Gate C: TestA(MatSum,+expert) → TestB(StageTag ×2 RowStripe, +110) →
// FullBarrier kind 5 (StageTag ×2 FullBarrier, +110) → TestA TERMINAL(+expert).
// Exercises BOTH the per-stripe and the whole-stage M4 predicates on the SOP path.
static SetProgramPayload make_program_step3() {
    Step steps[4] = {};
    steps[0].node_kind = sop_test_node::TestA; steps[0].layer_idx = 0; steps[0].next_pc = 1;
    steps[1].node_kind = sop_test_node::TestB; steps[1].layer_idx = 1; steps[1].next_pc = 2;
    steps[2].node_kind = (BlockClass)5;     steps[2].layer_idx = 2; steps[2].next_pc = 3;
    steps[3].node_kind = sop_test_node::TestA;
    steps[3].flags = STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META; steps[3].next_pc = 3;
    tapid::PipelineBuilder bld;
    bld.set_entry_pc(0).add_flat_tail(steps, 4);
    return bld.build();
}

// Gate D --unsupported: entry at an unsupported mixed gather/scatter shape. The
// narrow Step-4.5 BulkByDevice, fixed-count GatherByKeyWindow, and Single+LocalScatter
// hooks are live; GatherByKeyWindow+LocalScatter (mixed) remains a declaration tag.
static SetProgramPayload make_program_reserved_entry() {
    Step steps[2] = {};
    steps[0].node_kind = (BlockClass)4;     steps[0].layer_idx = 0; steps[0].next_pc = 1;
    steps[1].node_kind = sop_test_node::TestA;
    steps[1].flags = STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META; steps[1].next_pc = 1;
    tapid::PipelineBuilder bld;
    bld.set_entry_pc(0).add_flat_tail(steps, 2);
    return bld.build();
}

// Gate D: program whose pc-1 node kind (sop_test_node::Legacy, id 0) has NO SOP in this
// binary (it does not link models/sop/common/builtin_sops.cu) — refused at load (H5, D0).
static SetProgramPayload make_program_sop_absent() {
    Step steps[2] = {};
    steps[0].node_kind = sop_test_node::TestA; steps[0].layer_idx = 0; steps[0].next_pc = 1;
    steps[1].node_kind = sop_test_node::Legacy;
    steps[1].flags = STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META; steps[1].next_pc = 1;
    tapid::PipelineBuilder bld;
    bld.set_entry_pc(0).add_flat_tail(steps, 2);
    return bld.build();
}

// Gate H: entry at the fat-demand kind (declared demand 4 > N_WORK_SLABS=3).
static SetProgramPayload make_program_fat_entry() {
    Step steps[2] = {};
    steps[0].node_kind = (BlockClass)3;     steps[0].layer_idx = 0; steps[0].next_pc = 1;
    steps[1].node_kind = sop_test_node::TestA;
    steps[1].flags = STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META; steps[1].next_pc = 1;
    tapid::PipelineBuilder bld;
    bld.set_entry_pc(0).add_flat_tail(steps, 2);
    return bld.build();
}

// ---- Gate H — host-only ----

static void gate_h() {
    report("H0 builtin MatrixSum descriptor: single linked registration matches fixture",
           VerifyBuiltinMatrixSumRegistration());

    // H1: static-init host mirror — registered kinds visible, absent kinds null.
    report("H1 HostSopFor: TestA/TestB registered, Legacy absent, cap-guarded",
           tapid::HostSopFor((uint16_t)sop_test_node::TestA) != nullptr &&
           tapid::HostSopFor((uint16_t)sop_test_node::TestB) != nullptr &&
           tapid::HostSopFor((uint16_t)sop_test_node::Legacy) == nullptr &&
           tapid::HostSopFor(63u) == nullptr &&
           // Cap guard: the first id past the table. (64 was the cap before
           // MAX_BLOCK_CLASS grew to 128; it now holds core_tp_bcast, #187.)
           tapid::HostSopFor((uint16_t)MAX_BLOCK_CLASS) == nullptr);

    // H2: declared block-set demand + stub fallback.
    report("H2 SopWorkDemand: TestB(2-stage => 1 derived scratch)=3; unregistered fallback=2/1",
           SopWorkDemand(sop_test_node::TestB, 0u) == 3u &&
           SopWorkDemand(sop_test_node::TestA, 0u) == 2u &&
           SopWorkDemand(sop_test_node::Legacy, 0u) == 2u &&
           SopWorkDemand(sop_test_node::Legacy, STEP_FLAG_TERMINAL_META) == 1u);

    // H3: reserve_peak derives from the per-step block-set (suffix-max over the program).
    {
        ProgramUnroll u;
        bool ok = ValidateAndUnrollProgram(make_program_step3(), u) == HostCommandResult::Ok;
        ok = ok && u.n_steps == 4u &&
             u.reserve_peak[0] == 3u && u.reserve_peak[1] == 3u &&
             u.reserve_peak[2] == 3u && u.reserve_peak[3] == 1u;
        report("H3 reserve_peak from per-step SOP block-sets (3,3,3,1)", ok);
    }

    // H4: entry demand above the work-pool floor is rejected AT LOAD.
    {
        ProgramUnroll u;
        report("H4 fat-demand entry (4 > N_WORK_SLABS) rejected at load",
               ValidateAndUnrollProgram(make_program_fat_entry(), u) ==
                   HostCommandResult::InvalidPayload);
    }

    // H5: a node kind with no registered SOP can no longer LOAD. Core keeps no
    // list of always-loadable kinds: the payload validator's vocabulary is the
    // SOP registry itself, so a SOP-absent program is refused right there —
    // before any graph build, quiesce, or device round-trip (Gate D end to end).
    {
        ProgramUnroll u;
        report("H5 SOP-absent program rejected by payload validation (registry = vocabulary)",
               ValidateAndUnrollProgram(make_program_sop_absent(), u) ==
                   HostCommandResult::InvalidPayload);
    }

    // H5b: defense in depth behind H5 — if a SOP-absent step ever reached the
    // graph builder it still fails there with the reason named. Validate the
    // loadable twin (terminal TestA), then swap the terminal step back to the
    // absent kind in the unroll, bypassing the validator.
    {
        ProgramUnroll u;
        tapid::graph::GraphProgramHost g;
        SetProgramPayload twin = make_program_sop_absent();
        twin.sections[0].steps[1].node_kind = sop_test_node::TestA;
        bool ok = ValidateAndUnrollProgram(twin, u) == HostCommandResult::Ok &&
                  u.n_steps == 2u;
        u.staging[1].node_kind = sop_test_node::Legacy;   // no SOP in this binary
        ok = ok && tapid::graph::BuildDynamicGraphProgram(
                       u, (uint32_t)N_ROWS_BUFFER, (uint32_t)TOKEN_COL_CAP, &g,
                       (uint32_t)MAX_DEVICES) ==
                       tapid::graph::GraphBuildStatus::MissingSop;
        report("H5b graph builder still refuses a SOP-absent step (MissingSop)", ok);
    }

    // H6: movement topology and compute tiling are separate axes.
    report("H6 supported topology combinations are independent of tiling",
           SopTopologySupported(FetchRule::Single, FanoutRule::SingleSink) &&
           SopTopologySupported(FetchRule::Single, FanoutRule::BulkByDevice) &&
           SopTopologySupported(FetchRule::GatherByKeyWindow, FanoutRule::SingleSink) &&
           SopTopologySupported(FetchRule::Single, FanoutRule::LocalScatter) &&
           !SopTopologySupported(FetchRule::GatherByKeyWindow,
                                 FanoutRule::LocalScatter));

    // H7: descriptor ABI stays POD / static-table friendly.
    report("H7 SOP/Job ABI static bounds",
           sizeof(SOP) == 12 + sizeof(CombineRule) + MAX_PIPELINE_STAGES +
                              MAX_PIPELINE_STAGES * sizeof(StageDirective) &&
           sizeof(Job) <= 128 && MAX_BLOCK_CLASS == 128);

    // H8: registration-time 5a-envelope validation — each rejection rule, unit-level
    // (the same checks InitRegistries applies to every REGISTER_SOP entry).
    {
        const SOP* base = tapid::HostSopFor((uint16_t)sop_test_node::TestA);
        bool ok = base != nullptr && tapid::ValidateSopEnvelope(*base, "h8-accept", false);

        SOP bad = *base;
        bad.n_stages = 0u;
        ok = ok && !tapid::ValidateSopEnvelope(bad, "h8-zero-stages", false);

        bad = *base;
        bad.n_stages = (uint16_t)MAX_PIPELINE_STAGES + 1u;
        ok = ok && !tapid::ValidateSopEnvelope(bad, "h8-over-stages", false);

        bad = *base;
        bad.handler = JobHandlerMode::HOST;   // D3.7: reserved, 5a runs WORKER only
        ok = ok && !tapid::ValidateSopEnvelope(bad, "h8-host-handler", false);

        bad = *base;
        bad.n_pinned = 1u;                    // PINNED lease substrate landed (2026-07-07): accepted
        ok = ok && tapid::ValidateSopEnvelope(bad, "h8-pinned-accept", false);

        // n_pingpong must AGREE with the chain the colouring will colour --
        // in both directions. Too few:
        bad = *base;
        bad.n_stages = 2u; bad.n_pingpong = 0u;
        ok = ok && !tapid::ValidateSopEnvelope(bad, "h8-scratch-too-few", false);
        // ...and too many, which used to be accepted and simply over-reserve.
        bad = *base;
        bad.n_pingpong = 2u;                      // base is single-stage
        ok = ok && !tapid::ValidateSopEnvelope(bad, "h8-scratch-too-many", false);

        // Ledger cap, tripped by a source SET rather than by a scratch count:
        // demand is derived now, so an oversized block-set has to come from a
        // rule that actually widens it.
        bad = *base;
        bad.fetch = FetchRule::GatherByKeyWindow;
        bad.combine_rule.expected_static = (uint16_t)M_MAX;
        ok = ok && !tapid::ValidateSopEnvelope(bad, "h8-over-mmax", false);

        report("H8 registration envelope: accept + pinned-accept + 6 rejection rules (n_stages/HOST/scratch-both-ways/M_MAX)", ok);
    }

    // H9: a registered WorkerOP that declares weights cannot hide behind
    // WeightSource::None; reject the vocabulary before daemon launch.
    {
        const SOP* base = tapid::HostSopFor((uint16_t)sop_test_node::TestA);
        tapid::KernelDescriptor descs[MAX_WORKER_OP]{};
        uint8_t available[MAX_WORKER_OP]{};
        SOP bad = *base;
        bad.stage[0].func = common_op::Gemm;
        bad.weight_src = WeightSource::None;
        const uint32_t id = (uint32_t)common_op::Gemm;
        descs[id].n_weights = 1u;
        available[id] = 1u;
        report("H9 registration rejects n_weights>0 with WeightSource::None",
               !tapid::ValidateSopWeightContract(
                   bad, descs, available, "h9-none-with-weights", false));
    }

    // H10: DenseWeight roles are explicit per declared tensor. The public
    // packer leaves omitted slots at the invalid 0xff sentinel, so a two-weight
    // WorkerOP cannot silently alias its second tensor to AttnQ.
    {
        const SOP* base = tapid::HostSopFor((uint16_t)sop_test_node::TestA);
        tapid::KernelDescriptor descs[MAX_WORKER_OP]{};
        uint8_t available[MAX_WORKER_OP]{};
        SOP bad = *base;
        bad.stage[0].func = common_op::Gemm;
        bad.weight_src = WeightSource::DenseWeight;
        bad.stage[0].params.weights.weight_roles =
            tapid::PackDenseWeightRoles(qwen27b::role::MlpGate);
        const uint32_t id = (uint32_t)common_op::Gemm;
        descs[id].n_weights = 2u;
        available[id] = 1u;
        report("H10 registration rejects a missing DenseWeight role",
               !tapid::ValidateSopWeightContract(
                   bad, descs, available, "h10-missing-role", false));
    }
}

// ---- Gate B — device registry probe ----

__global__ void SopRegistryProbe(uint32_t* out) {
    out[0] = SopFor(sop_test_node::TestA).available ? 1u : 0u;
    out[1] = SopFor(sop_test_node::TestB).available ? 1u : 0u;
    out[2] = SopFor(sop_test_node::Legacy).available ? 1u : 0u;          // expect 0 (absent ≠ Legacy fallback)
    out[3] = SopFor((BlockClass)63).available ? 1u : 0u;              // expect 0 (in-cap, unregistered)
    const SopLookup b = SopFor(sop_test_node::TestB);
    out[4] = b.available ? (uint32_t)b.sop->n_stages : 0u;            // 2
    out[5] = b.available ? (uint32_t)b.sop->stage[0].dep : 99u;       // RowStripe
    out[6] = b.available ? (uint32_t)b.sop->n_pingpong : 99u;         // 1
    out[7] = SopTilingFor(sop_test_node::TestB).available ? 1u : 0u;
    WorkerDescLookup dl = WorkerDescFor(sop_test_op::StageTag);
    out[8] = (dl.available && dl.desc->n_weights == 0u) ? 1u : 0u;
    out[9] = (WorkerBodyFor(sop_test_op::StageTag) != nullptr) ? 1u : 0u;
    out[10] = SopWorkDemand(sop_test_node::TestB, 0u);                   // 3 (device half)
}

// Gate B unit — the colouring's runtime half (BuildGraphSlabTable +
// MarkGraphScratchRoles) over the REAL pool/ledger structures (d_config-
// configured, daemons NOT yet launched). Proves the §6 all-or-nothing
// discipline behaviorally — the Gate C value oracle alone cannot distinguish a
// correctly bound colour table from the old global ring (a 2-stage chain
// through work_pool[0] computes identical values); this unit can.
__global__ void ScratchClaimUnit(uint32_t* out) {
    ScoreBoard* sb = d_config.sb[0];
    ReservedSet& rs = sb->reserved_set;

    // A 2-stage chain's colouring: slot 0 = source, slot 1 = the interior
    // buffer stage 0 writes and stage 1 reads, slot 2 = the sink.
    GraphNodeSlots slots{};
    slots.valid = true;
    slots.n_slabs = 3u;
    slots.n_stages = 2u;
    slots.n_fanout = 0u;
    for (uint32_t i = 0; i < MAX_PIPELINE_STAGES; i++) {
        slots.in_slot[i] = 0xFFFFu;
        slots.out_slot[i] = 0xFFFFu;
        slots.res_slot[i] = 0xFFFFu;
    }
    slots.in_slot[0] = 0u; slots.out_slot[0] = 1u;
    slots.in_slot[1] = 1u; slots.out_slot[1] = 2u;

    // Build a 3-slab ledger over the work pool: [0]=Source, [1]/[2]=idle Spares.
    for (int i = 0; i < 3; i++) {
        DataBlock* blk = d_config.work_pool[i];
        blk->status.store(B_INUSE, cuda::memory_order_release);
        rs.slab[i] = BlockRef{};
        rs.slab[i].device_id  = d_config.self_device_id;
        rs.slab[i].pool_id    = POOL_WORK;
        rs.slab[i].dblock_id  = (uint32_t)i;
        rs.slab[i].slot_epoch = blk->slot_epoch;
        rs.active[i] = 0u;
    }
    rs.n = 3u;
    rs.role[0] = (uint8_t)ReservedRole::Source; rs.active[0] = 1u;
    rs.role[1] = (uint8_t)ReservedRole::Spare;
    rs.role[2] = (uint8_t)ReservedRole::Spare;

    DataBlock* table[M_MAX] = {};
    DataBlock* src = d_config.work_pool[0];
    DataBlock* sink = d_config.work_pool[2];

    // (1) success: source and sink are pinned to their colours, and the one
    //     interior colour takes the remaining idle Spare — in ledger order, by
    //     construction rather than by search.
    bool ok1 = BuildGraphSlabTable(sb, slots, src, sink, table);
    out[0] = ok1 ? 1u : 0u;
    out[1] = (table[0] == src && table[1] == d_config.work_pool[1] &&
              table[2] == sink) ? 1u : 0u;

    // (2) roles: only the interior colour becomes Scratch — never the source,
    //     never the sink — and ReleaseScratchToSpare returns it at the boundary.
    MarkGraphScratchRoles(sb, slots, table, src, sink);
    out[2] = ((ReservedRole)rs.role[1] == ReservedRole::Scratch && rs.active[1] == 1u &&
              (ReservedRole)rs.role[0] == ReservedRole::Source &&
              (ReservedRole)rs.role[2] == ReservedRole::Spare) ? 1u : 0u;
    ReleaseScratchToSpare(sb);
    out[3] = ((ReservedRole)rs.role[1] == ReservedRole::Spare && rs.active[1] == 0u) ? 1u : 0u;

    // (3) shortfall: the only eligible Spare is taken as the Sink, so the
    //     interior colour cannot be bound. The call must FAIL having bound
    //     nothing — no partial table survives for the caller to run on.
    rs.role[1] = (uint8_t)ReservedRole::Sink; rs.active[1] = 1u;
    for (uint32_t c = 0; c < (uint32_t)M_MAX; c++) table[c] = nullptr;
    bool ok2 = BuildGraphSlabTable(sb, slots, src, sink, table);
    out[4] = ok2 ? 0u : 1u;
    out[5] = (table[1] == nullptr) ? 1u : 0u;

    // Cleanup: leave the pool exactly as daemon launch expects it.
    for (int i = 0; i < 3; i++) {
        rs.slab[i] = BlockRef{};
        rs.role[i] = (uint8_t)ReservedRole::Empty;
        rs.active[i] = 0u;
        d_config.work_pool[i]->status.store(B_CLEANED, cuda::memory_order_release);
    }
    rs.n = 0u;
}

// Gate B unit — PINNED held-source lease over the REAL work pool (d_config-configured,
// daemons NOT yet launched). Proves the 5a substrate pull-forward (2026-07-07): claim →
// hold across firings → release. OpenPinnedSource is idempotent (same pc → reuse, no
// re-claim, no budget re-charge); ClosePinnedSource releases the slabs (B_CLEANED +
// slot_epoch bump) and returns the budget.
__global__ void PinnedLeaseUnit(uint32_t* out) {
    InitPinnedSourcesOnce();
    // Quiesce a few blocks to B_CLEANED so SubstrateClaimPinned has free slabs to claim.
    for (int i = 0; i < 4; i++) {
        d_config.work_pool[i]->status.store(B_CLEANED, cuda::memory_order_release);
    }
    const uint32_t free_before = (d_config.work_pool_free != nullptr)
        ? d_config.work_pool_free->load(cuda::memory_order_acquire) : 0xFFFFFFFFu;

    // (1) Open: claim 2 pinned slabs for pc 42 (the lease). They become B_INUSE + held.
    PinnedSourceSlot* slot = OpenPinnedSource(42u, 2u);
    out[0] = (slot != nullptr) ? 1u : 0u;
    out[1] = (slot != nullptr && slot->n_pinned == 2u) ? 1u : 0u;
    out[2] = (slot != nullptr &&
              slot->slabs[0]->status.load(cuda::memory_order_acquire) == B_INUSE &&
              slot->slabs[1]->status.load(cuda::memory_order_acquire) == B_INUSE) ? 1u : 0u;
    const uint32_t free_after_open = (d_config.work_pool_free != nullptr)
        ? d_config.work_pool_free->load(cuda::memory_order_acquire) : 0xFFFFFFFFu;
    out[3] = (free_before != 0xFFFFFFFFu && free_after_open == free_before - 2u) ? 1u : 0u;
    DataBlock* slab0 = (slot != nullptr) ? slot->slabs[0] : nullptr;
    DataBlock* slab1 = (slot != nullptr) ? slot->slabs[1] : nullptr;

    // (2) Held across firings: a second Open for the same pc returns the SAME slot
    // (idempotent reuse — no re-claim, no budget re-charge). This is the "across firings"
    // gate: the lease survives between the two issue attempts.
    PinnedSourceSlot* slot2 = OpenPinnedSource(42u, 2u);
    out[4] = (slot2 == slot) ? 1u : 0u;
    out[5] = (slot2 != nullptr && slot2->slabs[0] == slab0 && slot2->slabs[1] == slab1) ? 1u : 0u;
    const uint32_t free_after_reuse = (d_config.work_pool_free != nullptr)
        ? d_config.work_pool_free->load(cuda::memory_order_acquire) : 0xFFFFFFFFu;
    out[6] = (free_after_reuse == free_after_open) ? 1u : 0u;

    // (3) Release: ClosePinnedSource frees both slabs (B_CLEANED + slot_epoch bump) and
    // returns the 2 budget units. After close, FindPinnedSource(42) is nullptr.
    ClosePinnedSource(42u);
    out[7] = (FindPinnedSource(42u) == nullptr) ? 1u : 0u;
    out[8] = (slab0 != nullptr && slab1 != nullptr &&
              slab0->status.load(cuda::memory_order_acquire) == B_CLEANED &&
              slab1->status.load(cuda::memory_order_acquire) == B_CLEANED) ? 1u : 0u;
    const uint32_t free_after_close = (d_config.work_pool_free != nullptr)
        ? d_config.work_pool_free->load(cuda::memory_order_acquire) : 0xFFFFFFFFu;
    out[9] = (free_after_close == free_before) ? 1u : 0u;

    // Cleanup: leave the pool as daemon launch expects it.
    for (int i = 0; i < 4; i++) {
        d_config.work_pool[i]->status.store(B_CLEANED, cuda::memory_order_release);
    }
}

// Gate B unit — a failed ENTRY issue attempt must restore the source's pre-issue
// binding, over the REAL pool/ledger (d_config-configured, daemons NOT yet
// launched). BindEntryReservedSet binds the source to the batch ScoreBoard; if a
// later step of the same attempt fails (BindNodeWorkSlabs, fan-out claim, or the
// post-stamp exit with 0 published jobs), ReleaseIssueClaims tears the ledger
// down. A stale `bound_sb` left on the source then routes the retry's
// ClaimPipelineSink to the reset, empty ledger — null sink, IssueFail, retry,
// forever (the 2026-09-15 Qwen prefill livelock). A landed reception slot is
// worse: the stale binding flips its next classification to mid-pipeline.
__global__ void EntryReleaseUnit(uint32_t* out) {
    for (int i = 0; i < 16; i++) out[i] = 0u;
    ScoreBoard* sb = d_config.sb[0];
    const size_t n_work = d_config.work_pool_size;
    out[15] = (sb != nullptr && n_work >= 3u && d_config.term_in_size >= 1u) ? 1u : 0u;
    if (out[15] == 0u) return;
    for (size_t i = 0; i < n_work; i++) {
        d_config.work_pool[i]->status.store(B_CLEANED, cuda::memory_order_release);
    }
    auto* free_ctr = d_config.work_pool_free;
    const uint32_t free_before =
        free_ctr != nullptr ? free_ctr->load(cuda::memory_order_acquire) : 0u;
    const uint32_t peak = 2u;

    PipelineFrontier fr{};
    fr.program_path = true;
    fr.budget_admitted = true;
    fr.reserve_peak = peak;
    fr.step.flags = 0u;   // non-terminal node: the sink comes from the work pool

    // (E) terminal entry source. ClaimPipelineSink → BindEntryReservedSet as the
    // JobIssuer runs them, then the attempt fails and releases.
    {
        DataBlock* src = d_config.term_in[0];
        const BufferStatus src_status0 = src->status.load(cuda::memory_order_acquire);
        src->status.store(B_INUSE, cuda::memory_order_release);   // issuer claimed it
        src->bound_sb = nullptr;
        src->retained_sink = 0u;
        fr.block = src;
        fr.ref = BlockRef{};
        fr.entry_source = true;
        if (free_ctr != nullptr) free_ctr->fetch_sub(peak, cuda::memory_order_acq_rel);

        DataBlock* sink = nullptr;
        const bool got = ClaimPipelineSink(fr, 1u, &sink, true);
        const bool bound = got && BindEntryReservedSet(sb, src, sink, peak);
        out[0] = (bound && src->bound_sb == sb) ? 1u : 0u;   // precondition

        ReleaseIssueClaims(fr, sink, sb);
        out[1] = (src->bound_sb == nullptr) ? 1u : 0u;
        out[2] = (src->status.load(cuda::memory_order_acquire) == B_READY &&
                  sb->reserved_set.n == 0u &&
                  (free_ctr == nullptr ||
                   free_ctr->load(cuda::memory_order_acquire) == free_before)) ? 1u : 0u;

        // Retry: the next attempt re-claims the same source. Its sink must come
        // from the work pool, not from the ledger the failed attempt released.
        src->status.store(B_INUSE, cuda::memory_order_release);
        DataBlock* sink2 = nullptr;
        const bool got2 = ClaimPipelineSink(fr, 1u, &sink2, true);
        out[3] = (got2 && sink2 != nullptr && sink2->pool_id == POOL_WORK) ? 1u : 0u;
        if (sink2 != nullptr) SubstrateReleaseToCleaned(sink2);

        src->bound_sb = nullptr;
        SubstrateTerminalHintStore(src, src_status0);
        src->status.store(src_status0, cuda::memory_order_release);
        ScoreBoardResetter(sb);
    }

    // (R) landed reception slot: an unbound work-pool block from a peer. After
    // the failed attempt it must still classify as an entry (bound_sb == nullptr)
    // and must not be released (slot_epoch unchanged, still B_READY).
    {
        DataBlock* src = d_config.work_pool[n_work - 1u];
        const uint32_t recv0 = src->recv_src_device;
        src->recv_src_device = (d_config.self_device_id + 1u) % (uint32_t)MAX_DEVICES;
        src->status.store(B_INUSE, cuda::memory_order_release);
        src->bound_sb = nullptr;
        src->retained_sink = 0u;
        const uint32_t epoch0 = src->slot_epoch;
        fr.block = src;
        fr.entry_source = true;
        if (free_ctr != nullptr) free_ctr->fetch_sub(peak, cuda::memory_order_acq_rel);

        DataBlock* sink = nullptr;
        const bool got = ClaimPipelineSink(fr, 1u, &sink, true);
        const bool bound = got && sink != src && BindEntryReservedSet(sb, src, sink, peak);
        out[4] = (bound && src->bound_sb == sb) ? 1u : 0u;   // precondition

        ReleaseIssueClaims(fr, sink, sb);
        const bool reclassifies_entry =
            (src->pool_id == POOL_TERMINAL) || (src->bound_sb == nullptr);
        out[5] = reclassifies_entry ? 1u : 0u;
        out[6] = (src->status.load(cuda::memory_order_acquire) == B_READY &&
                  src->slot_epoch == epoch0 &&
                  (free_ctr == nullptr ||
                   free_ctr->load(cuda::memory_order_acquire) == free_before)) ? 1u : 0u;

        src->recv_src_device = recv0;
        SubstrateReleaseToCleaned(src);
        ScoreBoardResetter(sb);
    }

    // (M) guard — mid-pipeline source (issue #44): the bound ledger survives a
    // failed attempt, only this attempt's sink goes back to Spare, and the
    // source KEEPS its binding. The entry fix must not reach this branch.
    {
        DataBlock* src = d_config.work_pool[0];
        src->status.store(B_INUSE, cuda::memory_order_release);
        src->bound_sb = nullptr;
        src->retained_sink = 0u;
        DataBlock* sink = d_config.work_pool[1];
        sink->status.store(B_FILLING, cuda::memory_order_release);
        const bool bound = BindEntryReservedSet(sb, src, sink, peak);
        const uint8_t n0 = sb->reserved_set.n;
        fr.block = src;
        fr.entry_source = false;   // classified on a source that is already bound
        fr.budget_admitted = false;
        out[7] = (bound && src->bound_sb == sb && n0 == 2u) ? 1u : 0u;   // precondition

        ReleaseIssueClaims(fr, sink, sb);
        out[8] = (src->bound_sb == sb && sb->reserved_set.n == n0 &&
                  src->status.load(cuda::memory_order_acquire) == B_READY &&
                  sink->status.load(cuda::memory_order_acquire) == B_INUSE) ? 1u : 0u;

        out[9] = (free_ctr == nullptr ||
                  free_ctr->load(cuda::memory_order_acquire) == free_before) ? 1u : 0u;
        SubstrateReleaseToCleaned(src);
        SubstrateReleaseToCleaned(sink);
        ScoreBoardResetter(sb);   // resets the ledger too
    }

    // Cleanup: leave the pool and budget exactly as daemon launch expects them.
    for (size_t i = 0; i < n_work; i++) {
        d_config.work_pool[i]->bound_sb = nullptr;
        d_config.work_pool[i]->status.store(B_CLEANED, cuda::memory_order_release);
    }
    if (free_ctr != nullptr) free_ctr->store(free_before, cuda::memory_order_release);
}

// Gate B unit — issue #187 F1: a transient post-budget claim failure must not
// leave admission bookkeeping behind. The JobIssuer reserves the budget AND
// calls NoteEntryAdmitted (advancing g_next_feed_seq under TP, bumping
// g_inflight under a quota) before the failure-prone claims (sink, tile plan,
// scoreboard, BindEntryReservedSet, BindNodeWorkSlabs, fan-out). On 53ec813
// ReleaseIssueClaims returned the budget but did not undo that bookkeeping, so
// the retried block was inadmissible forever (TP: feed_seq < g_next_feed_seq)
// and the quota slot leaked. The fix rolls the bookkeeping back exactly.
//
// out[] witnesses (0 = false, 1 = true):
//   0  TP quota: NoteEntryAdmitted bumped g_inflight to 1
//   1  TP quota: NoteEntryAdmitted advanced g_next_feed_seq to 1
//   2  precondition: BindEntryReservedSet bound the source before the failure
//   3  F1: g_inflight back to 0 after ReleaseIssueClaims
//   4  F1: g_next_feed_seq back to 0 after ReleaseIssueClaims
//   5  retry admissible (EntryAdmissible true: feed_seq==next_seq, inflight<quota)
//   6  budget returned to the free counter
//   7  quota-only: g_inflight back to 0 after ReleaseIssueClaims

// Device-safe default plan (MakeDefaultPlan is __host__ constexpr, so it cannot
// run inside a kernel; NormalizePlan is __host__ __device__ and below yields the
// same single-card plan).
__device__ tapid::ps::ParallelPlan DefaultPlanDev()
{
    return tapid::ps::NormalizePlan(tapid::ps::ParallelPlan{});
}

__global__ void AdmissionRollbackUnit(uint32_t* out)
{
    for (int i = 0; i < 16; i++) out[i] = 0u;
    ScoreBoard* sb = d_config.sb[0];
    DataBlock* src = d_config.term_in[0];
    auto* free_ctr = d_config.work_pool_free;
    const size_t n_work = d_config.work_pool_size;
    out[15] = (sb != nullptr && src != nullptr && free_ctr != nullptr &&
               n_work >= 3u && d_config.term_in_size >= 1u) ? 1u : 0u;
    if (out[15] == 0u) return;
    const BufferStatus src_status0 = src->status.load(cuda::memory_order_acquire);
    for (size_t i = 0; i < n_work; i++) {
        d_config.work_pool[i]->bound_sb = nullptr;
        d_config.work_pool[i]->status.store(B_CLEANED, cuda::memory_order_release);
    }
    const uint32_t free_before = free_ctr->load(cuda::memory_order_acquire);

    // ---- Case 1: TP plan with an in-flight quota — both counter rails. ----
    {
        tapid::ps::ParallelPlan tp = DefaultPlanDev();
        tp.tp_degree = 2u;
        tp.tp_group = 0x3u;
        tp.residual_owner = 0u;
        tp.inflight_quota = 1u;
        tapid::ps::g_plan_installed = tp;
        tapid::ps::ResetEntryAdmission();   // g_inflight=0, g_next_feed_seq=0

        src->feed_seq = 0u;
        src->status.store(B_INUSE, cuda::memory_order_release);
        src->bound_sb = nullptr;
        src->retained_sink = 0u;

        PipelineFrontier fr{};
        fr.program_path = true;
        fr.entry_source = true;
        fr.budget_admitted = true;
        fr.reserve_peak = 2u;
        fr.block = src;
        fr.ref = BlockRef{};
        fr.step.flags = 0u;   // non-terminal: the sink comes from the work pool

        if (free_ctr != nullptr) free_ctr->fetch_sub(2u, cuda::memory_order_acq_rel);
        tapid::ps::NoteEntryAdmitted(src);
        out[0] = (tapid::ps::g_inflight.load(cuda::memory_order_acquire) == 1u) ? 1u : 0u;
        out[1] = (*reinterpret_cast<volatile uint64_t*>(&tapid::ps::g_next_feed_seq) == 1u)
                     ? 1u : 0u;

        DataBlock* sink = nullptr;
        const bool got = ClaimPipelineSink(fr, 1u, &sink, true);
        const bool bound = got && BindEntryReservedSet(sb, src, sink, 2u);
        out[2] = (bound && src->bound_sb == sb) ? 1u : 0u;

        ReleaseIssueClaims(fr, sink, sb);
        out[3] = (tapid::ps::g_inflight.load(cuda::memory_order_acquire) == 0u) ? 1u : 0u;
        out[4] = (*reinterpret_cast<volatile uint64_t*>(&tapid::ps::g_next_feed_seq) == 0u)
                     ? 1u : 0u;

        // The retry must be admissible again: feed_seq == next_seq and a free slot.
        src->status.store(B_INUSE, cuda::memory_order_release);
        out[5] = tapid::ps::EntryAdmissible(src) ? 1u : 0u;
        out[6] = (free_ctr == nullptr ||
                  free_ctr->load(cuda::memory_order_acquire) == free_before) ? 1u : 0u;

        src->bound_sb = nullptr;
        SubstrateTerminalHintStore(src, src_status0);
        src->status.store(src_status0, cuda::memory_order_release);
        ScoreBoardResetter(sb);
        tapid::ps::ResetEntryAdmission();
    }

    // ---- Case 2: quota-only plan (no TP) — the in-flight slot leak alone. ----
    {
        tapid::ps::ParallelPlan q = DefaultPlanDev();
        q.inflight_quota = 2u;
        tapid::ps::g_plan_installed = q;
        tapid::ps::ResetEntryAdmission();

        src->feed_seq = 0u;
        src->status.store(B_INUSE, cuda::memory_order_release);
        src->bound_sb = nullptr;
        src->retained_sink = 0u;

        PipelineFrontier fr{};
        fr.program_path = true;
        fr.entry_source = true;
        fr.budget_admitted = true;
        fr.reserve_peak = 2u;
        fr.block = src;
        fr.ref = BlockRef{};
        fr.step.flags = 0u;

        if (free_ctr != nullptr) free_ctr->fetch_sub(2u, cuda::memory_order_acq_rel);
        tapid::ps::NoteEntryAdmitted(src);   // g_inflight -> 1

        DataBlock* sink = nullptr;
        const bool got = ClaimPipelineSink(fr, 1u, &sink, true);
        if (got) BindEntryReservedSet(sb, src, sink, 2u);
        ReleaseIssueClaims(fr, sink, sb);

        out[7] = (tapid::ps::g_inflight.load(cuda::memory_order_acquire) == 0u) ? 1u : 0u;

        src->bound_sb = nullptr;
        SubstrateTerminalHintStore(src, src_status0);
        src->status.store(src_status0, cuda::memory_order_release);
        ScoreBoardResetter(sb);
    }

    // Cleanup: restore the launch-time plan and counters, quiesce the pool.
    tapid::ps::g_plan_installed = DefaultPlanDev();
    tapid::ps::ResetEntryAdmission();
    for (size_t i = 0; i < n_work; i++) {
        d_config.work_pool[i]->bound_sb = nullptr;
        d_config.work_pool[i]->status.store(B_CLEANED, cuda::memory_order_release);
    }
    if (free_ctr != nullptr) free_ctr->store(free_before, cuda::memory_order_release);
}

static void gate_b_entry_release_unit(int gpu0) {
    cudaSetDevice(gpu0);
    uint32_t* d_out = nullptr;
    uint32_t h_out[16] = {};
    cudaMalloc(&d_out, sizeof(h_out));
    cudaMemset(d_out, 0xEE, sizeof(h_out));
    EntryReleaseUnit<<<1, 1>>>(d_out);
    cudaError_t e = cudaDeviceSynchronize();
    cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost);
    cudaFree(d_out);

    if (e != cudaSuccess || h_out[15] != 1u) {
        report("B11 entry release unit: pool/scoreboard preconditions", false);
        return;
    }
    report("B11 entry release: terminal source bound by BindEntryReservedSet, "
           "failed attempt clears bound_sb",
           h_out[0] == 1u && h_out[1] == 1u && h_out[2] == 1u);
    report("B12 entry retry: next ClaimPipelineSink gets a work-pool sink "
           "(no stale-ledger IssueFail livelock)",
           h_out[3] == 1u);
    report("B13 landed reception slot: failed entry attempt leaves it unbound, "
           "B_READY, unreleased",
           h_out[4] == 1u && h_out[5] == 1u && h_out[6] == 1u);
    report("B14 mid-pipeline guard (#44): failed attempt keeps source binding + ledger",
           h_out[7] == 1u && h_out[8] == 1u && h_out[9] == 1u);
}

static void gate_b_admission_rollback_unit(int gpu0) {
    cudaSetDevice(gpu0);
    uint32_t* d_out = nullptr;
    uint32_t h_out[16] = {};
    cudaMalloc(&d_out, sizeof(h_out));
    cudaMemset(d_out, 0xEE, sizeof(h_out));
    AdmissionRollbackUnit<<<1, 1>>>(d_out);
    cudaError_t e = cudaDeviceSynchronize();
    cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost);
    cudaFree(d_out);

    if (e != cudaSuccess || h_out[15] != 1u) {
        report("B15 admission rollback unit: pool/scoreboard preconditions", false);
        return;
    }
    report("B15 admission (TP quota): NoteEntryAdmitted bumped g_inflight and advanced seq",
           h_out[0] == 1u && h_out[1] == 1u);
    report("B16 admission rollback: failed attempt returns g_inflight (TP) and "
           "re-admits the retry",
           h_out[2] == 1u && h_out[3] == 1u && h_out[4] == 1u && h_out[5] == 1u &&
               h_out[6] == 1u);
    report("B17 admission rollback: quota-only failed attempt returns g_inflight",
           h_out[7] == 1u);
}

// Gate B unit — issue #187 F4: reception-ring credit must follow SLOT availability.
// A masked fan-out claims one ring slot per destination; the receiver releases the
// slot when the consuming stage completes. Under TP with several requests in flight
// those completions are out of order: a TP-sum partial stays in its slot until the
// partner rank's partial lands. On 3460d3c a claim could only use slot
// (claimed % depth), so one parked partial blocked every later send from that
// sender even with depth-1 free slots. That is the TP2 K=8 deadlock
// (`no ring credit dst=0 claimed=149 slot_released=8 want=9` with 13 of 16 slots
// free, and the parked slot's partner already landed).
//
// Runs on the self ring (mask = self), with the daemons not yet launched.
// out[] witnesses (0 = false, 1 = true):
//   0  fill: depth claims succeed on distinct slots, sender epoch == slot epoch
//   1  full ring: the next claim fails (capacity is still enforced)
//   2  F4: first slot held, every other slot released -> a claim succeeds
//   3  F4: that claim avoided the held slot
//   4  F4: its sender epoch equals the chosen slot's epoch (resolve guard holds)
//   5  after the held slot releases, the next claim succeeds with a matching epoch
//   15 preconditions
__global__ void RingCreditUnit(uint32_t* out)
{
    for (int i = 0; i < 16; i++) out[i] = 0u;
    const uint32_t self = d_config.self_device_id;
    const uint32_t depth = d_config.recv_ring_depth;
    const uint32_t base = self * depth;
    auto* released = d_config.peer_recv_released[self];
    DataBlock* source = d_config.work_pool_size > 0u ? d_config.work_pool[0] : nullptr;
    out[15] = (released != nullptr && source != nullptr && depth >= 2u &&
               depth <= (uint32_t)MAX_RECV_RING_DEPTH_CAP &&
               self < d_config.active_device_count &&
               d_config.peer_recv_block[self][base] != nullptr &&
               d_config.peer_recv_block[self][base + depth - 1u] != nullptr) ? 1u : 0u;
    if (out[15] == 0u) return;

    const uint32_t mask = 1u << self;
    DataBlock* outputs[MAX_DEVICES];
    BlockRef refs[MAX_DEVICES];
    // Receiver-side release of one ring slot, as RecvReleaseSlab does it.
    auto release_slot = [&](uint32_t slot) {
        DataBlock* blk = d_config.peer_recv_block[self][base + slot];
        blk->count.store(0u, cuda::memory_order_release);
        SubstrateReleaseToCleaned(blk);   // bumps the slot epoch
        released[base + slot].fetch_add(1u, cuda::memory_order_release);
    };
    auto claim = [&](uint32_t* slot_out, bool* epoch_ok) {
        const bool ok = ClaimMaskedFanoutOutputs(nullptr, source, nullptr, 0u, mask,
                                                 outputs, refs);
        if (!ok || outputs[self] == nullptr) return false;
        *slot_out = refs[self].dblock_id - (uint32_t)d_config.work_slabs - base;
        *epoch_ok = (refs[self].slot_epoch == outputs[self]->slot_epoch);
        return *slot_out < depth;
    };

    // (1) Fill the ring in claim order.
    uint32_t held[MAX_RECV_RING_DEPTH_CAP];
    uint32_t n_held = 0u;
    bool fill_ok = true;
    for (uint32_t k = 0; k < depth && fill_ok; k++) {
        uint32_t slot = 0u;
        bool epoch_ok = false;
        fill_ok = claim(&slot, &epoch_ok) && epoch_ok;
        for (uint32_t j = 0; j < n_held && fill_ok; j++) fill_ok = (held[j] != slot);
        if (fill_ok) held[n_held++] = slot;
    }
    out[0] = (fill_ok && n_held == depth) ? 1u : 0u;

    // (2) Every slot is held: no credit.
    {
        uint32_t slot = 0u;
        bool epoch_ok = false;
        out[1] = claim(&slot, &epoch_ok) ? 0u : 1u;
    }

    // (3) Out-of-order completion: release every slot except the first one claimed.
    for (uint32_t j = 1; j < n_held; j++) release_slot(held[j]);

    // (4) A slot is free, so the claim must succeed, and not on the parked slot.
    uint32_t slot4 = 0u;
    bool epoch4 = false;
    const bool got4 = (n_held == depth) && claim(&slot4, &epoch4);
    out[2] = got4 ? 1u : 0u;
    out[3] = (got4 && slot4 != held[0]) ? 1u : 0u;
    out[4] = (got4 && epoch4) ? 1u : 0u;

    // (5) The parked slot completes; claims keep succeeding with matching epochs.
    uint32_t slot5 = 0u;
    bool epoch5 = false;
    bool got5 = false;
    if (n_held == depth) {
        release_slot(held[0]);
        got5 = claim(&slot5, &epoch5);
    }
    out[5] = (got5 && epoch5) ? 1u : 0u;

    // Cleanup: release what (4)/(5) claimed so every slot's claims equal its
    // releases, leaving the rings balanced for the daemon launch.
    if (got4) release_slot(slot4);
    if (got5) release_slot(slot5);
    if (n_held != depth) {
        for (uint32_t j = 0; j < n_held; j++) release_slot(held[j]);
    }
}

static void gate_b_ring_credit_unit(int gpu0) {
    cudaSetDevice(gpu0);
    uint32_t* d_out = nullptr;
    uint32_t h_out[16] = {};
    cudaMalloc(&d_out, sizeof(h_out));
    cudaMemset(d_out, 0xEE, sizeof(h_out));
    RingCreditUnit<<<1, 1>>>(d_out);
    cudaError_t e = cudaDeviceSynchronize();
    cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost);
    cudaFree(d_out);

    if (e != cudaSuccess || h_out[15] != 1u) {
        report("B18 ring credit unit: self reception-ring preconditions", false);
        return;
    }
    report("B18 ring credit: fill claims distinct slots with matching epochs; "
           "a full ring refuses the next claim",
           h_out[0] == 1u && h_out[1] == 1u);
    report("B19 ring credit (F4): one parked slot does not block a claim while "
           "other slots are free",
           h_out[2] == 1u && h_out[3] == 1u && h_out[4] == 1u);
    report("B20 ring credit (F4): claims continue with matching epochs after the "
           "parked slot releases",
           h_out[5] == 1u);
}

// Gate B unit — terminal publish race (the 2026-09-15 first-request hang).
// MoveIn publishes a term_in slot mirror-first: the HBM mirror reads B_READY
// before the host-mapped authoritative word does. A JobIssuer poll that lands
// in that window sees the mirror, fails the authoritative claim, and must still
// claim the slot once the authoritative publish becomes visible. Thread 0 runs
// the Mode-T poll; thread 1 publishes 20 ms later and, if the poll has not
// returned 500 ms after that, raises the stop word so the unit cannot wedge.
__global__ void PublishRaceUnit(
    uint32_t* out, cuda::atomic<uint32_t, cuda::thread_scope_device>* returned_p,
    DataBlock** result_p) {
    constexpr uint64_t kMs = 1000000ull;
    auto& returned = *returned_p;

    if (threadIdx.x == 0u) {
        for (int i = 0; i < 8; i++) out[i] = 0u;
        out[7] = (d_config.term_in_size >= 1u && d_config.term_in_hint != nullptr &&
                  d_config.stop_word != nullptr) ? 1u : 0u;
        if (out[7] == 0u) {
            returned.store(1u, cuda::memory_order_release);
            return;
        }
        for (size_t i = 0; i < d_config.term_in_size; i++) {
            DataBlock* blk = d_config.term_in[i];
            SubstrateTerminalHintStore(blk, B_CLEANED);
            blk->status.store(B_CLEANED, cuda::memory_order_release);
        }
        DataBlock* slot = d_config.term_in[0];
        slot->pc = 0u;
        slot->bound_sb = nullptr;
        slot->retained_sink = 0u;
        // The MoveIn window: mirror published, authoritative not yet.
        slot->status.store(B_FILLING, cuda::memory_order_release);
        SubstrateTerminalHintStore(slot, B_READY);
        __threadfence_system();

        *result_p = FetchHighestPcReady(d_config.term_in, d_config.term_in_size,
                                        d_config.work_pool, d_config.work_pool_size);
        returned.store(1u, cuda::memory_order_release);
        return;
    }
    if (threadIdx.x != 1u) return;

    __nanosleep(20ull * kMs);
    if (returned.load(cuda::memory_order_acquire) != 0u) {
        out[6] = 1u;   // the poll returned before the publish: not the race
    }
    DataBlock* slot = d_config.term_in[0];
    slot->status.store(B_READY, cuda::memory_order_release);
    __threadfence_system();

    bool timed_out = true;
    for (uint32_t waited = 0u; waited < 500u; waited++) {
        if (returned.load(cuda::memory_order_acquire) != 0u) {
            timed_out = false;
            break;
        }
        __nanosleep(kMs);
    }
    if (timed_out) {
        d_config.stop_word->store(1u, cuda::memory_order_release);
        while (returned.load(cuda::memory_order_acquire) == 0u) __nanosleep(kMs);
        d_config.stop_word->store(0u, cuda::memory_order_release);
    }
    const DataBlock* result = *result_p;   // ordered: read after `returned` was acquired
    out[0] = (result == slot) ? 1u : 0u;
    out[1] = (result == slot &&
              slot->status.load(cuda::memory_order_acquire) == B_INUSE) ? 1u : 0u;
    out[2] = timed_out ? 0u : 1u;

    // Leave term_in exactly as launch expects it.
    SubstrateTerminalHintStore(slot, B_CLEANED);
    slot->status.store(B_CLEANED, cuda::memory_order_release);
    slot->pc = INVALID_PC;
}

static void gate_b_publish_race_unit(int gpu0) {
    cudaSetDevice(gpu0);
    uint32_t* d_out = nullptr;
    uint32_t h_out[8] = {};
    cudaMalloc(&d_out, sizeof(h_out));
    cudaMemset(d_out, 0, sizeof(h_out));
    cuda::atomic<uint32_t, cuda::thread_scope_device>* d_returned = nullptr;
    cudaMalloc(&d_returned, sizeof(*d_returned));
    cudaMemset(d_returned, 0, sizeof(*d_returned));
    DataBlock** d_result = nullptr;
    cudaMalloc(&d_result, sizeof(DataBlock*));
    cudaMemset(d_result, 0, sizeof(DataBlock*));
    PublishRaceUnit<<<1, 2>>>(d_out, d_returned, d_result);
    cudaError_t e = cudaDeviceSynchronize();
    cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost);
    cudaFree(d_result);
    cudaFree(d_returned);
    cudaFree(d_out);

    if (e != cudaSuccess || h_out[7] != 1u || h_out[6] != 0u) {
        report("B15 publish race unit: mirror/stop-word preconditions", false);
        return;
    }
    report("B15 mirror-first publish race: a failed claim on a mirror-ahead slot is "
           "retried and the slot claimed once authoritative lands (no issuer wedge)",
           h_out[0] == 1u && h_out[1] == 1u && h_out[2] == 1u);
}

static void gate_b_pinned_unit(int gpu0) {
    cudaSetDevice(gpu0);
    uint32_t* d_out = nullptr;
    uint32_t h_out[10] = {};
    cudaMalloc(&d_out, sizeof(h_out));
    cudaMemset(d_out, 0xEE, sizeof(h_out));
    PinnedLeaseUnit<<<1, 1>>>(d_out);
    cudaError_t e = cudaDeviceSynchronize();
    cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost);
    cudaFree(d_out);

    report("B8 pinned open: 2 slabs claimed B_INUSE, budget charged 2",
           e == cudaSuccess && h_out[0] == 1u && h_out[1] == 1u && h_out[2] == 1u && h_out[3] == 1u);
    report("B9 pinned reuse: 2nd Open(same pc) returns same slot + same slabs, no re-charge",
           h_out[4] == 1u && h_out[5] == 1u && h_out[6] == 1u);
    report("B10 pinned release: Close → slabs B_CLEANED, budget returned, slot freed",
           h_out[7] == 1u && h_out[8] == 1u && h_out[9] == 1u);
}

static void gate_b_scratch_unit(int gpu0) {
    cudaSetDevice(gpu0);
    uint32_t* d_out = nullptr;
    uint32_t h_out[6] = {};
    cudaMalloc(&d_out, sizeof(h_out));
    cudaMemset(d_out, 0xEE, sizeof(h_out));
    ScratchClaimUnit<<<1, 1>>>(d_out);
    cudaError_t e = cudaDeviceSynchronize();
    cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost);
    cudaFree(d_out);

    report("B5 colour bind: source/sink pinned, interior takes the idle Spare (ledger order)",
           e == cudaSuccess && h_out[0] == 1u && h_out[1] == 1u);
    report("B6 colour roles: only the interior becomes Scratch, and is released at the boundary",
           h_out[2] == 1u && h_out[3] == 1u);
    report("B7 colour shortfall: all-or-nothing fail, nothing bound (no partial table)",
           h_out[4] == 1u && h_out[5] == 1u);
}

static void gate_b_probe(int gpu0) {
    cudaSetDevice(gpu0);
    uint32_t* d_out = nullptr;
    uint32_t h_out[11] = {};
    cudaMalloc(&d_out, sizeof(h_out));
    cudaMemset(d_out, 0xEE, sizeof(h_out));
    SopRegistryProbe<<<1, 1>>>(d_out);
    cudaError_t e = cudaDeviceSynchronize();
    cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost);
    cudaFree(d_out);

    report("B1 device SopFor: TestA/TestB available; Legacy + unregistered → unavailable sentinel",
           e == cudaSuccess && h_out[0] == 1u && h_out[1] == 1u && h_out[2] == 0u && h_out[3] == 0u);
    report("B2 device SOP contents: TestB n_stages=2, stage0 dep=RowStripe, n_pingpong=1",
           h_out[4] == 2u && h_out[5] == (uint32_t)StageDependency::RowStripe && h_out[6] == 1u);
    report("B3 device SOP tiling + worker tables: TestB available; StageTag desc(nw=0) + Tier-2 body",
           h_out[7] == 1u && h_out[8] == 1u && h_out[9] == 1u);
    report("B4 device SopWorkDemand(TestB)=3 (matches host mirror)", h_out[10] == 3u);
}

// ---- Gates C/D — real daemons ----
#ifdef TAPID_TEST_PIPELINE_TRACE

static constexpr uint32_t kExpertHint  = 1u;    // expert 1 → matrix value 1.0f
static const size_t       kNElems      = N_TOKEN_BUFFER * EXPERT_DIM_0;

static bool run_batch(HostScheduler& s, uint64_t req_id, float expected,
                      std::chrono::milliseconds timeout = std::chrono::milliseconds(120000)) {
    std::vector<float> in(kNElems, TEST_INPUT_VALUE);
    s.SubmitToken(req_id, in.data(), in.size(), (uint32_t)N_TOKEN_BUFFER,
                  (uint32_t)EXPERT_DIM_0, kExpertHint);
    TensorResult out = s.FetchResult(req_id, timeout);
    if (out.size() != kNElems) {
        printf("    (batch %llx: no result / timeout, size=%zu)\n",
               (unsigned long long)req_id, out.size());
        return false;
    }
    for (size_t i = 0; i < out.size(); i++) {
        if (std::fabs(out[i] - expected) >= FLOAT_CMP_EPSILON) {
            printf("    (batch %llx: out[%zu]=%f expected %f)\n",
                   (unsigned long long)req_id, i, out[i], expected);
            return false;
        }
    }
    return true;
}

static uint32_t read_active_trace(HostScheduler& s, std::vector<IssueTraceRecord>& out) {
    out.assign(N_TRACE, IssueTraceRecord{});
    for (int d = 0; d < (int)MAX_DEVICES; d++) {
        uint32_t n = s.ReadAgentTrace(d, out.data(), N_TRACE);
        if (n > 0) { out.resize(n); return n; }
    }
    out.clear();
    return 0;
}

static void gate_c(HostScheduler& scheduler) {
    HostCommandResult r = scheduler.set_program(make_program_step3(),
                                                std::chrono::milliseconds(10000));
    report("C0 install TestA→TestB→FullBarrier→TERMINAL (device-side demand validation passes)",
           r == HostCommandResult::Ok);
    if (r != HostCommandResult::Ok) return;

    for (int d = 0; d < (int)MAX_DEVICES; d++) scheduler.ResetAgentTrace(d);

    // Value oracle: +1 (TestA MatSum expert) +110 (TestB, RowStripe edge) +110
    // (kind 5, FullBarrier edge) +1 (terminal TestA) = in + 222. The old Step-2
    // stub wheel would produce in + 4 — a wrong program path fails loudly,
    // proving SopFor drives the stage lists AND both M4 predicate shapes clear.
    report("C1 vertical slice: out == in + 222 (RowStripe + FullBarrier SOPs)",
           run_batch(scheduler, 0xC100u, TEST_INPUT_VALUE + 222.0f));

    std::vector<IssueTraceRecord> tr;
    read_active_trace(scheduler, tr);
    std::vector<IssueTraceRecord> issues;
    for (const auto& rec : tr) if (rec.event == TraceEvent::Issue) issues.push_back(rec);
    bool adv_ok = issues.size() == 4;
    for (size_t i = 0; adv_ok && i < 4; i++) {
        adv_ok = issues[i].pc == (uint32_t)i &&
                 issues[i].pc_out == (uint32_t)(i < 3 ? i + 1 : 3);
    }
    report("C2 issue trace: pc 0→1→2→3, TERMINAL not re-queued", adv_ok);

    // Inherited Step-2 Gate-B debt: the node_kind/layer_idx caches are now
    // load-bearing (they key SopFor) — assert them explicitly so a cache bug
    // localizes instead of surfacing as a wrong-value mystery.
    static const uint16_t exp_kind[4]  = {1u /*TestA*/, 2u /*TestB*/, 5u /*FullBar*/, 1u /*TestA*/};
    static const uint16_t exp_layer[4] = {0u, 1u, 2u, 0u};
    bool cache_ok = issues.size() == 4;
    for (size_t i = 0; cache_ok && i < 4; i++) {
        cache_ok = issues[i].node_kind == exp_kind[i] && issues[i].layer_idx == exp_layer[i];
    }
    report("C2b issue trace carries node_kind/layer_idx (cache-corruption localizer)", cache_ok);

    std::vector<IssueTraceRecord> admits;
    for (const auto& rec : tr) if (rec.event == TraceEvent::BudgetAdmit) admits.push_back(rec);
    report("C3 entry admit charges the DECLARED suffix-max (reserve_peak=3)",
           admits.size() == 1 && admits[0].reserve_peak == 3u);

    // Budget quiesce: every slab back, no scratch leak (Scratch→Spare→released).
    bool budget_ok = false;
    for (int i = 0; i < 500 && !budget_ok; i++) {
        budget_ok = scheduler.ReadAgentWorkPoolFree(0) == (uint32_t)N_WORK_SLABS;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    report("C4 budget restored to N_WORK_SLABS after batch (no scratch leak)", budget_ok);
}

// ---- Gate F — Step-4 daemon-level FFN WorkerOP client ----
//
// The one runtime path where per-stage descriptor extents actually DIFFER
// (stage 0: 130x140 → 2x2 tiles; stage 1: 130x80 → 2x1 tiles). Equal-extent
// SOPs (Gate C) cannot falsify the per-stage grid plumbing, the RowStripe
// promotion across differing col counts, or JobIssuer's Wg/Wu/Wd offset
// stamping — this gate can: the expert's weight regions are overwritten with
// three DISTINCT constants, so a swapped/misoffset weight pointer, a wrong
// stride, or a premature stage-1 promotion (reads zeroed scratch) each produce
// a wrong Y and fail the closed-form oracle.

static constexpr uint32_t kFfnM      = 130u;
static constexpr uint32_t kFfnDModel = 80u;
static constexpr uint32_t kFfnDFfn   = 140u;
static constexpr uint32_t kFfnExpert = 2u;   // home device 0; matrix constant 2.0 elsewhere
static constexpr float    kFfnWg     = 0.5f;
static constexpr float    kFfnWu     = -0.25f;
static constexpr float    kFfnWd     = 0.125f;

// Per-device __constant__ defined in src/core/host_side/device_agent.cu; populated during
// HostScheduler::Initialize. Read back host-side to locate the expert map.
extern __constant__ DeviceConfig d_config;

static SetProgramPayload make_program_ffn() {
    Step steps[1] = {};
    steps[0].node_kind = (BlockClass)6;
    steps[0].layer_idx = 0;
    steps[0].flags = STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META;
    steps[0].next_pc = 0;
    tapid::PipelineBuilder bld;
    bld.set_entry_pc(0).add_flat_tail(steps, 1);
    return bld.build();
}

static SetProgramPayload make_program_gate_expand() {
    Step steps[1] = {};
    steps[0].node_kind = (BlockClass)8;
    steps[0].layer_idx = 0;
    steps[0].flags = STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META;
    steps[0].next_pc = 0;
    tapid::PipelineBuilder bld;
    bld.set_entry_pc(0).add_flat_tail(steps, 1);
    return bld.build();
}

static float ffn_row_x(uint32_t m) { return 0.002f * (float)(1u + (m % 5u)); }

static bool poke_ffn_weights(int gpu0)
{
    if (cudaSetDevice(gpu0) != cudaSuccess) return false;
    DeviceConfig h_cfg{};
    if (cudaMemcpyFromSymbol(&h_cfg, d_config, sizeof(DeviceConfig)) != cudaSuccess ||
        h_cfg.local_eml == nullptr) {
        return false;
    }
    ExpertMapLocal h_eml{};
    if (cudaMemcpy(&h_eml, h_cfg.local_eml, sizeof(ExpertMapLocal),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        return false;
    }
    float* w = nullptr;
    for (int i = 0; i < (int)N_LOCAL_EXPERT_PER_DEVICE; i++) {
        if (h_eml.ids[i] == kFfnExpert) { w = h_eml.matrices + h_eml.offsets[i]; break; }
    }
    if (w == nullptr) return false;

    // Packed [Wg | Wu | Wd] at the JobIssuer stride convention (inner_K * cols;
    // 80*140 == 140*80 for both stages).
    const size_t stride = (size_t)kFfnDModel * kFfnDFfn;
    const float vals[3] = {kFfnWg, kFfnWu, kFfnWd};
    std::vector<float> region(stride);
    for (int wi = 0; wi < 3; wi++) {
        std::fill(region.begin(), region.end(), vals[wi]);
        if (cudaMemcpy(w + (size_t)wi * stride, region.data(), stride * sizeof(float),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
    }
    return true;
}

static void gate_f(HostScheduler& scheduler, int gpu0)
{
    report("F0 stamp expert-2 [Wg|Wu|Wd] distinct-constant regions (offset falsifier)",
           poke_ffn_weights(gpu0));

    HostCommandResult r = scheduler.set_program(make_program_ffn(),
                                                std::chrono::milliseconds(10000));
    report("F1 install FFN(kind 6) non-square 2-stage TERMINAL program", r == HostCommandResult::Ok);
    if (r != HostCommandResult::Ok) return;

    const size_t ffn_input_elems = (size_t)kFfnM * kFfnDModel;
    std::vector<float> in(ffn_input_elems, 0.0f);
    for (uint32_t m = 0; m < kFfnM; m++) {
        for (uint32_t k = 0; k < kFfnDModel; k++) {
            in[(size_t)m * kFfnDModel + k] = ffn_row_x(m);
        }
    }
    scheduler.SubmitToken(0xF100u, in.data(), in.size(),
                          kFfnM, kFfnDModel,
                          kFfnExpert);
    TensorResult out = scheduler.FetchResult(0xF100u, std::chrono::milliseconds(120000));

    bool ok = out.ok && out.rows == kFfnM && out.cols == kFfnDModel &&
              out.size() == ffn_input_elems;
    if (!ok) printf("    (ffn batch: no result / timeout, size=%zu)\n", out.size());
    double max_err = 0.0;
    for (uint32_t m = 0; ok && m < kFfnM; m++) {
        const double x = (double)ffn_row_x(m);
        const double g = (double)kFfnDModel * x * (double)kFfnWg;
        const double u = (double)kFfnDModel * x * (double)kFfnWu;
        const double h = (g / (1.0 + std::exp(-g))) * u;   // SiLU(g) * u
        const double y = (double)kFfnDFfn * (double)kFfnWd * h;
        for (uint32_t n = 0; n < kFfnDModel; n++) {
            const double err = std::fabs((double)out[(size_t)m * kFfnDModel + n] - y);
            if (err > max_err) max_err = err;
            if (err >= 1e-4) {
                printf("    (ffn Y[%u][%u]=%f expected %f)\n",
                       m, n, out[(size_t)m * kFfnDModel + n], y);
                ok = false;
                break;
            }
        }
    }
    if (ok) printf("    ffn oracle max|err| = %.3e\n", max_err);
    report("F2 FFN oracle: per-stage extents + cross-extent RowStripe + Wg/Wu/Wd stamping", ok);

    r = scheduler.set_program(make_program_gate_expand(),
                              std::chrono::milliseconds(10000));
    report("F3 install one-stage 80->140 program (Uniform stage shape)",
           r == HostCommandResult::Ok);
    if (r != HostCommandResult::Ok) return;
    scheduler.SubmitToken(0xF101u, in.data(), in.size(),
                          kFfnM, kFfnDModel, kFfnExpert);
    TensorResult expanded = scheduler.FetchResult(
        0xF101u, std::chrono::milliseconds(120000));
    bool expanded_ok = expanded.ok && expanded.rows == kFfnM &&
                       expanded.cols == kFfnDFfn &&
                       expanded.size() == (size_t)kFfnM * kFfnDFfn;
    double expanded_max_err = 0.0;
    for (uint32_t m = 0; expanded_ok && m < kFfnM; m++) {
        const double x = (double)ffn_row_x(m);
        const double g = (double)kFfnDModel * x * (double)kFfnWg;
        const double u = (double)kFfnDModel * x * (double)kFfnWu;
        const double h = (g / (1.0 + std::exp(-g))) * u;
        for (uint32_t n = 0; n < kFfnDFfn; n++) {
            const double err = std::fabs(
                (double)expanded[(size_t)m * kFfnDFfn + n] - h);
            expanded_max_err = std::max(expanded_max_err, err);
            if (err >= 1e-4) {
                expanded_ok = false;
                break;
            }
        }
    }
    if (expanded_ok) {
        printf("    width-expand oracle max|err| = %.3e\n", expanded_max_err);
    }
    report("F4 JobIssuer tiles the expanded stage and stamps 130x140 output",
           expanded_ok);
}

// ---- Gate R — issue #68 residual carrier ----
//
// A transformer layer is a fork-join: h = x + Mixer(RMSNorm(x)). The SOP source
// x is held B_INUSE for the SOP's whole duration, but before #68 no pointer to
// it reached a stage>0 body — ctx.in(1) was nullptr there. Gate R installs a
// 2-stage SOP (kind 7) whose stage-1 body declares n_inputs=2 and computes
// out = f(scratch) + source. Oracle: stage 0 StageTag adds 10 into scratch,
// stage 1 adds the source back → out = 2*in + 10. Pre-#68 the body reads a
// null ctx.in(1) and no correct result can land.

static SetProgramPayload make_program_residual() {
    Step steps[1] = {};
    steps[0].node_kind = (BlockClass)7;
    steps[0].layer_idx = 0;
    steps[0].flags = STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META;
    steps[0].next_pc = 0;
    tapid::PipelineBuilder bld;
    bld.set_entry_pc(0).add_flat_tail(steps, 1);
    return bld.build();
}

static void gate_r(HostScheduler& scheduler) {
    HostCommandResult r = scheduler.set_program(make_program_residual(),
                                                std::chrono::milliseconds(10000));
    report("R0 install Residual(kind 7) 2-stage TERMINAL program", r == HostCommandResult::Ok);
    if (r != HostCommandResult::Ok) return;

    // out = (in + 10) + in — the stage-1 body reads the SOP source via ctx.in(1).
    report("R1 residual carrier: out == 2*in + 10 (stage-1 body reads source via ctx.in(1))",
           run_batch(scheduler, 0xE100u, 2.0f * TEST_INPUT_VALUE + 10.0f));
}

// Gate D — the two ways a program can be unrunnable, and the two DIFFERENT
// layers that must refuse it. Selected by invocation because the second one
// stops the daemons (Termination sets the stop flag), and that is one error
// case per PROCESS:
//   default        → D1: node_kind with NO registered SOP. Refused AT LOAD by
//                        the payload validator (the SOP registry is the whole
//                        vocabulary; the graph builder would refuse it too —
//                        H5b). set_program rejects before any quiesce; the
//                        installed program is untouched.
//   --unsupported  → D2: registered SOP declaring a still-reserved capability
//                        (LocalScatter). It TEMPLATES fine — capability is not a
//                        topology question — so it loads, and the refusal is the
//                        runtime's: explicit D_SOP_UNSUPPORTED, never silent
//                        success (D3.4).
// Run BOTH on the node:  ./build/sop_test 0 1 2  &&  ./build/sop_test 0 1 2 --unsupported
static void gate_d(HostScheduler& scheduler, bool unsupported_mode) {
    if (!unsupported_mode) {
        HostCommandResult r = scheduler.set_program(
            make_program_sop_absent(), std::chrono::milliseconds(10000));
        report("D0 SOP-absent program is REJECTED at load (unregistered node kind)",
               r == HostCommandResult::InvalidPayload);
        // The rejection is free: it happens before the quiesce, so the program
        // Gate R installed is still the live one and still runs. This is the
        // half a rejection can get wrong — refusing the new program but
        // damaging the old one.
        report("D1 rejected install leaves the previous program running",
               run_batch(scheduler, 0xD100u, 2.0f * TEST_INPUT_VALUE + 10.0f));
        return;
    }

    HostCommandResult r = scheduler.set_program(
        make_program_reserved_entry(), std::chrono::milliseconds(10000));
    report("D0 reserved-capability program loads (it templates; runtime refuses)",
           r == HostCommandResult::Ok);
    if (r != HostCommandResult::Ok) return;

    std::vector<float> in(kNElems, TEST_INPUT_VALUE);
    scheduler.SubmitToken(0xD100u, in.data(), in.size(),
                          (uint32_t)N_TOKEN_BUFFER, (uint32_t)EXPERT_DIM_0,
                          kExpertHint);
    TensorResult out = scheduler.FetchResult(0xD100u, std::chrono::milliseconds(30000));
    // No sink published, no legacy fallback, no silent success ⇒ no result ever
    // lands. Expect the daemon's explicit error line in stdout above.
    report("D2 reserved-capability SOP: explicit D_SOP_UNSUPPORTED refusal, no result",
           out.empty());
}
#endif  // TAPID_TEST_PIPELINE_TRACE

int main(int argc, char** argv) {
    printf("=== Phase 5a Step 3 — SOP gate ===\n");
    printf("-- Gate H (host, no GPU) --\n");
    gate_h();

    printf("-- Gates B/C/D (device) --\n");
    int ndev = 0;
    cudaError_t e = cudaGetDeviceCount(&ndev);
    if (e != cudaSuccess || ndev < (int)MAX_DEVICES) {
        printf("  [SKIP] Gates B/C/D require %d CUDA devices (found %d) — run on L20X-4.\n",
               (int)MAX_DEVICES, ndev);
    } else {
#ifdef TAPID_TEST_PIPELINE_TRACE
        bool unsupported_mode = false;
        int gpu_ids[MAX_DEVICES];
        int gi = 0;
        for (int a = 1; a < argc; a++) {
            if (std::strcmp(argv[a], "--unsupported") == 0) { unsupported_mode = true; continue; }
            if (gi < (int)MAX_DEVICES) gpu_ids[gi++] = std::atoi(argv[a]);
        }
        // Fill unspecified slots with device ids NOT already chosen. `gpu_ids[gi] = gi` looks
        // equivalent and is, only while the caller passes 0..n-1: `1 2 3` yielded {1,2,3,3}, and
        // a device cannot peer with itself, so cudaDeviceCanAccessPeer(3,3) returned 0 and the
        // P2P probe blocked every case behind it while printing perfectly healthy pairs first.
        for (int next = 0; gi < (int)MAX_DEVICES && next < 4096; next++) {
            bool used = false;
            for (int k = 0; k < gi; k++) used = used || (gpu_ids[k] == next);
            if (!used) gpu_ids[gi++] = next;
        }
        HostScheduler scheduler;
        if (!scheduler.Initialize(gpu_ids, (uint32_t)MAX_DEVICES, /*synthetic_experts=*/true)) {
            report("B0 HostScheduler::Initialize (+ InitRegistries per device)", false);
        } else {
            report("B0 HostScheduler::Initialize (+ InitRegistries per device)", true);
            gate_b_probe(gpu_ids[0]);
            gate_b_scratch_unit(gpu_ids[0]);   // before LaunchAll: pool/ledger quiescent
            gate_b_pinned_unit(gpu_ids[0]);    // before LaunchAll: pool/pinned-registry quiescent
            gate_b_entry_release_unit(gpu_ids[0]);   // before LaunchAll: pool/ledger quiescent
            gate_b_admission_rollback_unit(gpu_ids[0]);  // before LaunchAll: plan/counters quiescent
            gate_b_ring_credit_unit(gpu_ids[0]);     // before LaunchAll: reception rings quiescent
            gate_b_publish_race_unit(gpu_ids[0]);    // before LaunchAll: term_in quiescent
            scheduler.LaunchAll();
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            gate_c(scheduler);
            gate_f(scheduler, gpu_ids[0]);         // Step-4 FFN client (differing extents)
            gate_r(scheduler);                     // issue #68 residual carrier (ctx.in(1))
            gate_d(scheduler, unsupported_mode);   // stops the daemons — keep last
            scheduler.Shutdown();
        }
#else
        printf("  [SKIP] built without TAPID_TEST_PIPELINE_TRACE — use `make sop-test`.\n");
#endif
    }

    printf("=== sop gate: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
