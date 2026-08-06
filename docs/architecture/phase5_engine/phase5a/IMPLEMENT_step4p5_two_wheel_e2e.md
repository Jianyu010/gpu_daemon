# Phase 5a · Step 4.5 — Two-Wheel E2E Harness implementation notes

**Design:** [DESIGN_step4p5_two_wheel_e2e.md](DESIGN_step4p5_two_wheel_e2e.md).
**Progress:** [PROGRESS_step4p5_two_wheel_e2e.md](PROGRESS_step4p5_two_wheel_e2e.md).

**Status (2026-07-05): Tiers 1+2+3(phase a) implemented and GPU-stable (movement gate 25/0/1,
10/10 on L20X-4).** The movement substrate is real: reception rings with per-slot credit
(#31/#45), `emit_row` WriteRemote inline P2P (#30 inline arm), land≠run receiver admission,
current boundary lineage trace ABI (#32 narrowed), Mode-P detector (#35), cross-device Mode-L traveling-label gate
(#36), TokenId travel+readback (#29/#38), and row-granular ReadyEmitSelector (#34).
Remaining: dynamic zero-row destinations (#46 / M3 dynamic counts) and the staged-DMA transport arm
of #30. Core bugs #44/#45 and the #34 retained-window budget overcharge were found by the
T3 schedule and fixed.

## Architectural Correspondence

- The harness dogfoods the full authoring chain: `REGISTER_WORKER_OP` bodies + `REGISTER_SOP`
  descriptors + `PipelineBuilder` programs, all through public `tapid/*.cuh` — zero hardcoded dims,
  zero scheduler-header includes in developer TUs.
- The movement slice implements the frozen contracts (Step-2 boundary budget, BulkByDevice
  reservation, Step-4 emit ABI) against trivial payload ops; it is 5b's entry gate, not 5b itself.
- Three pull-forwards (DESIGN §1): Mode-P detector, cross-device Mode-L traveling label
  (`TokenId.seq_id` + remote-terminal signal), ReadyEmitSelector row-granular re-gather readiness.
- The sequence-identity oracle (per-row-unique payload + TokenId sidecar) becomes the standard
  terminal-boundary check reused by 5b; `ExpectClose(tol)` is the 5b precision-comparison hook.
- Straight-pipeline correctness must use non-commutative exact transforms (`StageAffineTag`) rather
  than identity-only payloads, so wrong `pc`, stage order, skip, or duplicate execution is visible.
- Multi-pipeline in this step means Step-2's bound-scoreboard concurrency under one active
  `PipelineProgram`; alternate program shapes are installed only across quiesced subtests.

## SDK Audit (current checkout)

Step 4.5 must dogfood what exists and name the missing hooks honestly.

| Surface | Current symbol | Step 4.5 use | Required delta |
|---|---|---|---|
| WorkerOP SDK | `include/tapid/worker_op.cuh`: `TileCtx`, `KernelDescriptor`, `REGISTER_WORKER_OP` | `StageAffineTag`, `SlowIdentity`, `RouteByRule`/`RouteByMask`, `RegroupLocal`, `DeviceTag`, `SumCombineBySeq`, `AccumulateByRoute`/`EmitCohort` bodies | `emit_row` materializes WriteLocal AND WriteRemote inline-P2P rows (+ContribCount stamp); staged-DMA arm rides #30 |
| SOP SDK | `include/tapid/sop.cuh`: `REGISTER_SOP` with `SOP` POD from `buffer_types.cuh` | all test node kinds registered from `tests/wheel_e2e_sops.cu` | Add stable test `BlockClass` ids or local cast constants guarded by source contracts |
| Pipeline helper | `include/tapid/pipeline.cuh`: `tapid::PipelineBuilder` | test programs built with `set_entry_pc().add_flat_tail()` | No new builder name; do not write `PipelineProgramBuilder` |
| Existing trace | `TraceEvent` behind `TAPID_TEST_PIPELINE_TRACE` | issue/admit/release ordering, boundary lineage, `ReadyEmit` cohorts | Current ABI is enough for Step 4.5; #32 remains strict schema cleanup |
| Ready emit | `EmitRule::EmitPerSequence`, `TokenId.seq_rows`, retained window sink, `TraceEvent::ReadyEmit` | Tier-3 re-batch early per-sequence movement | #34 closed; #46 owns M3 dynamic counts |
| Public runtime feed/fetch | current `HostScheduler::SubmitToken` / `FetchResultWithTokenIds`; Step 6 facade later | host harness feeder/fetcher + terminal TokenId witness | Harness wraps current methods; 5b/Step 6 swaps to `feed`/`gather` |

The mock code below is intentionally **almost-runnable**: it uses live SDK names where they exist, and marks
new Step-4.5 hooks with `STEP45_EXPECTED_API`. Before compiling, assign stable enum values for the mock
`BlockClass` / `FuncType` ids and add the expected trace/ready-emit ABI.

## Files

| File | Responsibility |
|------|----------------|
| `tests/tapid_e2e_harness.cuh` | Host-only reusable harness: batch plans, deterministic payloads, delay profiles, feeder/fetcher, trace decoder, exact/close comparators, artifact bundles. |
| `tests/wheel_e2e_sops.cu` | SDK-pure developer TU. Includes only `tapid/sop.cuh`, `tapid/worker_op.cuh`, and optionally `tapid/pipeline.cuh`; registers all Step-4.5 SOPs and WorkerOPs. |
| `tests/wheel_e2e_test.cu` | Single-GPU Tier-1 binary: straight pipeline, local dispatch/combine, multi-frontier T/L probes, bound-scoreboard concurrency. |
| `tests/movement_e2e_test.cu` | Multi-GPU Tier-2/3 binary: P2P probe, AFD zig-zag, cross-device L/P frontier probes, re-batch with slow token/row delays. |
| `tests/phase5a_step4p5_source_contracts.sh` | Source-contract gate: SDK-pure TU includes only public `tapid/*.cuh`, no scheduler/private registry headers. |
| `src/scheduler_daemons.cu` / `include/buffer_types.cuh` | Trace-lineage events, Mode-P detector, cross-device Mode-L gate, ReadyEmitSelector hook, boundary budget mirror. |
| `src/device_agent.cu` | Peer-access probe and staged-DMA fallback inside the transport port. |
| `Makefile` | `wheel-e2e-test`, `movement-e2e-test`, `test-phase5a-step4p5-source-contracts`. |

## Current Blocking Boundary (updated 2026-07-05)

The remote destination substrate from the old boundary is LANDED and GPU-verified (see PROGRESS
record): peer sidecar bases + `peer_recv_block` descriptor table in `DeviceConfig`,
`ResolvePeerWorkRowPtr` on the actual allocated stride (#43 sized the sidecar arenas to match),
reception rings with per-slot sender-local credit (#31/#45), land≠run receiver admission
(`entry_source := terminal || bound_sb == nullptr`), sender-SBW-last remote flip, Mode-P/L
detectors (#35/#36), TokenId travel + terminal readback (#29/#38), and the current trace ABI
(#32 narrowed to strict observability cleanup).

The #34 row-granular re-gather boundary is LANDED and closed for the static k=2 Step-4.5 slice:

- `ReadyEmitSelector` realization via `EmitRule::EmitPerSequence`: consume-on-arrival into a
  retained window sink, per-sequence readiness over `ContribCount` + `TokenId.seq_rows`, and
  `TraceEvent::ReadyEmit` for cohort emission.
- Reception slots are released after the consume firing, not parked until whole-window gather.
- Consume firings use zero work-pool budget; the retained sink is the pinned window slot already
  charged at open. Emit firings charge the successor `pc_out` suffix peak.

The remaining honest boundaries are dynamic per-destination row counts (#46: T3.3b zero-row
destination; M3 dynamic counts) and the staged-DMA transport arm of #30 (P2P-absent portability;
L20X-4 is all-pairs P2P). `OutputPcPolicy::RecirculateCurrent` partial-source rollback is
fault-hardening, not a Step-4.5 demo-core blocker.

## Harness Mock (`tests/tapid_e2e_harness.cuh`)

```cpp
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "buffer_types.cuh"
#include "host_scheduler.cuh"
#include "tapid/pipeline.cuh"

namespace step45 {

struct SeqSpec {
    uint32_t seq_id;
    uint32_t n_rows;
};

struct BatchPlan {
    uint32_t request_id;
    std::vector<SeqSpec> seqs;
    uint32_t n_cols{64};
};

struct RowCoord {
    uint32_t request_id;
    uint32_t seq_id;
    uint32_t row_in_seq;
    uint32_t global_row;
};

enum class DelayAxis : uint8_t { None, Device, Seq, Row, TokenPos };

struct DelayConfig {
    DelayAxis axis{DelayAxis::None};
    uint32_t slow_seq_id{0};
    uint32_t slow_row_mod{0};
    uint32_t slow_token_pos{0};
    uint32_t slow_device{0};
    uint32_t fast_ms{0};
    uint32_t slow_ms{7};

    uint32_t delay_ms(uint32_t seq_id, uint32_t row, uint32_t token_pos, uint32_t device) const {
        switch (axis) {
            case DelayAxis::Device:   return device == slow_device ? slow_ms : fast_ms;
            case DelayAxis::Seq:      return seq_id == slow_seq_id ? slow_ms : fast_ms;
            case DelayAxis::Row:      return slow_row_mod != 0 && row % slow_row_mod == 0 ? slow_ms : fast_ms;
            case DelayAxis::TokenPos: return token_pos == slow_token_pos ? slow_ms : fast_ms;
            case DelayAxis::None:
            default:                  return fast_ms;
        }
    }
};

struct ExpectedRow {
    RowCoord coord;
    std::vector<float> values;
};

inline std::vector<RowCoord> expand(const BatchPlan& p) {
    std::vector<RowCoord> out;
    uint32_t g = 0;
    for (const SeqSpec& s : p.seqs) {
        for (uint32_t r = 0; r < s.n_rows; r++) {
            out.push_back(RowCoord{p.request_id, s.seq_id, r, g++});
        }
    }
    return out;
}

inline std::vector<BatchPlan> ragged_corpus(uint32_t tile) {
    return {
        BatchPlan{1000u, {SeqSpec{101u, 1u}, SeqSpec{202u, tile - 1u}, SeqSpec{303u, 3u * tile + 1u}}},
        BatchPlan{1001u, {SeqSpec{404u, tile + 1u}, SeqSpec{505u, 2u}, SeqSpec{606u, 2u * tile}}},
    };
}

inline float payload(uint32_t req, uint32_t seq, uint32_t row, uint32_t col) {
    // Exact in f32 while leaving room for k-copy sums and device tags.
    return float((req & 0xffu) * 65536u + (seq & 0xffu) * 256u + row * 8u + col);
}

inline std::vector<float> make_payload_matrix(const BatchPlan& p) {
    const auto rows = expand(p);
    std::vector<float> mat((size_t)rows.size() * p.n_cols);
    for (const RowCoord& rc : rows) {
        for (uint32_t c = 0; c < p.n_cols; c++) {
            mat[(size_t)rc.global_row * p.n_cols + c] = payload(p.request_id, rc.seq_id, rc.row_in_seq, c);
        }
    }
    return mat;
}

struct TraceLineage {
    TraceEvent event;
    SchedMode mode;
    uint32_t device_id;
    uint32_t program_version;
    uint32_t pc;
    BlockClass node_kind;
    uint32_t frontier_dblock;
    uint32_t seq_id;
    uint32_t slot_epoch;
    uint32_t boundary_id;
    uint32_t src_device;
    uint32_t dst_device;
    uint32_t free_work;
};

struct FailureArtifact {
    BatchPlan plan;
    std::string program_summary;
    std::string transport_branch;
    std::vector<TraceLineage> trace;
    std::vector<float> actual;
    std::vector<float> expected;
    std::string comparator;
};

inline void expect_exact(const char* name, const std::vector<float>& got,
                         const std::vector<float>& want, FailureArtifact* artifact) {
    if (got.size() != want.size()) {
        std::printf("[FAIL] %s size got=%zu want=%zu\n", name, got.size(), want.size());
        std::abort();
    }
    for (size_t i = 0; i < got.size(); i++) {
        if (got[i] != want[i]) {
            if (artifact != nullptr) {
                artifact->actual = got;
                artifact->expected = want;
                artifact->comparator = "ExpectExact";
            }
            std::printf("[FAIL] %s idx=%zu got=%f want=%f\n", name, i, got[i], want[i]);
            std::abort();
        }
    }
    std::printf("[PASS] %s\n", name);
}

inline void assert_boundary_chain(const std::vector<TraceLineage>& tr, uint32_t seq_id,
                                  uint32_t boundary_id) {
    bool leave = false, arrive = false, reentry = false;
    for (const auto& e : tr) {
        if (e.seq_id != seq_id || e.boundary_id != boundary_id) continue;
        // STEP45_EXPECTED_API: extend TraceEvent with BoundaryLeave, BoundaryArrive, RemoteTerminal.
        if ((uint32_t)e.event == 100u) leave = true;
        if ((uint32_t)e.event == 101u) arrive = leave;
        if ((uint32_t)e.event == 102u) reentry = arrive;
    }
    if (!leave || !arrive || !reentry) {
        std::printf("[FAIL] boundary chain seq=%u boundary=%u leave=%d arrive=%d reentry=%d\n",
                    seq_id, boundary_id, (int)leave, (int)arrive, (int)reentry);
        std::abort();
    }
}

inline void assert_fast_before_slow(const std::vector<TraceLineage>& tr,
                                    uint32_t fast_seq, uint32_t slow_seq) {
    int fast_emit = -1, slow_arrive = -1;
    for (size_t i = 0; i < tr.size(); i++) {
        if (tr[i].seq_id == fast_seq && (uint32_t)tr[i].event == 103u) fast_emit = (int)i;
        if (tr[i].seq_id == slow_seq && (uint32_t)tr[i].event == 101u) slow_arrive = (int)i;
    }
    if (!(fast_emit >= 0 && slow_arrive >= 0 && fast_emit < slow_arrive)) {
        std::printf("[FAIL] fast emit not before slow arrival fast=%d slow=%d\n", fast_emit, slow_arrive);
        std::abort();
    }
}

}  // namespace step45
```

## SDK-Pure SOP / WorkerOP TU (`tests/wheel_e2e_sops.cu`)

This TU is the SDK boundary proof. It must not include `sop_registry.cuh`, `scheduler_daemons.cuh`,
`device_config.cuh`, or `func_registry.cuh`.

```cpp
#include "tapid/sop.cuh"
#include "tapid/worker_op.cuh"

namespace step45_ids {
constexpr BlockClass Straight      = (BlockClass)20;
constexpr BlockClass LocalDispatch = (BlockClass)21;
constexpr BlockClass RouteRemote   = (BlockClass)22;
constexpr BlockClass Regroup       = (BlockClass)23;
constexpr BlockClass Combine       = (BlockClass)24;
constexpr BlockClass Output        = (BlockClass)25;

constexpr FuncType StageAffine     = (FuncType)10;
constexpr FuncType SlowIdentity    = (FuncType)11;
constexpr FuncType RouteByRule     = (FuncType)12;
constexpr FuncType RegroupLocal    = (FuncType)13;
constexpr FuncType DeviceTag       = (FuncType)14;
constexpr FuncType SumCombineBySeq = (FuncType)15;
}  // namespace step45_ids

__device__ bool StageAffineTagBody(tapid::TileCtx& ctx) {
    const float tag = 10000.0f * float(ctx.stage_idx + 1u) + float(ctx.K % 997u);
    const uint32_t nr = ctx.row_end - ctx.row_beg;
    const uint32_t nc = ctx.col_end - ctx.col_beg;
    for (uint32_t k = ctx.tl.linear_id; k < nr * nc; k += ctx.tl.stride) {
        uint32_t r = ctx.row_beg + k / nc;
        uint32_t c = ctx.col_beg + k % nc;
        ctx.out()[r * ctx.out_stride + c] = ctx.in(0)[r * ctx.in_stride + c] * 3.0f + tag;
    }
    return true;
}

__device__ bool SlowIdentityBody(tapid::TileCtx& ctx) {
    // Delay comes through StageDirective::params.comm in the current ABI:
    // dst_device=axis, src_stage=slow selector, n_expected=slow_ms, flags=fast_ms.
    const uint32_t slow_ms = ctx.K;  // BuildTileCtx maps params.gemm today; Step 4.5 wires DelayConfig.
    const uint64_t spins = (uint64_t)slow_ms * 1000000ull / 64ull;
    for (uint64_t i = 0; i < spins; i++) __nanosleep(64);
    const uint32_t nr = ctx.row_end - ctx.row_beg;
    const uint32_t nc = ctx.col_end - ctx.col_beg;
    for (uint32_t k = ctx.tl.linear_id; k < nr * nc; k += ctx.tl.stride) {
        uint32_t r = ctx.row_beg + k / nc;
        uint32_t c = ctx.col_beg + k % nc;
        ctx.out()[r * ctx.out_stride + c] = ctx.in(0)[r * ctx.in_stride + c];
    }
    return true;
}

__device__ bool RouteByRuleBody(tapid::TileCtx& ctx) {
    const uint32_t nr = ctx.row_end - ctx.row_beg;
    for (uint32_t k = ctx.tl.linear_id; k < nr; k += ctx.tl.stride) {
        const uint32_t row = ctx.row_beg + k;
        DestRoute route{};
        route.batch_id = row;                         // harness maps row -> seq_id.
        route.dest.device_id = (row % (uint32_t)N_DEVICES);
        BlockRef dst = ctx.out_ref_for_device(route.dest.device_id);
        ctx.emit_row(dst, row, route);                 // Step 4.5 transport port owns WriteLocal/Remote.
    }
    return true;
}

__device__ bool RegroupLocalBody(tapid::TileCtx& ctx) {
    const uint32_t nr = ctx.row_end - ctx.row_beg;
    const uint32_t nc = ctx.col_end - ctx.col_beg;
    for (uint32_t k = ctx.tl.linear_id; k < nr * nc; k += ctx.tl.stride) {
        uint32_t r = ctx.row_beg + k / nc;
        uint32_t c = ctx.col_beg + k % nc;
        DestRoute route = ctx.route(0, r);
        uint32_t local_row = route.batch_id;           // mock regroup key.
        ctx.out()[local_row * ctx.out_stride + c] = ctx.in(0)[r * ctx.in_stride + c];
    }
    return true;
}

__device__ bool DeviceTagBody(tapid::TileCtx& ctx) {
    const float tag = 1000.0f * float(ctx.stage_idx + 1u);
    const uint32_t nr = ctx.row_end - ctx.row_beg;
    const uint32_t nc = ctx.col_end - ctx.col_beg;
    for (uint32_t k = ctx.tl.linear_id; k < nr * nc; k += ctx.tl.stride) {
        uint32_t r = ctx.row_beg + k / nc;
        uint32_t c = ctx.col_beg + k % nc;
        ctx.out()[r * ctx.out_stride + c] = ctx.in(0)[r * ctx.in_stride + c] + tag;
    }
    return true;
}

__device__ bool SumCombineBySeqBody(tapid::TileCtx& ctx) {
    const uint32_t nr = ctx.row_end - ctx.row_beg;
    const uint32_t nc = ctx.col_end - ctx.col_beg;
    for (uint32_t k = ctx.tl.linear_id; k < nr * nc; k += ctx.tl.stride) {
        uint32_t r = ctx.row_beg + k / nc;
        uint32_t c = ctx.col_beg + k % nc;
        ctx.out()[r * ctx.out_stride + c] = ctx.in(0)[r * ctx.in_stride + c] +
                                            ctx.in(1)[r * ctx.in_stride + c];
    }
    return true;
}

namespace {
constexpr tapid::KernelDescriptor UNARY_ROW{
    1u, 0u, StageDependency::RowStripe, tapid::KernelDimRule::Identity};
constexpr tapid::KernelDescriptor BINARY_ROW{
    2u, 0u, StageDependency::RowStripe, tapid::KernelDimRule::Identity};

SOP Single(FuncType f) {
    SOP s{};
    s.n_stages = 1; s.n_pingpong = 0; s.fetch = FetchRule::Single;
    s.fanout = FanoutRule::SingleSink; s.weight_src = WeightSource::None;
    s.handler = JobHandlerMode::WORKER; s.out_pc = OutputPcPolicy::DefaultNext;
    s.stage[0].func = f; s.stage[0].directive = DirectiveType::Standard2D;
    s.stage[0].dep = StageDependency::TileLocal;
    return s;
}

SOP RowThenBarrier() {
    SOP s = Single(step45_ids::StageAffine);
    s.n_stages = 2; s.n_pingpong = 1;
    s.stage[0].dep = StageDependency::RowStripe;
    s.stage[1] = s.stage[0];
    s.stage[1].dep = StageDependency::FullBarrier;
    return s;
}

SOP BulkRoute(FuncType f) {
    SOP s = Single(f);
    s.fanout = FanoutRule::BulkByDevice;
    return s;
}

SOP Recombine() {
    SOP s = Single(step45_ids::SumCombineBySeq);
    s.fetch = FetchRule::GatherByKeyWindow;
    s.fanout = FanoutRule::SingleSink;
    s.has_combine = 1;
    s.combine_rule.key_rule = CombineKeyRule::SeqKey;
    s.combine_rule.op = CombineOp::Sum;
    s.combine_rule.emit = EmitRule::EmitForwardBlock;
    s.combine_rule.expected_static = 2;
    return s;
}

const SOP SOP_STRAIGHT = RowThenBarrier();
const SOP SOP_LOCAL_DISPATCH = BulkRoute(step45_ids::RouteByRule);
const SOP SOP_ROUTE_REMOTE = BulkRoute(step45_ids::RouteByRule);
const SOP SOP_REGROUP = Single(step45_ids::RegroupLocal);
const SOP SOP_COMBINE = Recombine();
const SOP SOP_OUTPUT = Single(step45_ids::StageAffine);
}

REGISTER_SOP(step45_straight, step45_ids::Straight, SOP_STRAIGHT);
REGISTER_SOP(step45_local_dispatch, step45_ids::LocalDispatch, SOP_LOCAL_DISPATCH);
REGISTER_SOP(step45_route_remote, step45_ids::RouteRemote, SOP_ROUTE_REMOTE);
REGISTER_SOP(step45_regroup, step45_ids::Regroup, SOP_REGROUP);
REGISTER_SOP(step45_combine, step45_ids::Combine, SOP_COMBINE);
REGISTER_SOP(step45_output, step45_ids::Output, SOP_OUTPUT);

REGISTER_WORKER_OP(step45_stage_affine, step45_ids::StageAffine, StageAffineTagBody, UNARY_ROW);
REGISTER_WORKER_OP(step45_slow_identity, step45_ids::SlowIdentity, SlowIdentityBody, UNARY_ROW);
REGISTER_WORKER_OP(step45_route_by_rule, step45_ids::RouteByRule, RouteByRuleBody, UNARY_ROW);
REGISTER_WORKER_OP(step45_regroup_local, step45_ids::RegroupLocal, RegroupLocalBody, UNARY_ROW);
REGISTER_WORKER_OP(step45_device_tag, step45_ids::DeviceTag, DeviceTagBody, UNARY_ROW);
REGISTER_WORKER_OP(step45_sum_combine_by_seq, step45_ids::SumCombineBySeq, SumCombineBySeqBody, BINARY_ROW);
```

## Program Builders Used by Tests

```cpp
static SetProgramPayload straight_program() {
    Step s[2] = {};
    s[0].node_kind = step45_ids::Straight; s[0].layer_idx = 0; s[0].next_pc = 1;
    s[1].node_kind = step45_ids::Output;   s[1].layer_idx = 0; s[1].next_pc = 1;
    s[1].flags = STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META;
    return tapid::PipelineBuilder{}.set_entry_pc(0).add_flat_tail(s, 2).build();
}

static SetProgramPayload local_dispatch_program() {
    Step s[5] = {};
    s[0].node_kind = step45_ids::LocalDispatch; s[0].next_pc = 1;
    s[1].node_kind = step45_ids::Regroup;       s[1].next_pc = 2;
    s[2].node_kind = step45_ids::Output;        s[2].next_pc = 3;
    s[3].node_kind = step45_ids::Combine;       s[3].next_pc = 4;
    s[4].node_kind = step45_ids::Output;        s[4].next_pc = 4;
    s[4].flags = STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META;
    return tapid::PipelineBuilder{}.set_entry_pc(0).add_flat_tail(s, 5).build();
}

static SetProgramPayload afd_zigzag_program() {
    Step s[4] = {};
    s[0].node_kind = step45_ids::RouteRemote; s[0].next_pc = 1;  // dev0 -> dev1 boundary leave
    s[1].node_kind = step45_ids::Output;      s[1].next_pc = 2;  // dev1 tag/identity
    s[2].node_kind = step45_ids::RouteRemote; s[2].next_pc = 3;  // dev1 -> dev0 return
    s[3].node_kind = step45_ids::Output;      s[3].next_pc = 3;
    s[3].flags = STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META;
    return tapid::PipelineBuilder{}.set_entry_pc(0).add_flat_tail(s, 4).build();
}

static SetProgramPayload rebatch_program() {
    Step s[5] = {};
    s[0].node_kind = step45_ids::RouteRemote; s[0].next_pc = 1;  // fan-out k=2
    s[1].node_kind = step45_ids::Regroup;     s[1].next_pc = 2;
    s[2].node_kind = step45_ids::Output;      s[2].next_pc = 3;  // DeviceTag/SlowIdentity
    s[3].node_kind = step45_ids::Combine;     s[3].next_pc = 4;  // ReadyEmitSelector
    s[4].node_kind = step45_ids::Output;      s[4].next_pc = 4;
    s[4].flags = STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META;
    return tapid::PipelineBuilder{}.set_entry_pc(0).add_flat_tail(s, 5).build();
}
```

## Tier 1 Test Cases (`tests/wheel_e2e_test.cu`)

### T1.1 Straight Pipeline: Pairing + Computation

```cpp
static void t11_straight_pipeline(HostScheduler& rt) {
    rt.set_program(straight_program(), std::chrono::milliseconds(1000));
    auto plans = step45::ragged_corpus((uint32_t)ROW_DIM_PER_BLOCK);
    for (const auto& p : plans) submit_plan(rt, p, step45::make_payload_matrix(p));

    auto got = fetch_all_rows_out_of_order_with_token_ids(rt, plans);
    auto want = expected_stage_affine(plans, /*n_stages=*/3);
    step45::FailureArtifact artifact{plans[0], "straight_program", "WriteLocal"};
    step45::expect_exact("T1.1 straight pipeline pairing+computation", got, want, &artifact);
}
```

Assertions:
- final rows pair to `(request_id, seq_id, row_in_seq)` by both `TokenId` and payload;
- `StageAffineTag` catches wrong `pc`, skipped stage, duplicated stage, and wrong stage order;
- out-of-order `FetchResult` does not affect pairing.

### T1.2 Local Dispatch + Combine

```cpp
static void t12_local_dispatch_combine(HostScheduler& rt) {
    rt.set_program(local_dispatch_program(), std::chrono::milliseconds(1000));
    step45::BatchPlan p{2000u, {{11u, 1u}, {22u, 5u}, {33u, 130u}}, 64u};
    submit_plan(rt, p, step45::make_payload_matrix(p));

    auto got = fetch_all_rows_out_of_order(rt, {p});
    auto want = expected_local_dispatch_combine(p, /*k=*/2);
    step45::expect_exact("T1.2 local dispatch/regroup/combine", got, want, nullptr);
    assert_no_remote_atomics(read_trace());
    assert_all_budgets_restored();
}
```

Assertions:
- `RouteByRule -> RegroupLocal -> DeviceTag -> SumCombineBySeq` works with `WriteLocal`;
- sidecars (`DestRoute`, `valid`) distinguish misroute from combine math failure;
- budget and scratch restore after drain.

### T1.3 Multi-Frontier Mode T/L

```cpp
static void t13_frontier_modes(HostScheduler& rt) {
    rt.update_config(ConfigField::SchedMode, (uint32_t)SchedMode::T);
    rt.set_program(straight_program(), std::chrono::milliseconds(1000));
    for (const auto& p : step45::ragged_corpus((uint32_t)ROW_DIM_PER_BLOCK)) {
        submit_plan_interleaved(rt, p, step45::make_payload_matrix(p));
    }
    auto trace_t = read_trace();
    assert_highest_pc_first(trace_t);
    assert_multi_frontier_soak_restores_budget(trace_t);

    rt.update_config(ConfigField::SchedMode, (uint32_t)SchedMode::L);
    submit_plan(rt, step45::BatchPlan{3000u, {{1u, 3u}, {2u, 257u}}, 64u}, {});
    auto trace_l = read_trace();
    assert_no_foreign_admission_until_terminal(trace_l, /*request_id=*/3000u);
}
```

Assertions:
- Mode T picks highest-`pc` READY under `SlowIdentity` churn;
- Mode L traces one batch and blocks foreign admission until terminal;
- assertions use trace order, never sleep/wall-clock.

### T1.4 Bound-Scoreboard Pipeline Concurrency

```cpp
static void t14_scoreboard_concurrency(HostScheduler& rt) {
    rt.set_program(straight_program(), std::chrono::milliseconds(1000));
    for (uint32_t i = 0; i < N_SCORE_BOARD + 1; i++) {
        submit_plan_async(rt, step45::BatchPlan{4000u + i, {{100u + i, 17u}}, 64u});
    }
    auto trace = read_trace();
    assert_exactly_n_scoreboard_admitted(trace, N_SCORE_BOARD);
    complete_one_batch(rt);
    assert_one_pending_admitted(read_trace());

    rt.set_program(local_dispatch_program(), std::chrono::milliseconds(1000)); // quiesced swap.
    assert_no_old_program_version_in_trace(read_trace());
}
```

Assertions:
- one active `PipelineProgram` at a time;
- `N_SCORE_BOARD` bounds concurrency;
- quiesced second program catches stale per-program state.

## Tier 2 Test Cases (`tests/movement_e2e_test.cu`)

### T2.0 P2P Probe

```cpp
static std::string probe_transport_branch() {
    bool any_p2p = false;
    for (int i = 0; i < device_count(); i++) {
        for (int j = 0; j < device_count(); j++) {
            int can = 0;
            cudaDeviceCanAccessPeer(&can, i, j);
            std::printf("p2p[%d][%d]=%d\n", i, j, can);
            any_p2p = any_p2p || (i != j && can != 0);
        }
    }
    return any_p2p ? "WriteRemoteInlineP2P" : "WriteRemoteStagedDMA";
}
```

### T2.1 AFD Zig-Zag, No Re-Batch

```cpp
static void t21_afd_zigzag(HostScheduler& rt) {
    auto branch = probe_transport_branch();
    rt.update_config(ConfigField::SchedMode, (uint32_t)SchedMode::P);
    rt.set_program(afd_zigzag_program(), std::chrono::milliseconds(1000));

    step45::BatchPlan p{5000u, {{71u, 1u}, {72u, 129u}, {73u, 511u}}, 64u};
    submit_plan(rt, p, step45::make_payload_matrix(p));
    auto got = fetch_all_rows_out_of_order(rt, {p});
    auto want = expected_path_tags(p, {0u, 1u, 0u});
    step45::FailureArtifact artifact{p, "afd_zigzag_program", branch};
    step45::expect_exact("T2.1 AFD zig-zag", got, want, &artifact);

    auto trace = read_trace();
    step45::assert_boundary_chain(trace, /*seq_id=*/71u, /*boundary_id=*/0u);
    assert_mode_p_admits_after_leave_before_return(trace);
    assert_no_remote_atomics(trace);
    assert_recv_budget_restored();
}
```

Assertions:
- no re-batch, whole matrix in/out across devices;
- boundary leave/arrive/remote-terminal lineage carries `seq_id`;
- Mode P admits next batch after leave event and before return;
- same test passes under inline P2P or staged-DMA branch.

### T2.2 Cross-Device Mode L Traveling Label

```cpp
static void t22_cross_device_mode_l(HostScheduler& rt) {
    rt.update_config(ConfigField::SchedMode, (uint32_t)SchedMode::L);
    rt.set_program(afd_zigzag_program(), std::chrono::milliseconds(1000));

    submit_plan_async(rt, step45::BatchPlan{5100u, {{88u, 257u}}, 64u});
    submit_plan_async(rt, step45::BatchPlan{5101u, {{99u, 3u}}, 64u});
    auto trace = read_trace_until_terminal(/*seq_id=*/88u);
    assert_no_admission_for_seq_before_remote_terminal(trace, /*blocked_seq=*/99u, /*traced_seq=*/88u);
}
```

Assertions:
- device-local `BlockRef` trace is not enough after handoff;
- `TokenId.seq_id` plus remote-terminal signal gates next admission.

## Tier 3 Re-Batch Test Cases

### T3.1 Static Fan-Out, Slow Token/Row Delay

```cpp
static void t31_rebatch_slow_rows(HostScheduler& rt) {
    rt.update_config(ConfigField::SchedMode, (uint32_t)SchedMode::T);
    rt.set_program(rebatch_program(), std::chrono::milliseconds(1000));

    step45::DelayConfig delay{};
    delay.axis = step45::DelayAxis::TokenPos;
    delay.slow_token_pos = ROW_DIM_PER_BLOCK + 3u;
    delay.slow_ms = 9u;
    install_delay_config(rt, delay); // STEP45_EXPECTED_API: maps to stage params/runtime config.

    step45::BatchPlan p{6000u, {
        {101u, 1u},
        {202u, (uint32_t)ROW_DIM_PER_BLOCK - 1u},
        {303u, 3u * (uint32_t)ROW_DIM_PER_BLOCK + 1u},
    }, 64u};
    submit_plan(rt, p, step45::make_payload_matrix(p));

    auto trace = read_trace();
    step45::assert_fast_before_slow(trace, /*fast_seq=*/101u, /*slow_seq=*/303u);
    assert_no_terminal_publish_before_seq_complete(trace, /*seq_id=*/303u);

    auto got = fetch_all_rows_out_of_order(rt, {p});
    auto want = expected_rebatch_sum(p, /*k=*/2);
    step45::expect_exact("T3.1 re-batch slow token/row", got, want, nullptr);
}
```

Assertions:
- a short sequence can terminal-publish before a long sequence;
- fast rows/tokens inside a long sequence can move before a delayed peer;
- the final sequence output waits for every in-sequence row/token;
- `SumCombineBySeq` output matches `k * payload + sum(device_tags)`.

### T3.2 Mixed-Sequence Recombine Block

```cpp
static void t32_mixed_sequence_ready_selector(HostScheduler& rt) {
    rt.set_program(rebatch_program(), std::chrono::milliseconds(1000));
    install_delay_config(rt, step45::DelayConfig{step45::DelayAxis::Seq, 202u, 0u, 0u, 0u, 0u, 8u});

    step45::BatchPlan p{6100u, {{101u, 4u}, {202u, 4u}}, 64u};
    force_same_recombine_sink({101u, 202u}); // STEP45_EXPECTED_API test hook.
    submit_plan(rt, p, step45::make_payload_matrix(p));

    auto trace = read_trace();
    assert_ready_emit_for_seq_before_other_seq(trace, /*ready_seq=*/101u, /*waiting_seq=*/202u);
    assert_no_per_block_fire(trace, /*mixed_sink_id=*/0u);
}
```

Assertions:
- `ReadyEmitSelector` fires per sequence, not per `DataBlock`;
- seq 101 advances while seq 202 waits in the same recombine sink;
- this covers the exact Step-2/Step-3 D3.6 hazard.

### T3.3 Zero-Row Destination

```cpp
static void t33_zero_row_destination(HostScheduler& rt) {
    rt.set_program(rebatch_program(), std::chrono::milliseconds(1000));
    configure_route_mask(/*dst_device=*/2, /*rows=*/0); // STEP45_EXPECTED_API.
    step45::BatchPlan p{6200u, {{303u, 257u}}, 64u};
    submit_plan(rt, p, step45::make_payload_matrix(p));
    auto trace = read_trace();
    assert_explicit_null_ref_for_empty_destination(trace, /*dst_device=*/2);
    assert_no_expected_equals_finished_zero_cleanup(trace);
}
```

Assertions:
- empty destination is explicit null/unused output ref;
- no hidden `expected == finished == 0` completion path.

## Source Contract Gate

`tests/phase5a_step4p5_source_contracts.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail

sdk_tu=tests/wheel_e2e_sops.cu
harness=tests/tapid_e2e_harness.cuh
impl=docs/architecture/phase5_engine/phase5a/IMPLEMENT_step4p5_two_wheel_e2e.md

grep -q '#include "tapid/sop.cuh"' "$sdk_tu"
grep -q '#include "tapid/worker_op.cuh"' "$sdk_tu"
! grep -q 'sop_registry.cuh\|scheduler_daemons.cuh\|device_config.cuh\|func_registry.cuh' "$sdk_tu"
grep -q 'REGISTER_SOP' "$sdk_tu"
grep -q 'REGISTER_WORKER_OP' "$sdk_tu"
grep -q 'DelayConfig' "$harness"
grep -q 'STEP45_EXPECTED_API' "$impl"
grep -q '^wheel-e2e-test:' Makefile
grep -q '^movement-e2e-test:' Makefile
```

## Build / Run Order

1. Source contracts:
   `bash tests/phase5a_step4p5_source_contracts.sh`
2. Tier 1:
   `make wheel-e2e-test ARCH=sm_89 && ./build/wheel_e2e_test`
3. Tier 2/3:
   `make movement-e2e-test ARCH=sm_89 && ./build/movement_e2e_test 0 1 2`
4. Record in PROGRESS:
   P2P matrix, transport branch, PASS line, GPU model, commit id.

## Execution Checklist

- [x] Add stable Step-4.5 test ids or guarded local casts for `BlockClass` and `FuncType`
      (movement vocabulary raised `MAX_WORKER_OP` 16→32).
- [x] Extend trace ABI with boundary leave/arrive/terminal/ReadyEmit events +
      `src_device/dst_device` lineage.
- [x] Add `DelayConfig` plumbing through stage params (issue #33; SlowIdentity row-threshold axis).
- [x] Add `ReadyEmitSelector` hook point for Recombine/Combine SOPs; default remains counters==K
      for non-`EmitPerSequence` SOPs — issue #34 static k=2 slice.
- [x] Implement `tests/tapid_e2e_harness.cuh`.
- [x] Implement `tests/wheel_e2e_sops.cu` with public SDK includes only.
- [x] Implement `tests/wheel_e2e_test.cu` T1.1–T1.4.
- [x] Implement `tests/movement_e2e_test.cu` T2.0 P2P probe.
- [x] Implement `tests/movement_e2e_test.cu` T2.1/T2.2/T3.1/T3.2/T3.3
      (T3.3b blocked on M3 dynamic counts).
- [x] Add source-contract and Makefile targets.
- [x] Verify tier-by-tier on L20X-4 before marking PROGRESS items complete (records in PROGRESS).
