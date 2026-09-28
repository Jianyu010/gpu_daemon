// pipeline_test.cu — Phase 5a · Step 2 Pipeline gate.
//
// Gate A (host, no GPU): the validation + unroll + builder + payload-ABI surface — the logic
// Step 2 owns that needs no device. Runs on CPU; no kernel launch, no cudaMalloc.
//   A1. Validation rejection (out-of-range next_pc / unregistered node_kind / non-terminal cycle /
//       unroll overflow) → InvalidPayload; a well-formed program → Ok.
//   A2. Folded-replay unroll — RepeatBlock(body×count) == the explicit unrolled steps[].
//   A3. Payload/builder ABI — sizeof(Step)==12, SetProgramPayload<=CMD_PAYLOAD_BYTES (compile-time),
//       PipelineBuilder::build() round-trips a hand-constructed payload.
//   A4. Seqlock odd/even logic — the writer/reader version protocol (host simulation).
//   A5. Idle-poll backoff arithmetic (issues #130, #134) — PollBackoffNext ramp to the 1 ms
//       ceiling, saturation at it, clamp, the disable control, and uint32 multiply overflow.
//       Lives here because Gate A is the repo's host-only home for __host__ __device__
//       scheduler-substrate helpers; the policy is pure arithmetic and needs no GPU.
//
// Gate B (device, needs MAX_DEVICES GPUs): B1 pc-stamp/advance/TERMINAL (MatSum oracle),
// B2 meta-pool, B3 seqlock install/read, B4 Mode T/L + budget/ledger (issue-trace, not
// wall-clock), B5 block-conflict, B6 non-program (set_pipeline) regression + empty-submit
// refusal, B7 release-before-cleaner
// stress, B8 B_DROPPED suffix-drop. Runs the real daemons via HostScheduler and reads the
// per-issue-round trace ring (TAPID_TEST_PIPELINE_TRACE — the pipeline-test Make target
// builds all sources single-shot with the flag, like the coord-e2e target).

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
#include "sop_test_ids.cuh"
#include "models/workerop/common/op_ids.cuh"     // common_op::MatrixSum (B6's explicit pipeline)
#include "core/shared/auxiliary.cuh"        // PollBackoffNext (A5)
#include "core/shared/pipeline_validate.cuh"
#include "tapid/pipeline.cuh"
#ifdef TAPID_TEST_PIPELINE_TRACE
#include "core/host_side/host_scheduler.cuh"
#endif

static int g_pass = 0, g_fail = 0;
static void report(const char* name, bool ok) {
    printf("  %s %s\n", ok ? "[PASS]" : "[FAIL]", name);
    if (ok) g_pass++; else g_fail++;
}

// Build a minimal valid program: TestA(layer r) → ... → Legacy TERMINAL.
static SetProgramPayload make_valid_program() {
    Step tail[1] = {};
    tail[0].node_kind = sop_test_node::Legacy;
    tail[0].flags     = STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META;
    // Build: 3 repeats of body (pc 0,1,2) + tail (pc 3). next_pc of each body step = its own+1.
    // We craft explicit next_pc per unrolled position by using flat sections (clearer for the test).
    Step steps[4] = {};
    steps[0].node_kind = sop_test_node::TestA; steps[0].layer_idx = 0; steps[0].next_pc = 1;
    steps[1].node_kind = sop_test_node::TestA; steps[1].layer_idx = 1; steps[1].next_pc = 2;
    steps[2].node_kind = sop_test_node::TestB; steps[2].layer_idx = 2; steps[2].next_pc = 3;
    steps[3] = tail[0];                     steps[3].next_pc = 3;
    tapid::PipelineBuilder bld;
    bld.set_entry_pc(0).add_flat_tail(steps, 4);
    return bld.build();
}

// A1 — validation rejection + accept.
static void test_validation() {
    ProgramUnroll u;
    // valid
    {
        SetProgramPayload p = make_valid_program();
        report("A1 valid program accepted",
               ValidateAndUnrollProgram(p, u) == HostCommandResult::Ok && u.n_steps == 4);
    }
    // out-of-range next_pc
    {
        SetProgramPayload p = make_valid_program();
        p.sections[0].steps[1].next_pc = 99;
        report("A1 out-of-range next_pc rejected",
               ValidateAndUnrollProgram(p, u) == HostCommandResult::InvalidPayload);
    }
    // unregistered node_kind
    {
        SetProgramPayload p = make_valid_program();
        p.sections[0].steps[0].node_kind = (BlockClass)50;   // not Legacy/TestA/TestB
        report("A1 unregistered node_kind rejected",
               ValidateAndUnrollProgram(p, u) == HostCommandResult::InvalidPayload);
    }
    // non-terminal cycle (no TERMINAL reachable from entry)
    {
        SetProgramPayload p = make_valid_program();
        p.sections[0].steps[3].flags  = 0;        // strip terminal
        p.sections[0].steps[3].next_pc = 0;       // 0→1→2→3→0 cycle, no terminal
        report("A1 non-terminal cycle rejected",
               ValidateAndUnrollProgram(p, u) == HostCommandResult::InvalidPayload);
    }
    // unroll overflow — layer_idx wraps uint16_t
    {
        Step body[1] = {};
        body[0].node_kind = sop_test_node::TestA; body[0].next_pc = 0;
        SetProgramPayload p{};
        p.entry_pc = 0; p.n_sections = 1;
        p.sections[0].tag = SECTION_REPEAT; p.sections[0].n_steps = 1;
        p.sections[0].base_layer = 0; p.sections[0].layer_stride = 2;
        p.sections[0].count = 40000;             // 0 + 39999*2 = 79998 > 0xFFFF
        p.sections[0].steps[0] = body[0];
        report("A1 unroll layer overflow rejected",
               ValidateAndUnrollProgram(p, u) == HostCommandResult::InvalidPayload);
    }
    // unroll overflow — total n_steps > MAX_PROGRAM_STEPS
    {
        Step body[MAX_SECTION_STEPS] = {};
        for (int i = 0; i < (int)MAX_SECTION_STEPS; i++) {
            body[i].node_kind = sop_test_node::TestA; body[i].next_pc = 0;
        }
        SetProgramPayload p{};
        p.entry_pc = 0; p.n_sections = 1;
        p.sections[0].tag = SECTION_REPEAT; p.sections[0].n_steps = MAX_SECTION_STEPS;
        p.sections[0].base_layer = 0; p.sections[0].layer_stride = 0;
        p.sections[0].count = (MAX_PROGRAM_STEPS / MAX_SECTION_STEPS) + 10;  // overflow MAX_PROGRAM_STEPS
        for (int i = 0; i < (int)MAX_SECTION_STEPS; i++) p.sections[0].steps[i] = body[i];
        report("A1 unroll n_steps overflow rejected",
               ValidateAndUnrollProgram(p, u) == HostCommandResult::InvalidPayload);
    }
}

// A2 — folded RepeatBlock unrolls to the same flat steps[] an explicit program would.
static void test_unroll() {
    // folded: body {TestA, TestB} × 3, stride 1, then flat tail {Legacy TERMINAL}.
    // The REPEAT body carries placeholder next_pc values: the validator owns
    // absolute fallthrough patching across repeats and into the following tail.
    Step tail[1] = {};
    tail[0].node_kind = sop_test_node::Legacy; tail[0].flags = STEP_FLAG_TERMINAL; tail[0].next_pc = 6;
    SetProgramPayload folded{};
    folded.entry_pc = 0; folded.n_sections = 2;
    folded.sections[0].tag = SECTION_REPEAT; folded.sections[0].n_steps = 2;
    folded.sections[0].base_layer = 5; folded.sections[0].layer_stride = 1; folded.sections[0].count = 3;
    folded.sections[0].steps[0].node_kind = sop_test_node::TestA;
    folded.sections[0].steps[0].next_pc = 0;   // placeholder, ignored by REPEAT unroll
    folded.sections[0].steps[1].node_kind = sop_test_node::TestB;
    folded.sections[0].steps[1].next_pc = 0;   // placeholder, ignored by REPEAT unroll
    folded.sections[1].tag = SECTION_FLAT; folded.sections[1].n_steps = 1; folded.sections[1].count = 1;
    folded.sections[1].steps[0] = tail[0];

    ProgramUnroll u;
    bool ok = ValidateAndUnrollProgram(folded, u) == HostCommandResult::Ok && u.n_steps == 7;
    // expected explicit: pc0/1 L5, pc2/3 L6, pc4/5 L7, pc6 Legacy TERMINAL
    ok = ok && u.staging[0].node_kind == sop_test_node::TestA && u.staging[0].layer_idx == 5;
    ok = ok && u.staging[1].node_kind == sop_test_node::TestB && u.staging[1].layer_idx == 5;
    ok = ok && u.staging[2].node_kind == sop_test_node::TestA && u.staging[2].layer_idx == 6;
    ok = ok && u.staging[3].node_kind == sop_test_node::TestB && u.staging[3].layer_idx == 6;
    ok = ok && u.staging[4].node_kind == sop_test_node::TestA && u.staging[4].layer_idx == 7;
    ok = ok && u.staging[5].node_kind == sop_test_node::TestB && u.staging[5].layer_idx == 7;
    ok = ok && u.staging[6].node_kind == sop_test_node::Legacy &&
               (u.staging[6].flags & STEP_FLAG_TERMINAL);
    bool chain_ok = ok;
    for (uint32_t i = 0u; i < 6u; i++) chain_ok = chain_ok && u.staging[i].next_pc == i + 1u;
    chain_ok = chain_ok && u.staging[6].next_pc == 6u;
    report("A2 folded-replay unroll == explicit", ok);
    report("A2 REPEAT next_pc falls through body/repeats/tail", chain_ok);
}

// A2c — full 48-layer Qwen3.5-122B MoE program capacity (issue #188 program-v2).
// The MoE cadence repeats a 4-layer group 12 times (48 layers): each layer is
// mixer -> router -> expert, so ONE group body is 12 LOGICAL steps. The dense
// 27B model's 8-step GDN:FA cadence no longer bounds the section: this is the
// payload-v2 path where MAX_SECTION_STEPS must hold 12. Unrolled logical =
// 12 groups * 12 + final-norm = 145 <= MAX_PROGRAM_STEPS (512); the EP lowering
// to 24 PHYSICAL steps per group is exercised by parallel_strategies_test
// (12 -> 288 + 1 final-norm = 289 physical).
static SetProgramPayload make_full_moe_program() {
    // 12-step REPEAT body, layer_delta {0,0,0,1,1,1,2,2,2,3,3,3} (step/3),
    // stride 4, count 12 -> layer_idx 0..47. TestA=mixer, TestB=router,
    // TestA=expert (only two registered fixture kinds).
    Step body[12] = {};
    for (int i = 0; i < 12; i++) {
        body[i].node_kind   = (i % 3 == 1) ? sop_test_node::TestB : sop_test_node::TestA;
        body[i].layer_delta = (uint8_t)(i / 3);   // {0,0,0,1,1,1,2,2,2,3,3,3}
        body[i].next_pc     = 0;                   // placeholder; REPEAT unroll owns fallthrough
    }
    Step tail[1] = {};
    tail[0].node_kind = sop_test_node::Legacy;
    tail[0].flags     = STEP_FLAG_TERMINAL;
    tail[0].next_pc   = 144;

    SetProgramPayload p{};
    p.entry_pc = 0; p.n_sections = 2;
    p.sections[0].tag = SECTION_REPEAT; p.sections[0].n_steps = 12;
    p.sections[0].base_layer = 0; p.sections[0].layer_stride = 4; p.sections[0].count = 12;
    // Copy only the steps the compiled section array physically holds; the
    // validator rejects the n_steps=12 claim when MAX_SECTION_STEPS < 12 (the
    // issue #188 RED), so the un-copied tail is never read before the fix.
    const uint8_t copyable = (uint8_t)((int)MAX_SECTION_STEPS < 12 ? (int)MAX_SECTION_STEPS : 12);
    for (int i = 0; i < (int)copyable; i++) p.sections[0].steps[i] = body[i];
    p.sections[1].tag = SECTION_FLAT; p.sections[1].n_steps = 1; p.sections[1].count = 1;
    p.sections[1].steps[0] = tail[0];
    return p;
}

static void test_full_moe_program() {
    SetProgramPayload p = make_full_moe_program();

    // Section capacity: the 12-step MoE cadence body must fit ONE REPEAT body.
    report("A2c 12-step MoE cadence body fits MAX_SECTION_STEPS",
           p.sections[0].n_steps <= (uint8_t)MAX_SECTION_STEPS);

    // Unroll + bounds: 145 logical steps, layer_idx 0..47 (group*4 + step/3).
    ProgramUnroll u;
    bool ok = ValidateAndUnrollProgram(p, u) == HostCommandResult::Ok &&
              u.n_steps == 145u;
    ok = ok && u.n_steps <= (uint32_t)MAX_PROGRAM_STEPS;
    for (uint32_t r = 0u; ok && r < 12u; r++)
        for (uint32_t j = 0u; j < 12u; j++)
            ok = ok && u.staging[r * 12u + j].layer_idx == (uint16_t)(r * 4u + j / 3u);
    ok = ok && u.staging[144].node_kind == sop_test_node::Legacy &&
               (u.staging[144].flags & STEP_FLAG_TERMINAL);
    for (uint32_t i = 1u; ok && i < 144u; i++)   // MoE steps only (0..143); tail is the flat norm
        ok = ok && u.staging[i].layer_idx >= u.staging[i - 1].layer_idx;
    report("A2c 48-layer MoE unroll: 145 logical steps, layers 0..47 monotonic", ok);

    // Payload memcpy: the full SetProgramPayload must round-trip byte-identically
    // through a raw byte buffer — exactly the framing ApplySetProgram receives —
    // and every section's steps[] must survive (a truncated copy would zero the
    // far sections). sizeof(SetProgramPayload) must stay within CMD_PAYLOAD_BYTES.
    std::vector<uint8_t> wire(sizeof(SetProgramPayload));
    memcpy(wire.data(), &p, sizeof(p));
    SetProgramPayload q{};
    memcpy(&q, wire.data(), sizeof(q));
    bool wire_ok = sizeof(SetProgramPayload) <= CMD_PAYLOAD_BYTES &&
                   memcmp(&p, &q, sizeof(SetProgramPayload)) == 0;
    for (int s = 0; wire_ok && s < (int)p.n_sections; s++)
        wire_ok = wire_ok && q.sections[s].n_steps == p.sections[s].n_steps;
    report("A2c full-payload memcpy round-trips within CMD_PAYLOAD_BYTES", wire_ok);
}

// A2b — per-step layer_delta folds a multi-layer cadence group into ONE REPEAT body.
// Qwen 3 GDN : 1 FA -> 8-step body [mixer,mlp,mixer,mlp,mixer,mlp,mixer,mlp] with
// layer_delta {0,0,1,1,2,2,3,3}, count 16, stride 4 -> 128 steps with layer_idx
// 0..63 (each appearing twice, mixer + MLP), then a flat terminal tail. Direction 1
// (issue #111): distinct, monotonically-increasing layer_idx per transformer layer.
static void test_unroll_delta() {
    Step body[8] = {};
    for (int i = 0; i < 8; i++) {
        body[i].node_kind   = (i & 1) ? sop_test_node::TestB : sop_test_node::TestA;
        body[i].layer_delta = (uint8_t)(i / 2);   // {0,0,1,1,2,2,3,3}
        body[i].next_pc     = 0;                   // placeholder; REPEAT unroll owns fallthrough
    }
    Step tail[1] = {};
    tail[0].node_kind = sop_test_node::Legacy; tail[0].flags = STEP_FLAG_TERMINAL; tail[0].next_pc = 128;

    SetProgramPayload folded{};
    folded.entry_pc = 0; folded.n_sections = 2;
    folded.sections[0].tag = SECTION_REPEAT; folded.sections[0].n_steps = 8;
    folded.sections[0].base_layer = 0; folded.sections[0].layer_stride = 4; folded.sections[0].count = 16;
    for (int i = 0; i < 8; i++) folded.sections[0].steps[i] = body[i];
    folded.sections[1].tag = SECTION_FLAT; folded.sections[1].n_steps = 1; folded.sections[1].count = 1;
    folded.sections[1].steps[0] = tail[0];

    ProgramUnroll u;
    bool ok = ValidateAndUnrollProgram(folded, u) == HostCommandResult::Ok && u.n_steps == 129;

    // expected explicit: layer_idx = group*4 + j/2 for body step j of group r; then terminal.
    for (uint32_t r = 0u; ok && r < 16u; r++) {
        for (uint32_t j = 0u; j < 8u; j++) {
            ok = ok && u.staging[r * 8u + j].layer_idx == (r * 4u + j / 2u);
        }
    }
    ok = ok && u.staging[128].node_kind == sop_test_node::Legacy &&
               (u.staging[128].flags & STEP_FLAG_TERMINAL);
    for (uint32_t i = 1u; ok && i < 128u; i++) {
        ok = ok && u.staging[i].layer_idx >= u.staging[i - 1].layer_idx;
    }
    report("A2b mixed-cadence delta unroll == explicit (layer 0..63)", ok);
}

// A3 — payload/builder ABI.
static void test_abi() {
    bool ok = (sizeof(Step) == 12) && (sizeof(SetProgramPayload) <= CMD_PAYLOAD_BYTES) &&
              (sizeof(ProgramSection) == 12 + (int)MAX_SECTION_STEPS * 12);
    report("A3 sizeof(Step)==12 & payload fits CMD_PAYLOAD_BYTES", ok);

    // builder round-trip: build the same program two ways, compare bytes.
    SetProgramPayload a = make_valid_program();
    tapid::PipelineBuilder bld;
    Step steps[4] = {};
    steps[0].node_kind = sop_test_node::TestA; steps[0].layer_idx = 0; steps[0].next_pc = 1;
    steps[1].node_kind = sop_test_node::TestA; steps[1].layer_idx = 1; steps[1].next_pc = 2;
    steps[2].node_kind = sop_test_node::TestB; steps[2].layer_idx = 2; steps[2].next_pc = 3;
    steps[3].node_kind = sop_test_node::Legacy;
    steps[3].flags = STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META; steps[3].next_pc = 3;
    bld.set_entry_pc(0).add_flat_tail(steps, 4);
    SetProgramPayload b = bld.build();
    report("A3 builder round-trip byte-identical",
           memcmp(&a, &b, sizeof(SetProgramPayload)) == 0);
}

// A4 — seqlock odd/even protocol (host simulation of the writer/reader contract).
static void test_seqlock() {
    uint32_t version = 0;                  // even = stable
    // writer: bump to odd, "write", bump to even
    auto writer_begin = [&]{ if (version & 1u) version++; version += 1; };  // → odd
    auto writer_end   = [&]{ version += 1; };                               // → even
    // reader sees odd during the write window, even after.
    writer_begin();
    bool odd_during = (version & 1u) != 0u;
    writer_end();
    bool even_after = (version & 1u) == 0u;
    // a torn read (v1 != v2) must be rejected: simulate v1 even, write, v2 even+2 → v1 != v2.
    uint32_t v1 = 0; writer_begin(); writer_end(); uint32_t v2 = version;
    bool torn_rejected = (v1 != v2);
    report("A4 seqlock odd-during / even-after / torn-rejected",
           odd_during && even_after && torn_rejected);
}

// A5 — idle-poll backoff arithmetic (issue #130, auxiliary.cuh PollBackoffNext).
//
// The four properties the worker poll loop depends on:
//   ramp     — consecutive empty polls multiply by NANOSLEEP_POLL_GROWTH
//   clamp    — the ramp saturates at max_ns and never exceeds it
//   disable  — max_ns <= base_ns pins the delay at base_ns (the A/B control)
//   overflow — a multiply that wraps uint32 must clamp to max_ns, never to the small
//              wrapped value; a silent wrap would turn a 256 us ceiling into a ~ns spin
//              and quietly restore the traffic this change removes.
static void test_poll_backoff() {
    const uint32_t base = NANOSLEEP_POLL_DELAY_NS;   // 64
    const uint32_t cap  = NANOSLEEP_POLL_MAX_NS;     // 1 ms saturating ceiling
    const uint32_t g    = NANOSLEEP_POLL_GROWTH;     // 4

    // ramp: base -> base*g -> base*g*g ... until it saturates at the ceiling.
    uint32_t d = base;
    int steps = 0;
    bool ramp_ok = true;
    while (d < cap && steps < 64) {
        const uint32_t prev = d;
        d = PollBackoffNext(d, base, cap, g);
        steps++;
        const uint32_t want = (prev * g > cap) ? cap : prev * g;
        if (d != want) { ramp_ok = false; break; }
    }
    report("A5 backoff ramps 64 ns -> 1 ms in 7 idle rounds",
           ramp_ok && d == cap && steps == 7);

    // SATURATION is the #134 requirement: at the ceiling every further idle round returns
    // the ceiling, forever. A ceiling that kept growing (or wrapped) would break the
    // bounded-latency argument JobPromoter's per-thread backoff rests on.
    bool sat_ok = true;
    uint32_t sd = cap;
    for (int i = 0; i < 32; i++) {
        sd = PollBackoffNext(sd, base, cap, g);
        if (sd != cap) { sat_ok = false; break; }
    }
    report("A5 backoff SATURATES at 1 ms over 32 further idle rounds", sat_ok);

    // a value just under the ceiling clamps up to it rather than overshooting
    report("A5 backoff clamps a sub-ceiling step up to max_ns",
           PollBackoffNext(cap / 2u, base, cap, g) == cap);

    // disable: ceiling at or below the base delay pins every step at base.
    const bool disable_ok = PollBackoffNext(base, base, base, g) == base &&
                            PollBackoffNext(cap,  base, base, g) == base &&
                            PollBackoffNext(base, base, base / 2u, g) == base &&
                            PollBackoffNext(base, base, cap, 1u) == base;
    report("A5 backoff disabled when max_ns <= base_ns (A/B control)", disable_ok);

    // overflow: current_ns * growth wraps uint32 — must yield max_ns, not the wrap.
    const uint32_t huge = 0x40000000u;               // *4 wraps to 0
    const bool overflow_ok =
        PollBackoffNext(huge, base, 0xFFFFFFFFu, 4u) == 0xFFFFFFFFu &&
        PollBackoffNext(0xC0000000u, base, 0xFFFFFFFFu, 4u) == 0xFFFFFFFFu;
    report("A5 backoff multiply overflow clamps to max_ns", overflow_ok);

    // below-base input (a stale or zeroed register) snaps back to base.
    report("A5 backoff floors a sub-base delay at base_ns",
           PollBackoffNext(0u, base, cap, g) == base &&
           PollBackoffNext(base - 1u, base, cap, g) == base);
}

// ====================================================================
// Gate B — device integration harness (IMPLEMENT_step2 §Test Gate B1–B8).
// ====================================================================
#ifdef TAPID_TEST_PIPELINE_TRACE

// 4-step transition program: TestA(L0) → TestA(L1) → TestB(L2) → Legacy TERMINAL|META.
// Dummy single-op MatSum per step ⇒ out = in + n_steps * expert_value (oracle, DESIGN §"Test Gate").
static SetProgramPayload make_program_4step() {
    Step steps[4] = {};
    steps[0].node_kind = sop_test_node::TestA; steps[0].layer_idx = 0; steps[0].next_pc = 1;
    steps[1].node_kind = sop_test_node::TestA; steps[1].layer_idx = 1; steps[1].next_pc = 2;
    steps[2].node_kind = sop_test_node::TestB; steps[2].layer_idx = 2; steps[2].next_pc = 3;
    steps[3].node_kind = sop_test_node::Legacy;
    steps[3].flags = STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META; steps[3].next_pc = 3;
    tapid::PipelineBuilder bld;
    bld.set_entry_pc(0).add_flat_tail(steps, 4);
    return bld.build();
}

static SetProgramPayload make_program_2step() {
    Step steps[2] = {};
    steps[0].node_kind = sop_test_node::TestA; steps[0].layer_idx = 0; steps[0].next_pc = 1;
    steps[1].node_kind = sop_test_node::Legacy;
    steps[1].flags = STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META; steps[1].next_pc = 1;
    tapid::PipelineBuilder bld;
    bld.set_entry_pc(0).add_flat_tail(steps, 2);
    return bld.build();
}

static constexpr uint32_t kExpertHint   = 1u;     // expert 1 → matrix value = 1.0f (CreateExperts)
static constexpr float    kExpertValue  = 1.0f;
static const size_t       kNElems       = N_TOKEN_BUFFER * EXPERT_DIM_0;

// Submit one batch and check every fetched element against `expected`.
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

// Read the trace of the (single) device that executed work this section.
static uint32_t read_active_trace(HostScheduler& s, std::vector<IssueTraceRecord>& out,
                                  int* active_dev = nullptr) {
    out.assign(N_TRACE, IssueTraceRecord{});
    for (int d = 0; d < (int)MAX_DEVICES; d++) {
        uint32_t n = s.ReadAgentTrace(d, out.data(), N_TRACE);
        if (n > 0) {
            out.resize(n);
            if (active_dev) *active_dev = d;
            return n;
        }
    }
    out.clear();
    return 0;
}

static void reset_traces(HostScheduler& s) {
    for (int d = 0; d < (int)MAX_DEVICES; d++) s.ResetAgentTrace(d);
}

template <typename Pred>
static std::vector<IssueTraceRecord> filter_trace(const std::vector<IssueTraceRecord>& tr, Pred p) {
    std::vector<IssueTraceRecord> out;
    for (const auto& r : tr) if (p(r)) out.push_back(r);
    return out;
}

// Poll an HBM-readback condition with a deadline (SBW release trails the result publish).
template <typename Fn>
static bool poll_until(Fn fn, int timeout_ms = 10000) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        if (fn()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return fn();
}

static bool budget_quiesced(HostScheduler& s, int dev) {
    return poll_until([&] { return s.ReadAgentWorkPoolFree(dev) == (uint32_t)N_WORK_SLABS; });
}

static bool slabs_all_cleaned(HostScheduler& s, int dev) {
    return poll_until([&] {
        for (uint32_t i = 0; i < (uint32_t)N_WORK_SLABS; i++) {
            if (s.ReadAgentWorkStatus(dev, i) != B_CLEANED) return false;
        }
        return true;
    });
}

// B5 — block-conflict freedom: replay Issue claims in round order; a work-pool sink must not
// be claimed as a sink again while still "filling" (until it reappears as a source, or the
// batch's terminal BudgetRelease returns everything).
static bool check_block_conflict(const std::vector<IssueTraceRecord>& tr) {
    bool filling[64] = {};
    for (const auto& r : tr) {
        if (r.event == TraceEvent::BudgetRelease) {
            for (auto& f : filling) f = false;   // terminal/error released the bound set
            continue;
        }
        if (r.event != TraceEvent::Issue) continue;
        if (r.source_pool == (uint8_t)POOL_WORK && r.source_dblock < 64u) {
            filling[r.source_dblock] = false;    // consumed as a source → no longer a live sink
        }
        if (r.sink_pool == (uint8_t)POOL_WORK && r.sink_dblock < 64u) {
            if (filling[r.sink_dblock]) return false;   // double-claimed while B_FILLING
            filling[r.sink_dblock] = true;
        }
    }
    return true;
}

static void gate_b(HostScheduler& scheduler) {
    // ---- B6a. Empty submit refused. Core installs no default recipe, so before any
    //      set_program / set_pipeline a submit is refused outright (nothing queued) —
    //      it used to park at pc = INVALID_PC where nothing would ever issue it. ----
    {
        std::vector<float> in(kNElems, TEST_INPUT_VALUE);
        const bool had_plan = scheduler.HasExecutionPlan();
        const TensorShapeStatus st = scheduler.SubmitToken(
            0xB6A0u, in.data(), in.size(), (uint32_t)N_TOKEN_BUFFER,
            (uint32_t)EXPERT_DIM_0, kExpertHint);
        report("B6a submit before any program/pipeline is refused (NoExecutionPlan)",
               !had_plan && st == TensorShapeStatus::NoExecutionPlan);
    }

    // ---- B6. Non-program regression: the client installs the one-stage MatrixSum
    //      pipeline (formerly core's default descriptor) and runs it. Must run BEFORE
    //      any set_program: precedence is program-first. ----
    {
        StageDirective matrix_sum{};
        matrix_sum.func = common_op::MatrixSum;
        matrix_sum.shape = StageShape::Uniform;
        matrix_sum.dep = StageDependency::TileLocal;
        matrix_sum.params.gemm = {0u, 0u, 0u, 1u};   // preserve the admitted rectangle
        const HostCommandResult r =
            scheduler.set_pipeline({matrix_sum}, std::chrono::milliseconds(10000));
        report("B6 set_pipeline(MatrixSum) acked by every device; submit now admitted",
               r == HostCommandResult::Ok && scheduler.HasExecutionPlan());
    }
    report("B6 pipeline single-op regression (out == in + expert)",
           run_batch(scheduler, 0xB600u, TEST_INPUT_VALUE + kExpertValue));

    // ---- B3a. Program install: all-device ack + header readback. ----
    {
        HostCommandResult r = scheduler.set_program(make_program_4step(),
                                                    std::chrono::milliseconds(10000));
        bool ok = (r == HostCommandResult::Ok);
        for (int d = 0; ok && d < (int)MAX_DEVICES; d++) {
            uint32_t ver = 1u, entry = 123u, n = 0u;
            scheduler.ReadAgentProgramMeta(d, &ver, &entry, &n);
            ok = ok && ((ver & 1u) == 0u) && ver > 0u && entry == 0u && n == 4u;
        }
        report("B3 install: Ok + even version + entry/n_steps on every device", ok);
    }

    // ---- B1/B2/B8. One traced batch through the 4-step program. ----
    reset_traces(scheduler);
    int dev = 0;
    {
        bool val_ok = run_batch(scheduler, 0xB100u, TEST_INPUT_VALUE + 4.0f * kExpertValue);
        report("B1 4-step transition: out == in + 4*expert", val_ok);

        std::vector<IssueTraceRecord> tr;
        read_active_trace(scheduler, tr, &dev);
        auto issues = filter_trace(tr, [](const IssueTraceRecord& r){ return r.event == TraceEvent::Issue; });
        auto admits = filter_trace(tr, [](const IssueTraceRecord& r){ return r.event == TraceEvent::BudgetAdmit; });
        auto claims = filter_trace(tr, [](const IssueTraceRecord& r){ return r.event == TraceEvent::ReservedSetClaim; });
        auto drops  = filter_trace(tr, [](const IssueTraceRecord& r){ return r.event == TraceEvent::ReservedSetDrop; });
        auto shrinks= filter_trace(tr, [](const IssueTraceRecord& r){ return r.event == TraceEvent::BudgetShrink; });
        auto rels   = filter_trace(tr, [](const IssueTraceRecord& r){ return r.event == TraceEvent::BudgetRelease; });

        bool adv_ok = issues.size() == 4;
        for (size_t i = 0; adv_ok && i < 4; i++) {
            adv_ok = issues[i].pc == (uint32_t)i &&
                     issues[i].pc_out == (uint32_t)(i < 3 ? i + 1 : 3) &&
                     issues[i].batch_id == 0xB100u;
        }
        report("B1 issue trace: pc 0→1→2→3, pc_out stamps, TERMINAL not re-queued", adv_ok);

        bool pool_ok = issues.size() == 4 &&
                       issues[0].source_pool == (uint8_t)POOL_TERMINAL &&
                       issues[0].sink_pool == (uint8_t)POOL_WORK &&
                       issues[1].sink_pool == (uint8_t)POOL_WORK &&
                       issues[2].sink_pool == (uint8_t)POOL_WORK &&
                       issues[3].sink_pool == (uint8_t)POOL_TERMINAL &&
                       issues[3].source_pool == (uint8_t)POOL_WORK;
        report("B2 meta-pool: current-step TERMINAL_META → terminal sink, else work sink", pool_ok);

        bool admit_ok = admits.size() == 1 && admits[0].reserve_peak == 2u &&
                        admits[0].free_before == (uint32_t)N_WORK_SLABS &&
                        admits[0].free_after == (uint32_t)N_WORK_SLABS - 2u &&
                        claims.size() == 1 && claims[0].reserved_n == 2u;
        report("B4 entry admit: one BudgetAdmit charges reserve_peak, ledger bound n=2", admit_ok);

        bool drop_ok = drops.size() == 1 && shrinks.size() == 1 && rels.size() == 1 &&
                       drops[0].round < shrinks[0].round &&
                       shrinks[0].round < rels[0].round &&
                       shrinks[0].free_after == shrinks[0].free_before + 1u &&
                       rels[0].reserve_peak == 1u &&
                       issues.size() == 4 && drops[0].round < issues[3].round;
        report("B8 suffix-drop: terminal-entry shrink marks B_DROPPED, SBW finalizes, budget balances", drop_ok);

        report("B8 budget restored to N_WORK_SLABS", budget_quiesced(scheduler, dev));
        report("B8 all work slabs finalized B_CLEANED", slabs_all_cleaned(scheduler, dev));
    }

    // ---- B4-T. Two batches, Mode T (throughput). ----
    reset_traces(scheduler);
    {
        std::vector<float> in(kNElems, TEST_INPUT_VALUE);
        scheduler.SubmitToken(0xB4A0u, in.data(), in.size(),
                              (uint32_t)N_TOKEN_BUFFER, (uint32_t)EXPERT_DIM_0,
                              kExpertHint);
        scheduler.SubmitToken(0xB4A1u, in.data(), in.size(),
                              (uint32_t)N_TOKEN_BUFFER, (uint32_t)EXPERT_DIM_0,
                              kExpertHint);
        TensorResult r0 = scheduler.FetchResult(0xB4A0u, std::chrono::milliseconds(180000));
        TensorResult r1 = scheduler.FetchResult(0xB4A1u, std::chrono::milliseconds(180000));
        bool vals_ok = r0.size() == kNElems && r1.size() == kNElems;
        for (size_t i = 0; vals_ok && i < kNElems; i++) {
            vals_ok = std::fabs(r0[i] - 5.0f) < FLOAT_CMP_EPSILON &&
                      std::fabs(r1[i] - 5.0f) < FLOAT_CMP_EPSILON;
        }
        report("B4-T two batches complete with correct values", vals_ok);

        std::vector<IssueTraceRecord> tr;
        read_active_trace(scheduler, tr);
        auto issues = filter_trace(tr, [](const IssueTraceRecord& r){ return r.event == TraceEvent::Issue; });
        auto admits = filter_trace(tr, [](const IssueTraceRecord& r){ return r.event == TraceEvent::BudgetAdmit; });
        auto rels   = filter_trace(tr, [](const IssueTraceRecord& r){ return r.event == TraceEvent::BudgetRelease; });
        auto shrinks= filter_trace(tr, [](const IssueTraceRecord& r){ return r.event == TraceEvent::BudgetShrink; });
        bool budget_ok = issues.size() == 8 && admits.size() == 2 &&
                         rels.size() == 2 && shrinks.size() == 2;
        for (size_t i = 0; budget_ok && i < admits.size(); i++) {
            budget_ok = admits[i].free_before >= 2u &&
                        admits[i].free_after == admits[i].free_before - 2u;
        }
        report("B4-T budget/ledger: mid-pipeline issues emit NO extra admit; 2 admits/2 releases", budget_ok);
        report("B4-T budget restored", budget_quiesced(scheduler, dev));
        report("B5 block-conflict freedom (claim replay over the trace)", check_block_conflict(tr));
    }

    // ---- B4-L. Two batches, Mode L (traced single-batch follow). ----
    {
        bool mode_ok = scheduler.update_config(ConfigField::SchedMode, 1u,
                                               std::chrono::milliseconds(5000)) == HostCommandResult::Ok;
        report("B4-L update_config(SchedMode=L) accepted", mode_ok);
        reset_traces(scheduler);

        std::vector<float> in(kNElems, TEST_INPUT_VALUE);
        scheduler.SubmitToken(0xB4B0u, in.data(), in.size(),
                              (uint32_t)N_TOKEN_BUFFER, (uint32_t)EXPERT_DIM_0,
                              kExpertHint);
        scheduler.SubmitToken(0xB4B1u, in.data(), in.size(),
                              (uint32_t)N_TOKEN_BUFFER, (uint32_t)EXPERT_DIM_0,
                              kExpertHint);
        TensorResult r0 = scheduler.FetchResult(0xB4B0u, std::chrono::milliseconds(180000));
        TensorResult r1 = scheduler.FetchResult(0xB4B1u, std::chrono::milliseconds(180000));
        bool vals_ok = r0.size() == kNElems && r1.size() == kNElems;
        report("B4-L two batches complete under Mode L", vals_ok);

        std::vector<IssueTraceRecord> tr;
        read_active_trace(scheduler, tr);
        auto issues = filter_trace(tr, [](const IssueTraceRecord& r){ return r.event == TraceEvent::Issue; });
        auto admits = filter_trace(tr, [](const IssueTraceRecord& r){ return r.event == TraceEvent::BudgetAdmit; });
        // The first admitted batch must run 0→terminal with NO interleaved issue from the
        // second batch, and the second admit must come after the first batch's last issue.
        bool l_ok = issues.size() == 8 && admits.size() == 2;
        if (l_ok) {
            uint32_t first_batch = admits[0].batch_id;
            for (size_t i = 0; i < 4; i++) {
                l_ok = l_ok && issues[i].batch_id == first_batch;
            }
            l_ok = l_ok && admits[1].round > issues[3].round &&
                   issues[4].batch_id != first_batch;
        }
        report("B4-L trace: one batch to terminal before the second admits (no interleave)", l_ok);

        bool restore_ok = scheduler.update_config(ConfigField::SchedMode, 0u,
                                                  std::chrono::milliseconds(5000)) == HostCommandResult::Ok;
        report("B4-L SchedMode restored to T", restore_ok);
    }

    // ---- B7. Release-before-cleaner + reuse stress: back-to-back batches over the same
    //      3-slab pool. Value correctness across reuse proves no released program-path slab is
    //      zeroed/corrupted after release; the leak check proves the full-ReservedSet walk. ----
    reset_traces(scheduler);
    {
        bool ok = true;
        for (int i = 0; ok && i < 6; i++) {
            ok = run_batch(scheduler, 0xB700u + (uint64_t)i, TEST_INPUT_VALUE + 4.0f * kExpertValue);
            ok = ok && budget_quiesced(scheduler, dev);
        }
        report("B7 6-batch reuse stress: values correct, budget restored after every batch", ok);
        report("B7 no B_INUSE leak: all work slabs B_CLEANED after drain", slabs_all_cleaned(scheduler, dev));
        std::vector<IssueTraceRecord> tr;
        read_active_trace(scheduler, tr);
        auto shrinks = filter_trace(tr, [](const IssueTraceRecord& r){ return r.event == TraceEvent::BudgetShrink; });
        report("B8 drop path exercised on every batch (6 shrinks)", shrinks.size() == 6);
    }

    // ---- B3b. Live re-install under running daemons (seqlock writer path). ----
    {
        uint32_t ver_before = 0u;
        scheduler.ReadAgentProgramMeta(0, &ver_before, nullptr, nullptr);
        HostCommandResult r = scheduler.set_program(make_program_2step(),
                                                    std::chrono::milliseconds(10000));
        uint32_t ver_after = 0u, n_after = 0u;
        scheduler.ReadAgentProgramMeta(0, &ver_after, nullptr, &n_after);
        bool ok = (r == HostCommandResult::Ok) && ((ver_after & 1u) == 0u) &&
                  ver_after == ver_before + 2u && n_after == 2u;
        report("B3 re-install: quiesced swap, version += 2, even publish", ok);
        report("B3 post-swap batch runs the NEW program (out == in + 2*expert)",
               run_batch(scheduler, 0xB301u, TEST_INPUT_VALUE + 2.0f * kExpertValue));
    }
}
#endif  // TAPID_TEST_PIPELINE_TRACE

int main(int argc, char** argv) {
    printf("=== Phase 5a Step 2 — Pipeline gate ===\n");
    printf("-- Gate A (host, no GPU) --\n");
    test_validation();
    test_unroll();
    test_unroll_delta();
    test_full_moe_program();
    test_abi();
    test_seqlock();
    test_poll_backoff();

    printf("-- Gate B (device) --\n");
    int ndev = 0;
    cudaError_t e = cudaGetDeviceCount(&ndev);
    if (e != cudaSuccess || ndev < (int)MAX_DEVICES) {
        printf("  [SKIP] Gate B requires %d CUDA devices (found %d) — run on L20X-4.\n",
               (int)MAX_DEVICES, ndev);
    } else {
#ifdef TAPID_TEST_PIPELINE_TRACE
        int gpu_ids[MAX_DEVICES];
        for (int i = 0; i < (int)MAX_DEVICES; i++) {
            gpu_ids[i] = (argc > i + 1) ? std::atoi(argv[i + 1]) : i;
        }
        HostScheduler scheduler;
        if (!scheduler.Initialize(gpu_ids, (uint32_t)MAX_DEVICES, /*synthetic_experts=*/true)) {
            report("B0 HostScheduler::Initialize", false);
        } else {
            scheduler.LaunchAll();
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            gate_b(scheduler);
            scheduler.Shutdown();
        }
#else
        printf("  [SKIP] built without TAPID_TEST_PIPELINE_TRACE — use `make pipeline-test`.\n");
#endif
    }

    printf("=== pipeline gate: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
