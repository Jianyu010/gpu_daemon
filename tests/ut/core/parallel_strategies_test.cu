// parallel_strategies_test.cu — GPU-free checks of the issue #187 policy module:
// LowerProgramInPlace (logical -> physical), ValidatePlan, FanoutMaskFor.
// Builds with the registry TU only; no kernel is launched.

#include <cstdio>
#include <cstring>

#include "tapid/sop.cuh"
#include "core/shared/parallel_strategies.cuh"

using namespace tapid::ps;

namespace {

int g_pass = 0;
int g_fail = 0;

void Check(const char* name, bool ok)
{
    if (ok) { g_pass++; } else { g_fail++; printf("[FAIL] %s\n", name); }
}

// Logical kinds and their TP2 variants (ids from the #187 test range 70-79).
constexpr BlockClass kA  = (BlockClass)70;
constexpr BlockClass kB  = (BlockClass)71;
constexpr BlockClass kT  = (BlockClass)72;
constexpr BlockClass kA2 = (BlockClass)73;
constexpr BlockClass kB2 = (BlockClass)74;
constexpr BlockClass kT2 = (BlockClass)75;
constexpr BlockClass kA4 = (BlockClass)77;
constexpr BlockClass kT4 = (BlockClass)79;

Step MakeStep(BlockClass kind, uint16_t layer, uint32_t next, uint8_t flags)
{
    Step s{};
    s.node_kind = kind;
    s.layer_idx = layer;
    s.next_pc = next;
    s.flags = flags;
    return s;
}

// Straight-line program: next_pc = i+1, last step terminal self-loop.
uint32_t Build(Step* st, const BlockClass* kinds, const uint16_t* layers,
               const uint8_t* marks, uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++) {
        const bool last = i + 1u == n;
        st[i] = MakeStep(kinds[i], layers[i], last ? i : i + 1u,
                         (uint8_t)(marks[i] | (last ? STEP_FLAG_TERMINAL : 0u)));
    }
    return n;
}

ParallelPlan Tp2()
{
    ParallelPlan p = MakeDefaultPlan();
    p.tp_degree = 2u;
    p.tp_group = 0x3u;
    return p;
}

ParallelPlan Tp4()
{
    ParallelPlan p = MakeDefaultPlan();
    p.tp_degree = 4u;
    p.tp_group = 0xFu;
    return p;
}

void TestIdentity()
{
    Step st[8];
    const BlockClass k[3] = {kA, kB, kT};
    const uint16_t l[3] = {0, 0, 1};
    const uint8_t m[3] = {0, 0, 0};
    Build(st, k, l, m, 3u);
    Step before[8];
    memcpy(before, st, sizeof(st));
    uint32_t entry = 0u;
    const uint32_t n = LowerProgramInPlace(MakeDefaultPlan(), st, 3u, 8u, &entry);
    Check("identity: length unchanged", n == 3u);
    Check("identity: bytes untouched (G1.0 path)", memcmp(before, st, 3u * sizeof(Step)) == 0);
    Check("identity: entry unchanged", entry == 0u);
}

void TestMarksWithoutTp()
{
    Step st[8];
    const BlockClass k[3] = {kA, kB, kT};
    const uint16_t l[3] = {0, 0, 1};
    const uint8_t m[3] = {STEP_FLAG_TP_PARTIAL, STEP_FLAG_TP_PARTIAL, 0};
    Build(st, k, l, m, 3u);
    const uint32_t n = LowerProgramInPlace(MakeDefaultPlan(), st, 3u, 8u, nullptr);
    Check("tp1+marks: nothing inserted", n == 3u);
    Check("tp1+marks: marks cleared",
          (st[0].flags & STEP_FLAG_TP_PARTIAL) == 0u && (st[1].flags & STEP_FLAG_TP_PARTIAL) == 0u);
    Check("tp1+marks: kinds unchanged", st[0].node_kind == kA && st[2].node_kind == kT);
}

void TestTp2()
{
    Step st[16];
    const BlockClass k[4] = {kA, kB, kA, kT};
    const uint16_t l[4] = {0, 0, 1, 1};
    const uint8_t m[4] = {STEP_FLAG_TP_PARTIAL, STEP_FLAG_TP_PARTIAL, STEP_FLAG_TP_PARTIAL, 0};
    Build(st, k, l, m, 4u);
    uint32_t entry = 0u;
    const uint32_t n = LowerProgramInPlace(Tp2(), st, 4u, 16u, &entry);
    const BlockClass want[10] = {kA2, kCoreTpBcastKind, kCoreTpSumKind,
                                 kB2, kCoreTpBcastKind, kCoreTpSumKind,
                                 kA2, kCoreTpBcastKind, kCoreTpSumKind, kT};
    bool kinds_ok = n == 10u;
    for (uint32_t i = 0u; kinds_ok && i < 10u; i++) kinds_ok = st[i].node_kind == want[i];
    Check("tp2: variants and communication apply only to partial steps", kinds_ok);
    bool pc_ok = true;
    for (uint32_t i = 0u; i + 1u < n; i++) pc_ok = pc_ok && st[i].next_pc == i + 1u;
    Check("tp2: straight fallthrough", pc_ok);
    Check("tp2: terminal self-loop on last", n == 10u && st[9].next_pc == 9u &&
          (st[9].flags & STEP_FLAG_TERMINAL) != 0u);
    Check("tp2: no stray terminal flags",
          (st[0].flags & STEP_FLAG_TERMINAL) == 0u && (st[2].flags & STEP_FLAG_TERMINAL) == 0u);
    Check("tp2: marks cleared", (st[0].flags & STEP_FLAG_TP_PARTIAL) == 0u);
    Check("tp2: comm steps carry their layer", st[4].layer_idx == 0u && st[7].layer_idx == 1u);
    Check("tp2: entry stays 0", entry == 0u);
}

void TestTp2ReplicatedStep()
{
    constexpr BlockClass kReplicated = (BlockClass)76;  // deliberately has no TP2 variant
    Step st[8];
    const BlockClass k[2] = {kA, kReplicated};
    const uint16_t l[2] = {0u, 63u};
    const uint8_t m[2] = {STEP_FLAG_TP_PARTIAL, 0u};
    Build(st, k, l, m, 2u);
    const uint32_t n = LowerProgramInPlace(Tp2(), st, 2u, 8u, nullptr);
    Check("tp2: unmarked replicated op needs no TP variant",
          n == 4u && st[0].node_kind == kA2 &&
              st[1].node_kind == kCoreTpBcastKind &&
              st[2].node_kind == kCoreTpSumKind &&
              st[3].node_kind == kReplicated &&
              (st[3].flags & STEP_FLAG_TERMINAL) != 0u);
}

void TestTp2MissingVariant()
{
    Step st[16];
    const BlockClass k[2] = {kA, (BlockClass)76};   // 76 has no TP2 variant
    const uint16_t l[2] = {0, 0};
    const uint8_t m[2] = {STEP_FLAG_TP_PARTIAL, STEP_FLAG_TP_PARTIAL};
    Build(st, k, l, m, 2u);
    Check("tp2: missing variant is a load error",
          LowerProgramInPlace(Tp2(), st, 2u, 16u, nullptr) == 0u);
}

void TestTp4()
{
    Step st[16];
    const BlockClass k[2] = {kA, kT};
    const uint16_t l[2] = {0u, 1u};
    const uint8_t m[2] = {STEP_FLAG_TP_PARTIAL, STEP_FLAG_TP_PARTIAL};
    Build(st, k, l, m, 2u);
    const uint32_t n = LowerProgramInPlace(Tp4(), st, 2u, 16u, nullptr);
    const BlockClass want[6] = {kA4, kCoreTpBcastKind, kCoreTpSumKind,
                                kT4, kCoreTpBcastKind, kCoreTpSumKind};
    bool kinds_ok = n == 6u;
    for (uint32_t i = 0u; kinds_ok && i < 6u; i++)
        kinds_ok = st[i].node_kind == want[i];
    Check("tp4: variants and communication lower in source order", kinds_ok);
    Check("tp4: terminal flag stays on the final reduce",
          n == 6u && st[5].next_pc == 5u &&
              (st[5].flags & STEP_FLAG_TERMINAL) != 0u);
}

void TestPp2()
{
    ParallelPlan p = MakeDefaultPlan();
    p.pp_stages = 2u;
    p.pp_group = 0x3u;
    p.pp_split[0] = 2u;
    Step st[16];
    const BlockClass k[8] = {kA, kB, kA, kB, kA, kB, kA, kT};
    const uint16_t l[8] = {0, 0, 1, 1, 2, 2, 3, 3};
    const uint8_t m[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    Build(st, k, l, m, 8u);
    const uint32_t n = LowerProgramInPlace(p, st, 8u, 16u, nullptr);
    Check("pp2: exactly one route inserted", n == 9u);
    Check("pp2: route precedes the FIRST step of the split layer",
          n == 9u && st[4].node_kind == kCorePpRouteKind && st[4].layer_idx == 2u &&
          st[5].node_kind == kA && st[6].node_kind == kB && st[5].layer_idx == 2u);
    Check("pp2: route mask names stage-1 device",
          FanoutMaskFor(p, kCorePpRouteKind, 2u, kFanoutMaskFromPlan) == 0x2u);
}

void TestEpLowering()
{
    ParallelPlan p = MakeDefaultPlan();
    p.ep_group = 0xCu;
    p.mixer_group = 0x3u;
    p.residual_owner = 0u;
    Step st[8];
    const BlockClass kinds[2] = {kA, kB};
    const uint16_t layers[2] = {7u, 7u};
    const uint8_t marks[2] = {STEP_FLAG_EP_DISPATCH, STEP_FLAG_EP_RETURN};
    Build(st, kinds, layers, marks, 2u);
    uint32_t entry = 0u;
    const uint32_t n = LowerProgramInPlace(p, st, 2u, 8u, &entry);
    const BlockClass want[5] = {
        kA, tapid::ep::kCoreEpDispatchKind, kB,
        tapid::ep::kCoreEpReturnKind, tapid::ep::kCoreEpCombineKind};
    bool kinds_ok = n == 5u;
    for (uint32_t i = 0u; kinds_ok && i < 5u; ++i)
        kinds_ok = st[i].node_kind == want[i];
    Check("ep: dispatch follows router and return/combine follow expert", kinds_ok);
    bool pc_ok = n == 5u && st[4].next_pc == 4u &&
        (st[4].flags & STEP_FLAG_TERMINAL) != 0u;
    for (uint32_t i = 0u; pc_ok && i + 1u < n; ++i)
        pc_ok = st[i].next_pc == i + 1u &&
            (st[i].flags & (STEP_FLAG_EP_DISPATCH | STEP_FLAG_EP_RETURN |
                            STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META)) == 0u;
    Check("ep: fallthrough, marks cleared, and terminal moves to combine", pc_ok);
    Check("ep: entry remap", entry == 0u);
    Check("ep mask: dispatch reaches experts and mixers",
          FanoutMaskFor(p, tapid::ep::kCoreEpDispatchKind, 7u,
                        kFanoutMaskFromPlan) == 0xFu);
    Check("ep mask: return reaches mixer group",
          FanoutMaskFor(p, tapid::ep::kCoreEpReturnKind, 7u,
                        kFanoutMaskFromPlan) == 0x3u);

    Step mixed[4];
    const uint8_t mixed_marks[2] = {
        (uint8_t)(STEP_FLAG_TP_PARTIAL | STEP_FLAG_EP_DISPATCH), 0u};
    Build(mixed, kinds, layers, mixed_marks, 2u);
    Check("ep: combined TP and EP mark rejected until placement is specified",
          LowerProgramInPlace(Tp2(), mixed, 2u, 4u, nullptr) == 0u);
}

void TestEpMoeCadence()
{
    // Full 48-layer MoE cadence (issue #188 program-v2): each 4-layer group lowers
    // 12 LOGICAL steps (mixer, router[EP_DISPATCH], expert[EP_RETURN] x 4) to
    // 24 PHYSICAL steps (mixer, router, core_ep_dispatch, expert, core_ep_return,
    // core_ep_combine x 4). 12 groups -> 288 + final-norm = 289 physical steps,
    // within MAX_PROGRAM_STEPS (512) and the device graph envelope
    // (kDeviceGraphNodeCap == MAX_PROGRAM_STEPS; group cap = that x kMaxStagesPerNode).
    ParallelPlan p = MakeDefaultPlan();
    p.ep_group = 0xCu;
    p.mixer_group = 0x3u;
    p.residual_owner = 0u;

    constexpr uint32_t kGroups = 12u;
    constexpr uint32_t kStepsPerGroup = 12u;     // 4 layers * 3 logical nodes
    constexpr uint32_t kPhysicalPerGroup = 24u;  // 12 logical -> 24 physical
    constexpr uint32_t kLogicalTotal = kGroups * kStepsPerGroup + 1u;    // 144 + final norm
    constexpr uint32_t kPhysicalTotal = kGroups * kPhysicalPerGroup + 1u; // 288 + final norm

    Step st[512];
    uint32_t n = 0u;
    for (uint32_t g = 0u; g < kGroups; g++) {
        const uint16_t base = (uint16_t)(g * 4u);
        for (uint32_t l = 0u; l < 4u; l++) {
            const uint16_t layer = (uint16_t)(base + l);
            st[n++] = MakeStep(kA, layer, 0, 0u);                       // mixer
            st[n++] = MakeStep(kB, layer, 0, STEP_FLAG_EP_DISPATCH);    // router
            st[n++] = MakeStep(kT, layer, 0, STEP_FLAG_EP_RETURN);      // expert
        }
    }
    st[n++] = MakeStep(kA, 48u, 0, STEP_FLAG_TERMINAL);                 // final norm
    for (uint32_t i = 0u; i < n; i++)
        st[i].next_pc = (i + 1u < n) ? i + 1u : i;   // straight-line, terminal self-loop
    Check("ep cadence: 145 logical steps (12 groups * 12 + final norm)", n == kLogicalTotal);

    uint32_t entry = 0u;
    const uint32_t phys = LowerProgramInPlace(p, st, n, 512u, &entry);
    Check("ep cadence: 24 physical steps/group -> 289 total (48 layers + final norm)",
          phys == kPhysicalTotal);
    Check("ep cadence: entry stays 0", entry == 0u);

    // Per-group layout: 4 layers x [mixer, router, dispatch, expert, return, combine].
    const BlockClass want_layer[6] = {kA, kB, tapid::ep::kCoreEpDispatchKind, kT,
                                      tapid::ep::kCoreEpReturnKind, tapid::ep::kCoreEpCombineKind};
    bool layout_ok = phys == kPhysicalTotal;
    for (uint32_t g = 0u; layout_ok && g < kGroups; g++) {
        const uint16_t base = (uint16_t)(g * 4u);
        for (uint32_t l = 0u; layout_ok && l < 4u; l++) {
            const uint32_t off = g * kPhysicalPerGroup + l * 6u;
            for (uint32_t j = 0u; j < 6u; j++) {
                layout_ok = st[off + j].node_kind == want_layer[j] &&
                            st[off + j].layer_idx == (uint16_t)(base + l);
            }
        }
    }
    Check("ep cadence: per-group 4x[mixer,router,dispatch,expert,return,combine] layout",
          layout_ok);

    // Terminal final-norm ends the straight fallthrough chain.
    const uint32_t last = kPhysicalTotal - 1u;
    bool chain_ok = phys == kPhysicalTotal && st[last].node_kind == kA &&
                    st[last].layer_idx == 48u &&
                    (st[last].flags & STEP_FLAG_TERMINAL) != 0u;
    for (uint32_t i = 0u; chain_ok && i + 1u < phys; i++)
        chain_ok = chain_ok && st[i].next_pc == i + 1u;
    chain_ok = chain_ok && st[last].next_pc == last;
    Check("ep cadence: fallthrough chain reaches the terminal final norm", chain_ok);

    // Capacity report: the physical program fits MAX_PROGRAM_STEPS and the device
    // graph node envelope without raising either bound (this change only widens
    // the folded-section body, not the unrolled-program caps).
    Check("ep cadence: 289 physical steps fit MAX_PROGRAM_STEPS (512)",
          phys <= (uint32_t)MAX_PROGRAM_STEPS);
}

void TestRejects()
{
    Step st[4];
    const BlockClass k[3] = {kA, kB, kT};
    const uint16_t l[3] = {0, 0, 1};
    const uint8_t m[3] = {STEP_FLAG_TP_PARTIAL, STEP_FLAG_TP_PARTIAL, 0};
    Build(st, k, l, m, 3u);
    st[0].next_pc = 2u;   // not straight-line
    Check("non-straight-line program rejected", LowerProgramInPlace(Tp2(), st, 3u, 4u, nullptr) == 0u);
    Build(st, k, l, m, 3u);
    Check("overflow rejected (3 logical -> 7 physical > cap 4)",
          LowerProgramInPlace(Tp2(), st, 3u, 4u, nullptr) == 0u);
}

void TestValidateAndMasks()
{
    LaunchCaps caps{2u, 16u, 4u};
    ParallelPlan p = Tp2();
    p.inflight_quota = 2u;
    Check("validate: tp2 quota2 fits 16 slabs/depth 4",
          ValidatePlan(p, caps, 4u).err == ValidateErr::Ok);
    p.inflight_quota = 3u;
    Check("validate: I2 needs depth >= 2*quota",
          ValidatePlan(p, caps, 4u).err == ValidateErr::PoolInsufficient);
    ParallelPlan q = Tp2();
    q.tp_group = 0x1u;
    Check("validate: tp_degree vs group popcount", ValidatePlan(q, caps, 4u).err == ValidateErr::TpDegreeMismatch);
    q = Tp2();
    q.tp_group = 0x4u | 0x1u;
    Check("validate: group outside launched devices", ValidatePlan(q, caps, 4u).err == ValidateErr::TpGroupOutOfRange);
    q = Tp2();
    q.tp_group = 0xAu;  // logical devices 1 and 3; owner 0 is not a TP rank.
    q.residual_owner = 0u;
    Check("validate: TP residual owner must belong to group",
          ValidatePlan(q, LaunchCaps{4u, 16u, 4u}, 4u).err == ValidateErr::TpOwnerOutOfGroup);
    q.residual_owner = 3u;
    Check("validate: noncontiguous TP group accepts its owner",
          ValidatePlan(q, LaunchCaps{4u, 16u, 4u}, 4u).err == ValidateErr::Ok);
    LaunchCaps caps4{4u, 16u, 4u};
    q = Tp4();
    Check("validate: tp4 accepted with the N-way gather table",
          ValidatePlan(q, caps4, 4u).err == ValidateErr::Ok);
    Check("validate: TP4 gather arity is four",
          GatherArityFor(q, kCoreTpSumKind, 0u) == 4u);
    q.tp_degree = (uint8_t)(MAX_GATHER_INPUTS + 1u);
    Check("validate: degree above compiled gather capacity is rejected",
          ValidatePlan(q, caps4, 4u).err == ValidateErr::TpDegreeUnsupported);
    q.tp_degree = (uint8_t)MAX_GATHER_INPUTS;
    q.tp_group = (uint8_t)((1u << MAX_GATHER_INPUTS) - 1u);
    Check("validate: compiled gather limit is accepted with a matching group",
          ValidatePlan(q, LaunchCaps{MAX_DEVICES, 16u, 8u}, 4u).err == ValidateErr::Ok);
    q = MakeDefaultPlan();
    q.pp_stages = 2u;
    q.pp_group = 0x3u;
    q.pp_split[0] = 0u;
    Check("validate: pp split must be > 0", ValidatePlan(q, caps, 4u).err == ValidateErr::PpStagesMismatch);
    q.pp_split[0] = 32u;
    Check("validate: pp2 at layer 32 ok", ValidatePlan(q, caps, 4u).err == ValidateErr::Ok);
    Step short_pp[3];
    const BlockClass pp_kinds[3] = {kA, kB, kT};
    const uint16_t pp_layers[3] = {0u, 0u, 1u};
    const uint8_t pp_marks[3] = {0u, 0u, 0u};
    Build(short_pp, pp_kinds, pp_layers, pp_marks, 3u);
    Check("lower: missing PP split layer rejected",
          LowerProgramInPlace(q, short_pp, 3u, 8u, nullptr) == 0u);

    Check("mask: bcast = tp group incl. self",
          FanoutMaskFor(Tp2(), kCoreTpBcastKind, 0u, kFanoutMaskFromPlan) == 0x3u);
    Check("mask: legacy literal passes through", FanoutMaskFor(Tp2(), kA, 0u, 0x2u) == 0x2u);
    Check("arity: sum = tp_degree", GatherArityFor(Tp2(), kCoreTpSumKind, 0u) == 2u);
    Check("admit: strict next sequence under TP",
          EntryAdmit(Tp2(), 5u, 5u) && !EntryAdmit(Tp2(), 6u, 5u));
    Check("publish: TP terminal only on the residual owner",
          PublishTerminal(Tp2(), 0u) && !PublishTerminal(Tp2(), 1u));
}

void TestResultCopies()
{
    ParallelPlan p = Tp2();
    Check("result copies: TP without replica verification expects owner only",
          ResultCopiesForPlan(p) == 1u);
    p.flags |= PLAN_VERIFY_REPLICAS;
    Check("result copies: TP replica verification expects every rank",
          ResultCopiesForPlan(p) == 2u);
    p = MakeDefaultPlan();
    p.flags |= PLAN_VERIFY_REPLICAS;
    Check("result copies: non-TP expects one result",
          ResultCopiesForPlan(p) == 1u);
}

ParallelPlan Ep2()
{
    ParallelPlan p = MakeDefaultPlan();
    p.ep_group    = 0x3u;   // both devices own routed experts (DP-attn)
    p.mixer_group = 0x3u;   // both accept host feed (mixers)
    return p;
}

ParallelPlan Afd2A2F()
{
    ParallelPlan p = MakeDefaultPlan();
    p.ep_group    = 0xCu;   // dev2/dev3 are F-only expert ranks
    p.mixer_group = 0x3u;   // dev0/dev1 are the A (mixer) origins
    return p;
}

void TestFeedTargets()
{
    Check("feed: legacy no-EP returns the hint device",
          FeedTargets(MakeDefaultPlan(), 0u) == 0x1u &&
          FeedTargets(MakeDefaultPlan(), 3u) == 0x8u);
    Check("feed: TP returns the whole group",
          FeedTargets(Tp2(), 0u) == 0x3u && FeedTargets(Tp2(), 99u) == 0x3u);
    Check("feed: EP2 (mixers 0/1) returns the mixer group, not hint residency",
          FeedTargets(Ep2(), 0u) == 0x3u);
    Check("feed: AFD (mixers 0/1, F 2/3) returns mixers only, never F-only ranks",
          FeedTargets(Afd2A2F(), 2u) == 0x3u && FeedTargets(Afd2A2F(), 0u) == 0x3u);
}

static void TestSelectMixerOrigin()
{
    // Equal depths round-robin through the group instead of always landing on dev0.
    const uint32_t flat[4] = {0u, 0u, 0u, 0u};
    Check("origin: round-robin cursor 0 -> dev0",
          SelectMixerOrigin(0x3u, 2u, flat, 0u) == 0u);
    Check("origin: round-robin cursor 1 -> dev1",
          SelectMixerOrigin(0x3u, 2u, flat, 1u) == 1u);
    Check("origin: round-robin cursor 2 wraps -> dev0",
          SelectMixerOrigin(0x3u, 2u, flat, 2u) == 0u);

    // Shortest queue dominates the cursor.
    const uint32_t skew[4] = {3u, 0u, 0u, 0u};
    Check("origin: shortest queue beats the round-robin start (any cursor)",
          SelectMixerOrigin(0x3u, 2u, skew, 0u) == 1u &&
          SelectMixerOrigin(0x3u, 2u, skew, 1u) == 1u);

    // Single live candidate is deterministic regardless of cursor.
    Check("origin: single candidate always chosen",
          SelectMixerOrigin(0x2u, 2u, flat, 0u) == 1u &&
          SelectMixerOrigin(0x2u, 2u, flat, 3u) == 1u);

    // Mask bits at or past the active rank count are ignored.
    Check("origin: out-of-range mask bit discarded (dev2/dev3 with active=2)",
          SelectMixerOrigin(0xCu, 2u, flat, 0u) == (uint32_t)MAX_DEVICES);
    Check("origin: out-of-range bit is discarded but in-range bit survives",
          SelectMixerOrigin(0x9u, 2u, flat, 0u) == 0u);

    // No live candidate -> MAX_DEVICES sentinel.
    Check("origin: empty candidate set -> MAX_DEVICES",
          SelectMixerOrigin(0x0u, 2u, flat, 0u) == (uint32_t)MAX_DEVICES);
}

}  // namespace

REGISTER_SOP_VARIANT(ps_test_a2, kA, 2, kA2);
REGISTER_SOP_VARIANT(ps_test_b2, kB, 2, kB2);
REGISTER_SOP_VARIANT(ps_test_t2, kT, 2, kT2);
REGISTER_SOP_VARIANT(ps_test_a4, kA, 4, kA4);
REGISTER_SOP_VARIANT(ps_test_t4, kT, 4, kT4);

int main()
{
    TestIdentity();
    TestMarksWithoutTp();
    TestTp2();
    TestTp2ReplicatedStep();
    TestTp2MissingVariant();
    TestTp4();
    TestPp2();
    TestEpLowering();
    TestEpMoeCadence();
    TestRejects();
    TestValidateAndMasks();
    TestResultCopies();
    TestFeedTargets();
    TestSelectMixerOrigin();
    printf("parallel_strategies_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
