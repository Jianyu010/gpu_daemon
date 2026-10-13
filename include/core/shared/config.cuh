#ifndef CONFIG_CUH
#define CONFIG_CUH

#include <cstdint>

#include "capacity.cuh"

// ====================================================================
// Compile-time constants
// Changing these affects struct sizes, kernel launch configuration,
// and tiling layout — a full recompile is required.
// ====================================================================

// --- Model / Expert ---
// MAX_DEVICES is compile-time ABI/storage CAPACITY only (issue #63). The
// realized topology is the launch-time active device count (1..MAX_DEVICES),
// carried by HostScheduler::active_device_count() on the host and
// d_config.active_device_count on the device. Semantic loops/bounds must use
// the active count; MAX_DEVICES is only for array extents and clearing.
static const size_t MAX_DEVICES                 = 4;   // L20X-4 node: 4 GPUs (4-way EP, AFD 1+3)
static const size_t EXPERT_DIM_0              = 8192;
static const size_t EXPERT_DIM_1              = EXPERT_DIM_0;
static const size_t N_LOCAL_EXPERT_PER_DEVICE = 64;    // Qwen3.6: 256 routed experts / 4-way EP shard
static const size_t MATRIX_BYTES              = sizeof(float) * EXPERT_DIM_0 * EXPERT_DIM_1;
static const size_t TOTAL_NUM_EXPERT          = MAX_DEVICES * N_LOCAL_EXPERT_PER_DEVICE;

// --- Worker / Thread layout ---
// The persistent omni kernel consumes one CTA per SM at its current register
// footprint (omni_entry is REG:255 x 256 threads = 65,280 of the 65,536
// register file, so exactly one CTA is resident per SM). The launch grid is
// N_WORKERS_PER_DEVICE + N_DAEMON_BLOCKS and must stay strictly below the
// device SM count, with at least N_OMNI_LAUNCH_SM_HEADROOM SMs left idle --
// a grid that merely equals the SM count deadlocks the Qwen GDN FullBarrier
// path rather than running.
//
// N_DAEMON_BLOCKS is 6: S5c removed the JobPromoter (workers take work off
// the graph ready frontier) and S6 the ScoreBoardWatcher (the completing
// worker CTA owns the ordered cleanup).
//
// THIS VALUE IS DEVICE-SPECIFIC AND IS NOT PORTABLE. 120 is sized for
// gpu_node (1x L20X, 132 SMs): 120 + 6 = 126 CTAs, measured working, and
// worth -11% to -33% end-to-end against 80. It does NOT fit gpu_l20
// (2x L20, 92 SMs), where 126 CTAs exceed the SM count -- on that node this
// constant must go back to 80 (80 + 6 = 86 CTAs). The residency guard in
// DeviceAgent::LaunchKernels turns that mismatch into a fail-fast error
// instead of a hang, so a wrong value is loud, not silent. Issue #184 tracks
// deriving this from the device at runtime.
static const size_t N_WORKERS_PER_DEVICE =
    tapid::capacity::kWorkersPerDevice;   // 120 + 6 daemons = 126 (L20X=132 SMs)
// Minimum number of SMs the omni_entry launch grid must leave idle.
// DeviceAgent::LaunchKernels enforces grid <= occupancy-derived resident
// capacity - this margin before the persistent kernel starts. Measured on
// gpu_node (1x L20X, 132 SMs, sm_89): 124 workers / 130 CTAs works, but
// 126 workers / 132 CTAs (grid == SM count) HANGS, as does 132 workers /
// 138 CTAs. One CTA fits per SM at the current REG:255 footprint, so even a
// grid that exactly fills the SM count deadlocks in practice; at least two
// SMs of scheduling headroom are required.
static constexpr size_t N_OMNI_LAUNCH_SM_HEADROOM = 2;
static constexpr int N_THREADS_PER_WORKER =
    (int)tapid::capacity::kThreadsPerWorker;  // also used as __launch_bounds__
// Issue #122: 20d4caf widened COL_DIM_PER_BLOCK 128→256 (reshaping the block
// from 16×16 to 32×8). The stepwise-latency branch REVERTED this (f1770f4)
// because 64×256 tiles cause set_program to reject the production pipeline
// (demand exceeds N_WORK_SLABS). Reverting to 128×128 to unblock the
// JobPromoter benchmark; re-widening needs a separate fix to the demand calc.
static constexpr int WORKER_BLOCK_X = 16;
static constexpr int WORKER_BLOCK_Y = N_THREADS_PER_WORKER / WORKER_BLOCK_X;
static_assert(WORKER_BLOCK_X * WORKER_BLOCK_Y == N_THREADS_PER_WORKER,
              "worker CTA shape must cover N_THREADS_PER_WORKER exactly");
static const size_t ROW_DIM_PER_BLOCK    = 128;
static const size_t COL_DIM_PER_BLOCK    = 128;
static const size_t ROW_DIM_PER_THREAD   = 8;
static const size_t COL_DIM_PER_THREAD   = 8;

// --- Buffer / Queue ---
static const size_t N_MAX_SWAP_EXPERT = 8;
// S5c: JOBQUEUE_CAPACITY / WAITLIST_OCCUPANCY_WORDS are gone with the queues.
// Work is claimed from the graph's ready frontier, whose capacity is the node's
// group-realized list count (kListGroupCap * kMaxStagesPerNode), not a
// per-worker ring depth.
static constexpr uint32_t WAITLIST_DIRECT_PROBE_LIMIT = 8u;
// Issue #122: raised from 128 to 1024. The JobWaitingList (per-scoreboard)
// shares this capacity. GDN's 7-stage SOP produces 1+129+129+129+129+48+40
// = 605 stage-1+ tiles per step, all of which the JobIssuer stamps into the
// WaitList up-front. With the old capacity of 128, the WaitList overflowed
// after the 128th stamp and the JobIssuer blocked on `count >= capacity`
// until the SBW promoted jobs out — that interlock was the dominant
// contributor to the 1.2 s/step GDN stamp phase. 1024 gives headroom for
// GDN's 605 stamps and any future wider SOP. Per-worker jq/pq don't need
// this depth (each worker handles ~7 stamps/step), but they share the
// JobQueue type; the extra memory (~90 queues × 1024 × ~140 B = ~13 MiB)
// is well under L20X HBM headroom.
// TOKEN_COL_CAP is the allocated column width of a DataBlock row. It USED to be an
// alias of EXPERT_DIM_1, which pinned it to the synthetic 8192-wide expert matrices.
// Qwen3.6-27B is dense with a 17408-wide MLP intermediate, so an activation row did
// not fit a block at all (models/model_assembly/qwen3_6_27b_dense/model_spec.cuh tripped a static_assert on it).
// Now it is stated independently, and the row budget below pays for the extra width.
static const size_t TOKEN_COL_CAP     = 20736;   // holds Qwen3.5-122B GDN scratch incl. BA + dim tags (issue #188)
// Rows per buffer. Lowered from 8192 in the same change that widened TOKEN_COL_CAP:
// a block is rows x cols x 4B, and 8192 x 17408 x 4 would be 544 MiB per block --
// ~37 blocks of that is 20 GiB of pools before a single weight is loaded.
//
// The selected model's carrier is sized for the full dynamic-tiling envelope.
// The value is capacity.cuh kMaxTokens (dev default 10,240 = 80 x 128
// micro-tiles); deployment profiles may lower it via -D (PROFILE=a100 sets
// 2,560). Runtime batches use valid prefixes and never allocate a per-batch
// slab, so a larger envelope costs pool memory, not correctness.
static const size_t N_ROWS_BUFFER     = tapid::capacity::kMaxTokens;
// Both dimensions now come from the same two constants the substrate decodes with --
// EXPERT_DIM_0 was the wrong width here the moment TOKEN_COL_CAP stopped aliasing it
// (data_substrate.cuh static_asserts the equality this restores).
static const size_t BUFFER_SIZE       = sizeof(float) * N_ROWS_BUFFER * TOKEN_COL_CAP;
// Issue #187 TP2 K-scan: the terminal pool count must be >= the largest in-flight
// quota a benchmark admits (K=16 requests). 15 admitted at most 15 concurrent
// terminal pipelines, so the K=16 wave would stall on the 16th MoveIn until a
// slot recycled. Bumped 15 -> 16 in the cap commit.
// Deployment profiles override via -D: PROFILE=a100 sets 8 — each buffer is BUFFER_SIZE (~680 MiB at 10240 rows), and both
// terminal pools scale with this depth, so the ring is the first thing an
// 80 GB card co-resident with the vLLM weight arena runs out of room for.
#ifndef TAPID_N_TOKEN_BUFFER
#define TAPID_N_TOKEN_BUFFER 16
#endif
static const size_t N_TOKEN_BUFFER    = TAPID_N_TOKEN_BUFFER;  // ring of input buffers; must be >= 2
static const size_t N_SCORE_BOARD     = N_TOKEN_BUFFER;

// --- Phase 3 runtime pipeline control ---
static const size_t MAX_PIPELINE_STAGES  = 16;
static const size_t CMD_QUEUE_DEPTH      = 8;
// The host-command payload ceiling is the largest command struct that travels
// through HostCommand.payload[] — SetProgramPayload. Pinned to its sizeof so a
// program that outgrows the section caps fails at compile time instead of by a
// truncated memcpy. sizeof(SetProgramPayload) = 8 (header) + MAX_PROGRAM_SECTIONS
// · sizeof(ProgramSection); ProgramSection = 12 (padded header) + MAX_SECTION_STEPS
// · 12 (Step). With MAX_PROGRAM_SECTIONS=4, MAX_SECTION_STEPS=32:
// 8 + 4·(12 + 32·12) = 8 + 4·396 = 1592 bytes exactly.
static const size_t CMD_PAYLOAD_BYTES    = 1592;
// Maximum contiguous run of non-FullBarrier stages in one pipeline definition.
// Host validates SET_PIPELINE and rejects longer runs.
// Pool size = MAX_BARRIER_FREE_DEPTH + 1 intermediate buffers per device.
static const size_t MAX_BARRIER_FREE_DEPTH = 2;

// --- Phase 5a Step 1: data substrate (DataBlock pools) ---
// Exact values are model-dependent; these are bring-up defaults (tune with the Qwen3.6
// manifest in Phase 5b). See DESIGN_step1_data_substrate.md §3/§3b and IMPLEMENT §"New Constants".
static const size_t N_BATCH_ROW           = N_ROWS_BUFFER;                 // rows in a full terminal batch
static const size_t N_EXPERTS             = N_LOCAL_EXPERT_PER_DEVICE;     // local experts per card (slab division)
static const size_t SLAB_ROWS             = N_BATCH_ROW / N_EXPERTS;       // balanced per-expert rows (intentionally small, D1.6)
static const size_t N_TERMINAL            = N_TOKEN_BUFFER;                 // terminal (model-I/O) pool count = max concurrent pipelines
// Step-1 legacy carve: work blocks stay batch-sized (BUFFER_SIZE) so existing multi-stage
// pipelines keep full-size intermediates. Real small-slab (SLAB_ROWS) sizing + larger
// N_WORK_SLABS for the MoE profile land with the per-SOP block-set claim (Step 2/3).
// Test-config knob (issue #37, DESIGN_step4p5 §2.5): multi-frontier tests need >= 2 concurrent
// batch reservations; production default stays MAX_BARRIER_FREE_DEPTH + 1.
//
// Issue #187: N_WORK_SLABS is now the LAUNCH-TIME DEFAULT (like the #63 device-count
// pattern), not a compile-time capacity. Array extents are sized by MAX_WORK_SLABS_CAP;
// the realized value rides in d_config.work_slabs. TAPID_TEST_WORK_SLABS only moves the
// default a gate binary launches with.
#ifdef TAPID_TEST_WORK_SLABS
static const size_t N_WORK_SLABS          = TAPID_TEST_WORK_SLABS;
#else
// Deployment profiles override via -DTAPID_N_WORK_SLABS (Makefile PROFILE),
// never by editing this default.
#ifndef TAPID_N_WORK_SLABS
#define TAPID_N_WORK_SLABS (MAX_BARRIER_FREE_DEPTH + 1)
#endif
static const size_t N_WORK_SLABS          = TAPID_N_WORK_SLABS;    // >= K_max*per_batch_demand floor; K_max>=1 satisfiable
#endif
// Compile-time capacity for the work-slab descriptor table (issue #187). Realized
// work_slabs <= this; the tail of the table stays null and is never scanned.
// Issue #187 TP2 K-scan: a quota-16 TP2 plan needs F*reserve_peak + MAX_COMBINE_WINDOWS
// = 16*4 + 2 = 66 claimable work slabs (I1). Raised 16 -> 66 in the cap commit.
static const size_t MAX_WORK_SLABS_CAP    = 66;
// --- Phase 5a Step 4.5: cross-device reception rings (issues #30/#31) ---
// Each device carves N_RECV_RING_DEPTH reception blocks PER SENDER device, appended
// AFTER the locally claimable work slabs (dblock ids >= N_WORK_SLABS). They are scanned
// by the JobIssuer READY-frontier walk like any work block, but excluded from local
// clean-claim paths and from the work_pool_free budget (Step-2 boundary-budget freeze:
// cross-device budget = recv-ring depth with a sender-local mirror, zero remote atomics).
// Depth invariant (issues #31/#34/#45): a combine-gather PARKS a landed ring slot until
// its cross-ring siblings arrive, so depth must be >= the budget-admitted concurrent
// fan-out batches (N_WORK_SLABS / per-batch reserve peak), else FIFO slot waits can form
// a cross-ring cycle. The structural fix — receiver-side re-gather freeing reception
// slots at arrival — is the #34 ReadyEmitSelector substrate; until then depth covers it.
#ifdef TAPID_TEST_RECV_RING_DEPTH
static const size_t N_RECV_RING_DEPTH     = TAPID_TEST_RECV_RING_DEPTH;
#else
static const size_t N_RECV_RING_DEPTH     = 4;                              // per (receiver, sender) ring depth
#endif
// Compile-time capacity for the per-sender reception ring (issue #187). Realized
// recv_ring_depth <= this; ring cells beyond the active depth stay null.
// Issue #187 TP2 K-scan: I2 requires recv_ring_depth >= 2*quota = 32 for quota-16.
// Raised 8 -> 32 in the cap commit. MAX_RECV_SLABS (= MAX_DEVICES * this) and
// MAX_WORK_POOL_TOTAL derive from this cap and follow automatically.
static const size_t MAX_RECV_RING_DEPTH_CAP = 32;
// CAPACITY forms (issue #63): pointer/descriptor tables are laid out at these
// extents. The ALLOCATED/ACTIVE counts are runtime-derived from the launch
// device count AND the launch-time pools (issue #187):
//   active_recv_slabs = active_device_count * recv_ring_depth,
//   runtime work_pool_size = work_slabs + active_recv_slabs (DeviceConfig).
static const size_t MAX_RECV_SLABS          = MAX_DEVICES * MAX_RECV_RING_DEPTH_CAP;  // ring-slot table capacity per device
static const size_t MAX_WORK_POOL_TOTAL     = MAX_WORK_SLABS_CAP + MAX_RECV_SLABS;    // work-pool descriptor-table capacity

// ExpertLocationMap capacity caps (ABI reservation; Step 7/8 wire readers/writers).
static const size_t MAX_LAYERS            = 64;
static const size_t MAX_EXPERTS_PER_LAYER = 256;  // Qwen3.6: 256 routed experts per layer
// C-EP1: per-(layer, expert) expert weight slots. local_slot[layer][expert] indexes
// entry[]; the +1 slot (expert id == MAX_EXPERTS_PER_LAYER) is the shared expert.
// 8192 slots cover the 122B full48 two-way EP placement (48 * (128 routed
// + shared) = 6192 slots per card) and AFD 2A+2F expert ranks (48 * 128 =
// 6144). The uint16 local_slot index still has ample room below 0xFFFF.
static const size_t MAX_LOCAL_EXPERT_SLOTS = 8192;
// Direct-indexed DenseWeight descriptor table: one slot per (layer, role).
// Step.layer_idx==0xFFFF already means "n/a", so V1 deliberately has no
// model-global alias row. A real global consumer needs a distinct key type.
static const size_t MAX_DENSE_WEIGHT_ROLES = 32;
static const size_t DENSE_WEIGHT_LAYER_SLOTS = MAX_LAYERS;
static const size_t MAX_DENSE_WEIGHT_SLOTS =
    DENSE_WEIGHT_LAYER_SLOTS * MAX_DENSE_WEIGHT_ROLES;
static const size_t DENSE_WEIGHT_ALIGNMENT = 256;
// BlockClass (node-kind) registry cap — sizes the Step-3 SopFor table (distinct *kinds*).
// Step 2 raises the Step-1 placeholder (16) to the design registry cap (64). DESIGN_step2 §4.
static const size_t MAX_BLOCK_CLASS       = 128;

// --- Phase 5a Step 3: SOP / Job operand ABI (A0 pin-downs, IMPLEMENT_step3) ---
// Fixed-cap pre-stamped operand arities on Job. 2 inputs covers activation@activation
// (attention Q@Kᵀ, S@V); 3 weights covers the FFN GateUp/Up/Down family. Raising either
// changes JobQueue slot layout → full rebuild.
static const size_t MAX_JOB_INPUTS  = 2;
static const size_t MAX_JOB_WEIGHTS = 3;
// Whole-block collectives keep their source list in ScoreBoard, not Job. This
// independent cap follows the launched-device capacity without changing the
// fixed Job queue-slot ABI.
static const size_t MAX_GATHER_INPUTS = MAX_DEVICES;
// Scoreboard storage caps are independent ABI capacities. Active completion
// groups come from each stage's tiling choice and are validated before use.
static const size_t MAX_JOBS_PER_STAGE =
    tapid::capacity::kMaxJobsPerStage;
static const size_t MAX_COMPLETION_ROW_GROUPS = tapid::capacity::kListGroupCap;
static const size_t MAX_COMPLETION_COL_GROUPS = 256;

// --- Phase 5a Step 2: Pipeline (flat pc-program) ---
// Different axis from MAX_BLOCK_CLASS: this bounds the unrolled program *positions*
// (Σ nodes over all layers), not distinct kinds. DESIGN_step2 §4.
static const size_t   MAX_PROGRAM_STEPS    = 512;          // unrolled steps[] cap (MAX_LAYERS · nodes/layer)
static const uint32_t INVALID_PC           = 0xFFFFFFFFu;  // unstamped DataBlock.pc sentinel (traps a bad fetch)
// SetProgramPayload folded section-list caps. Pinned so sizeof fits CMD_PAYLOAD_BYTES:
// 8 (header) + MAX_PROGRAM_SECTIONS · 396 (each ProgramSection: 12B padded header + 32·12B Steps).
// MAX_SECTION_STEPS=32 holds the full 48-layer Qwen3.5-122B MoE cadence group as one REPEAT body
// (issue #188: 4 layers × mixer/router/expert = 12 logical steps). The Qwen 3 GDN : 1 FA cadence
// group (#111) is 8 steps and still fits.
static const size_t   MAX_SECTION_STEPS    = 32;           // steps in one section body
static const size_t   MAX_PROGRAM_SECTIONS = 4;            // sections per SetProgramPayload
// Linear single-device reserved-set cap: source + sink + scratch + reversal spare.
// Cross-device and Reduction SOP budgets use their own ledgers.
static const size_t   M_MAX                = 4;
// WeightPool HBM capacity cap (ABI reservation; real value from the loader in Phase 5b).
// Decoupled from the legacy MATRIX_BYTES*N_LOCAL derivation: must admit the largest
// useful single-device placement (whole Qwen3.6 text model = 64.56 GiB BF16) with
// margin, while staying under L20X usable HBM (~140.4 GiB minus pools/rings/workspace/
// reserve). The loader validates the realized placement against discovered capacity.
static const size_t WEIGHT_POOL_CAP_BYTES = 96ull << 30;  // 96 GiB

// --- Combine-window capacity (Step 4.5 #34; referenced by ValidatePlan I1) ---
// One active combine window per combine pc per device; two suffices because a
// batch holds at most one in-flight combine frontier per device.
static const uint32_t MAX_COMBINE_WINDOWS     = 2;

// --- Coordination ---
static const size_t MAX_EXPERT_ID             = TOTAL_NUM_EXPERT;
static const size_t MAX_COORD_TYPE            = 32;
static const size_t MAX_CONDITION_TYPE        = 32;
static const size_t MAX_ENABLED_COORDS        = 16;
static const size_t COORD_URGENCY_LEVELS      = 3;
static const size_t COORD_USER_WORDS          = 8;
static const size_t MAX_HOST_SIGNAL           = 16;
static const size_t HOST_SIGNAL_PAYLOAD_WORDS = 24;
static const size_t CR_QUEUE_CAPACITY         = N_LOCAL_EXPERT_PER_DEVICE;
static const size_t GRANT_LIST_CAPACITY       = N_MAX_SWAP_EXPERT;
static const size_t HOST_ACTION_QUEUE_CAPACITY = N_MAX_SWAP_EXPERT * MAX_DEVICES;  // =32
static const size_t HOST_SIGNAL_QUEUE_CAPACITY = HOST_ACTION_QUEUE_CAPACITY;
static const uint32_t HOTSPOT_SB_THRESHOLD    = 3;  // occupied input buffers per expert to declare hotspot


// ====================================================================
// Tunable parameters
// Control timing, retry limits, and polling behavior.
// These are passed as function arguments and do not affect struct
// layout or kernel launch configuration.
// ====================================================================

// GPU polling delays (nanoseconds, passed to __nanosleep)
static const uint32_t NANOSLEEP_POLL_DELAY_NS = 64;   // general polling spin delay
static const uint32_t NANOSLEEP_SLOT_WAIT_NS  = 16;   // slot-ready spin delay

// Idle-poll backoff: SATURATING ceiling and growth factor (issues #130, #134).
//
// SCOPE NOW: the coordination daemons and HostCommandDecoder only. Workers do not sleep
// at all (#161 follow-up): once ShouldRun() moved to an HBM word, a worker's idle round
// touches HBM only and a 64 ns ceiling measured faster than 1 ms. The daemons still poll
// host-mapped memory (HostCommandQueue, terminal DataBlock status -- #162), so they keep
// the backoff until that polling moves to HBM too.
//
// The history below is why it was introduced; the worker-specific parts are historical.
// A flat 64 ns poll is the right cadence while work is flowing and the wrong one when a
// CTA has run dry: N_WORKERS_PER_DEVICE workers each issue 6 device-scope loads per poll
// (pq head/tail/ready then jq head/tail/ready, workers.cu try_dequeue_once), so at 88
// workers the idle fleet alone asks L2 for ~8e9 loads/s. Raising NANOSLEEP_POLL_DELAY_NS
// itself fixes the traffic but puts a hard floor under every idle->busy transition.
// Backoff keeps the tight cadence exactly where work is flowing and only relaxes a CTA
// that found nothing; any sign of activity snaps it straight back to the base delay.
//
// 64 ns -> x4 -> 1 ms is seven steps (64/256/1K/4K/16K/64K/256K, ~350 us of cumulative
// sleeping; the eighth multiply would be 1048576 and clamps to the ceiling). After that the
// delay SATURATES: every further idle poll sleeps exactly 1 ms and it never grows again.
//
// 1 ms is the ceiling for two reasons. __nanosleep's duration is approximate and the
// hardware clamps long sleeps, so growing past ~1 ms buys no further traffic reduction
// while making the knob lie about its own behaviour -- a nominal 64 ms delay is not
// sleeping 64 ms. And saturating there bounds worst-case idle->busy latency at exactly
// 1 ms per polling CTA, which is what makes the per-thread backoff in JobPromoter's
// barrier-free loop safe (#134): a thread whose strided slots go unserved falls at most
// 1 ms behind its peers per round, never unboundedly.
//
// Set the ceiling at or below the base delay to disable backoff exactly and restore flat
// polling -- that is the A/B control, reachable at runtime with no rebuild via
// ConfigField::NanosleepPollMaxNs.
static const uint32_t NANOSLEEP_POLL_MAX_NS   = 1000000;  // 1 ms saturating idle ceiling
static const uint32_t NANOSLEEP_POLL_GROWTH   = 4;        // multiplier per idle round

// Provider-side idle retraction: polling cycles with n_act_job==0 before a
// provider self-revokes an active swap slot (~10 ms at 64 ns per iteration).
static const uint32_t PROVIDER_IDLE_RETRACT_ITERS =
    (uint32_t)(10 * 1000 * 1000 / NANOSLEEP_POLL_DELAY_NS);

// JobIssuer enqueue retry limit: large-but-finite timeout before panic-print.
// ~90 s at 64 ns/spin. JobIssuer must not miss enqueue; this triggers a fatal print.
static const uint64_t OMNI_RETRY_LIMIT   = 1410000000;

// Host-side monitor thread sleep (milliseconds)
static const int HOST_MONITOR_SLEEP_MS = 1;


// ====================================================================
// Debug / test constants
// Used only in diagnostic and test code paths.
// ====================================================================

// Diagnostic print limits (host_main.cu)
static const int DEBUG_PRINT_BUFFER_ELEMENTS = 10;   // elements printed per buffer
static const int DEBUG_MAX_ERROR_PRINT       = 10;   // max mismatch errors reported
static const int DEBUG_CHECK_WORKER_LIMIT    = 3;    // workers checked in CheckWorkerStatus

// ScoreBoard status string buffer sizes
static const int SCOREBOARD_STR_BUF_SIZE = 64;
static const int SCOREBOARD_STR_MAX_LEN  = 60;

// Test data values
static const float    TEST_INPUT_VALUE  = 1.0f;      // fill value for input buffers
static const float    TEST_OUTPUT_VALUE = 2.0f;      // expected output (input 1.0 + expert_1 value 1.0)
static const float    FLOAT_CMP_EPSILON = 1e-5f;     // tolerance for float comparison

#endif // CONFIG_CUH
