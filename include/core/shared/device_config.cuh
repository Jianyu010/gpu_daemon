#ifndef DEVICE_CONFIG_CUH
#define DEVICE_CONFIG_CUH

#include "buffer_types.cuh"
#include "auxiliary.cuh"
#include "core_profile.cuh"
#include "core/kv_cache/kv_cache_types.cuh"

// ============================================================
// DeviceConfig — per-device __constant__ coordination bundle
//
// One independent copy lives in each GPU's constant memory
// (fast 64 KB read-only on-chip cache). HostScheduler uploads
// a different cfg_i to each device via:
//   cudaSetDevice(i);
//   cudaMemcpyToSymbol(d_config, &cfg_i, sizeof(DeviceConfig));
//
// With -rdc=true (relocatable device code), any .cu file can
// declare:
//   extern __constant__ DeviceConfig d_config;
// and link against the definition in device_agent.cu.
// ============================================================

// Pointer-only use: graph_orchestration.cuh includes the SDK headers, and some
// of those reach back here, so naming the type is the include-order-safe form.
namespace tapid::graph { struct GraphProgram; struct NodeRuntime; }

struct DeviceConfig {
    uint32_t          self_device_id;
    uint32_t          self_physical_gpu_id;
    // Launch-time realized topology (issue #63): logical devices [0, active_device_count)
    // are live; [active_device_count, MAX_DEVICES) are inactive — peer pointers null,
    // never iterated as peers, rejected by routing validation.
    uint32_t          active_device_count;
    uint32_t          peer_gpu_ids[MAX_DEVICES];  // physical GPU ids; used in HostActionInstruction

    // Per-device peer pointers — device-only (cudaMalloc).
    // Accessible cross-device via P2P after cudaEnablePeerAccess.
    CoordRequestQueue* peer_crq[MAX_DEVICES];
    CoordGrantList*    peer_hgl[MAX_DEVICES];
    // Baton ready rings (D5.11). P2P-accessible: a requester arms a peer provider's grant readiness
    // / revoke channel across devices. peer_ready[self] == local_ready.
    CoordReadyQueues*  peer_ready[MAX_DEVICES];

    // Local device state — device-only, no P2P needed
    CoordGrantList*    local_cgl;            // == peer_hgl[self_device_id], kept explicit
    CoordReadyQueues*  local_ready;          // == peer_ready[self_device_id], kept explicit
    SwapExpertMap*    local_sem;
    ExpertMapLocal*   local_eml;
    // Launch-time SNAPSHOT of local_eml->matrices, not an authority. BindExpertPool
    // can rebind the pool after this __constant__ struct is uploaded, so a later
    // binding is visible through local_eml (device global memory) but NOT here.
    // Read local_eml->matrices; nothing currently reads this field.
    float*            local_expert_matrices;

    // Dense model weights. Both descriptor pointers are stable for the daemon
    // lifetime; load_model may replace WeightPool::base before program install.
    WeightPool*       weight_pool;
    DenseWeightTable* dense_weights;

    // kv_cache_mgr + decode-loop daemon (issue #190). Same publication shape as
    // dense_weights: pointers stable for the daemon lifetime, wired once here;
    // the CONTENTS are republished by the host (KvConfigure/Alloc/Release) and
    // always read through the pointer. Null/zeroed until KvConfigure — every
    // consumer must tolerate the unconfigured state (old registrations keep
    // their exact pre-mgr behavior).
    tapid::KvCacheState*  kv_cache;
    tapid::DecodeLoopCtl* decode_ctl;

    // Host-signaling queue — pinned-mapped; device writes instructions, host reads and dispatches
    HostActionQueue*  local_haq;

    // Scoreboard access — device-local pointers, needed by zero-arg HotSpotIdentifier/SelfIdleChecker
    ScoreBoard**      sb;       // d_sb_ from DeviceAgent (device pointer array)
    size_t            sb_size;  // = N_SCORE_BOARD
    ScoreBoard**      peer_sb[MAX_DEVICES];  // Phase 4 cross-device scoreboard routing, null until populated

    // Phase 3 runtime pipeline state — pinned-mapped host/device shared control plane
    PipelineDescriptor* pipeline;
    // Phase 5a Step 2: flat pc-program (HBM, versioned — D2.2). Coexists with `pipeline`;
    // JobIssuer picks exactly one by precedence (program → pipeline → Legacy). nullptr until SetProgram.
    PipelineProgram*    program;
    // Phase 5a graph orchestration: the immutable, load-built graph templates
    // for `program`. One read-only copy per device; the header itself is HBM so
    // set_program can republish it transactionally. nullptr until the first
    // successful graph upload — every consumer must tolerate that.
    const tapid::graph::GraphProgram* graph;
    // Device-local watchdog (design §9). One 64-byte record the host polls
    // instead of pulling every ScoreBoard back over PCIe, plus the sweep's
    // private tracker. Both are complete types here: DeviceHealth lives in
    // graph_instance.cuh, which buffer_types.cuh already pulls in.
    tapid::graph::DeviceHealth*  health;
    tapid::graph::HealthTracker* health_tracker;
    // Per-ScoreBoard node runtime: the per-stage Job prototype and the tile
    // strategy inputs a worker needs to DERIVE any job of that node. Indexed
    // the same as `sb`.
    tapid::graph::NodeRuntime*   node_rt;
    HostCommandQueue*   hcq;
    BatchContext*       batch_ctx;  // defined now for Phase 4 dynamic routing

    // Phase 4 runtime-tunable parameters — HBM-resident (cudaMalloc, NOT pinned-mapped).
    // HostCommandDecoder writes fields; all other GPU code reads at HBM bandwidth.
    RuntimeConfig* rt_cfg;

    // Scheduling state — device-allocated struct pointers
    DaemonStatus*      ds;
    WorkerStatusBoard* wsb;

    // Stop signal, two copies (issue #161).
    //   stop_word — HBM. The ONLY copy device code reads (ShouldRun()). Host Stop()
    //               writes it by DMA; Termination() stores it.
    //   stop_flag — pinned-mapped. The host-visible channel: Termination() stores it
    //               so host MoveOut/ActionMonitor stop. Device code must never load
    //               it: a host-mapped system acquire per thread per round stalls
    //               every CTA on the device, not just the poller.
    cuda::atomic<uint32_t, cuda::thread_scope_device>* stop_word;
    cuda::atomic<uint32_t, cuda::thread_scope_system>* stop_flag;

    // ---- Phase 5a Step 1: data substrate (replaces ti/to/ibuf) ----
    // Terminal regime = pinned-mapped-DRAM meta (host participates in the status handshake).
    // Step-1 keeps input/output as two claimable DataBlock sets to preserve Legacy
    // control flow; the single-pool merge rides BlockClass once Step 2 stamps roles.
    // (See IMPLEMENT_step1_data_substrate.md "DeviceConfig Migration".)
    DataBlock**        term_in;        // model-entry blocks  (was ti)
    DataBlock**        term_out;       // model-exit blocks   (was to)
    size_t             term_in_size;   // = N_TERMINAL
    size_t             term_out_size;  // = N_TERMINAL

    // Issue #162: HBM device-scope mirrors of terminal status. One word per
    // slot, mirroring the slot's authoritative BufferStatus. Device poll loops
    // read these (free HBM loads, ~30 cycles vs ~2.7 us for a host-mapped
    // system acquire); the host-mapped authoritative word is touched only at
    // claim time. Written by device store (claim/release seams in
    // data_substrate.cuh) or host DMA (MoveIn/MoveOut on the agent's
    // terminal_mirror_stream_). The mirror is a HINT — correctness is decided
    // by the authoritative claim — so a stale mirror only defers an action one
    // poll. Null until the #162 allocation; every poll site falls back to the
    // authoritative word when null.
    cuda::atomic<uint32_t, cuda::thread_scope_device>* term_in_hint;
    cuda::atomic<uint32_t, cuda::thread_scope_device>* term_out_hint;

    // Work regime = HBM meta (internal intermediates + Reception). Globally P2P-enabled,
    // so a peer flips a work block's thread_scope_system status over NVLink like a local
    // writer — no separate P2P regime. Step-1 carves legacy scratch from here (was ibuf).
    DataBlock**        work_pool;      // HBM-meta intermediates / scratch
    size_t             work_pool_size; // = work_slabs + active_recv_slabs
    // Issue #187 launch-time pools (same pattern as active_device_count): realized
    // work-slab count and per-sender recv-ring depth, uploaded at launch. Semantic
    // loops/bounds use these; MAX_WORK_SLABS_CAP / MAX_RECV_RING_DEPTH_CAP only size
    // array extents.
    uint32_t           work_slabs;       // realized local work-slab count
    uint32_t           recv_ring_depth;  // realized per-(receiver,sender) ring depth

    // Contiguous HBM matrix arena base per pool (D1.13). Each DataBlock is a logical slice
    // over its pool's arena; matrix_offset_bytes + this base = the slice address.
    float*             term_in_arena;
    float*             term_out_arena;
    float*             work_arena;

    // Per-(dev,pool) peer arena-base table for single-shot P2P address decode (Step 7).
    // Indexed by logical device id; self entry == local arena base. Null until P2P wired.
    float*             peer_term_in_arena[MAX_DEVICES];
    float*             peer_term_out_arena[MAX_DEVICES];
    float*             peer_work_arena[MAX_DEVICES];

    // ---- Phase 5a Step 4.5: cross-device reception substrate (issues #30/#31) ----
    // Peer work sidecar bases — same single-shot decode as peer_work_arena (row-parallel
    // arenas, stride = per-slab n_rows_meta). Sender-side emit_row WriteRemote publishes
    // DestRoute/TokenId/valid through these; never reads the remote descriptor per row.
    DestRoute*         peer_work_dest_route[MAX_DEVICES];
    TokenId*           peer_work_tokenid[MAX_DEVICES];
    uint8_t*           peer_work_valid[MAX_DEVICES];
    ContribCount*      peer_work_contrib[MAX_DEVICES];   // #34: emit-side expected stamping
    // Peer recv-ring descriptor table: peer_recv_block[d][s*N_RECV_RING_DEPTH + k] is the
    // k-th ring slot ON device d FED BY sender s (host-wired DataBlock* on device d, P2P-
    // dereferenceable). Sender writes descriptor metadata + the final B_READY flip here.
    DataBlock*         peer_recv_block[MAX_DEVICES][MAX_RECV_SLABS];
    // Receiver-owned PER-SLOT release counters (LOCAL memory, indexed
    // sender*N_RECV_RING_DEPTH + slot). Receiver bumps on recv-slab release; a sender
    // READS its slot cell over P2P (plain load, zero remote atomic RMW). Per-slot (not
    // per-ring count) because receiver consumption is drain-priority, NOT FIFO — a count
    // credit can point the round-robin cursor at a still-occupied slot (issue #45).
    cuda::atomic<uint32_t, cuda::thread_scope_system>* recv_released;
    cuda::atomic<uint32_t, cuda::thread_scope_system>* peer_recv_released[MAX_DEVICES];

    // Sidecar arenas (per pool) — row-parallel to matrix; reserved Step 1, populated Step 8.
    DestRoute*         term_in_dest_route;
    TokenId*           term_in_tokenid;
    ContribCount*      term_in_contrib;     // R2: per-row Recombine counter arena; 5a primitive live, 5b owns expected/consumer
    DestRoute*         work_dest_route;
    TokenId*           work_tokenid;
    ContribCount*      work_contrib;        // R2: per-row Recombine counter arena; 5a primitive live, 5b owns expected/consumer
    uint8_t*           work_valid;          // R3: per-row occupancy arena (work pool only); byte-per-row; inert until 5b

    // Phase 5a Step 2 exact work-pool budget. Counts claimable work slabs not held
    // by a bound ReservedSet or a later carve-out. Replaces the old scalar permit path.
    cuda::atomic<uint32_t, cuda::thread_scope_device>* work_pool_free;

#ifdef TAPID_TEST_PIPELINE_TRACE
    // Step 2 Gate-B per-issue-round trace ring (test-only; IMPLEMENT_step2 §25).
    IssueTraceRing*   trace;
#endif
#ifdef TAPID_TEST_CORE_PROFILE
    // Issue #122 core timing sidecar. Test builds only; Job/SOP/ScoreBoard ABIs
    // remain unchanged and production DeviceConfig has no such field.
    CoreProfile* core_profile;
#endif

    // Shared routing map — one pinned-mapped copy; all devices write own column, host reads
    ExpertRouterMap*  router_map;

    // Drain handshake — pinned-mapped; device writes signal, host DrainTokenQueue writes ack
    HostDrainSignal*  drain_sig;
    HostDrainSignal*  peer_drain_sig[MAX_DEVICES]; // read-only host demand telemetry
};

// Definition lives in device_agent.cu; all other .cu files use extern.
extern __constant__ DeviceConfig d_config;

#endif // DEVICE_CONFIG_CUH
