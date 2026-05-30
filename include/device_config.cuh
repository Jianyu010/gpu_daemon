#ifndef DEVICE_CONFIG_CUH
#define DEVICE_CONFIG_CUH

#include "buffer_types.cuh"
#include "auxiliary.cuh"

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

struct DeviceConfig {
    uint32_t          self_device_id;
    uint32_t          self_physical_gpu_id;
    uint32_t          peer_gpu_ids[N_DEVICES];  // physical GPU ids; used in HostActionInstruction

    // Per-device peer pointers — device-only (cudaMalloc).
    // Accessible cross-device via P2P after cudaEnablePeerAccess.
    CoordRequestQueue* peer_crq[N_DEVICES];
    CoordGrantList*    peer_hgl[N_DEVICES];

    // Local device state — device-only, no P2P needed
    CoordGrantList*    local_cgl;            // == peer_hgl[self_device_id], kept explicit
    SwapExpertMap*    local_sem;
    ExpertMapLocal*   local_eml;
    float*            local_expert_matrices; // == local_eml->matrices

    // Host-signaling queue — pinned-mapped; device writes instructions, host reads and dispatches
    HostActionQueue*  local_haq;

    // Scoreboard access — device-local pointers, needed by zero-arg HotSpotIdentifier/SelfIdleChecker
    ScoreBoard**      sb;       // d_sb_ from DeviceAgent (device pointer array)
    size_t            sb_size;  // = N_SCORE_BOARD
    ScoreBoard**      peer_sb[N_DEVICES];  // Phase 4 cross-device scoreboard routing, null until populated

    // Phase 3 runtime pipeline state — pinned-mapped host/device shared control plane
    PipelineDescriptor* pipeline;
    HostCommandQueue*   hcq;
    BatchContext*       batch_ctx;  // defined now for Phase 4 dynamic routing

    // Phase 4 runtime-tunable parameters — HBM-resident (cudaMalloc, NOT pinned-mapped).
    // HostCommandDecoder writes fields; all other GPU code reads at HBM bandwidth.
    RuntimeConfig* rt_cfg;

    // Phase 3C intermediate buffers — device-only HBM (cudaMalloc).
    // ibuf[0..MAX_BARRIER_FREE_DEPTH] hold inter-stage data; never exposed to host.
    // Pool is shared across all in-flight batches; at most one batch may occupy
    // the barrier-free pipeline stages at a time (enforced by Phase 3C scheduling).
    float* ibuf[MAX_BARRIER_FREE_DEPTH + 1];

    // Scheduling state — device-allocated struct pointers
    JobQueue**         jq;   // array of N_WORKERS_PER_DEVICE per-worker queues
    PromotionQueue**   pq;   // array of N_WORKERS_PER_DEVICE per-worker promotion queues
    DaemonStatus*      ds;
    ScoreBoardWatcherStatus* sbws;
    WorkerStatusBoard* wsb;

    // Stop signal — pinned-mapped; device reads, host writes
    cuda::atomic<uint32_t, cuda::thread_scope_system>* stop_flag;

    // Token buffer pointer arrays — device-allocated (arrays of device pointers)
    TokenInBuffer**    ti;
    TokenOutBuffer**   to;
    size_t             ti_size;
    size_t             to_size;

    // Shared routing map — one pinned-mapped copy; all devices write own column, host reads
    ExpertRouterMap*  router_map;

    // Drain handshake — pinned-mapped; device writes signal, host DrainTokenQueue writes ack
    HostDrainSignal*  drain_sig;
};

// Definition lives in device_agent.cu; all other .cu files use extern.
extern __constant__ DeviceConfig d_config;

#endif // DEVICE_CONFIG_CUH
