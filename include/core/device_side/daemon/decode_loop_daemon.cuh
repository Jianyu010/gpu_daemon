#ifndef TAPID_DECODE_LOOP_DAEMON_CUH
#define TAPID_DECODE_LOOP_DAEMON_CUH

// Decode back edge (issue #190 decode design §3.2, review 1.5). The dedicated
// decode daemon CTA is retired: the cleanup CTA that publishes a head terminal
// closes the loop itself, at the same seam. Two device entry points:
//
//   DecodeBackEdge()       — called from CleanupTail's terminal branch (the
//                            site of the retired mailbox write) for every
//                            program-path terminal output. Credits the
//                            slot's turn ledger (turn_wm), marks EOS /
//                            budget-exhausted / released slots done, and —
//                            when the producing SOP (resolved from the
//                            terminal step's source pc, snapshotted by the
//                            caller before the input release) declared
//                            OutputPcPolicy::DecodeBackEdge — claims one
//                            clean terminal-input block, stamps the next
//                            [M,1] token-id block and publishes it B_READY,
//                            so the next decode step self-schedules with
//                            zero host round trips and zero poll latency.
//                            Returns true when a step was admitted.
//   DecodeQuiesceSweep()   — quiesce-handshake publish (review 1.4 Part 2),
//                            now driven from the JobIssuer poll loop (and the
//                            back edge itself) instead of a daemon CTA.
//
// Both are inert unless the host ran KvConfigure (d_config.decode_ctl != null
// and enabled) — bench builds and N=0 runs never enter the loop.

#include "core/shared/buffer_types.cuh"

struct DataBlock;

namespace tapid {

#ifdef __CUDACC__
__device__ bool DecodeBackEdge(DataBlock* cleaning_output,
                               uint32_t producing_pc);
__device__ void DecodeQuiesceSweep();
#endif

}  // namespace tapid

#endif  // TAPID_DECODE_LOOP_DAEMON_CUH
