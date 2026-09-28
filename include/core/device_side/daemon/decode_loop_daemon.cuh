#ifndef TAPID_DECODE_LOOP_DAEMON_CUH
#define TAPID_DECODE_LOOP_DAEMON_CUH

// Decode-loop daemon (issue #190 decode design §3.2). Two device entry points:
//
//   DecodeLoopDaemon()        — omni_entry role 6: the GPU self-loop state
//                               machine. Polls the per-slot mailbox the
//                               terminal publish seam writes, and feeds the
//                               sampled token back into the model through a
//                               terminal-input block — the same door the host
//                               DrainTokenQueue uses — so a decode step never
//                               touches PCIe.
//   NotifyDecodeLoopTerminal— called from the cleanup CTA's terminal publish
//                               seam (scheduler_daemons.cu, #164 publish site):
//                               records done_token and bumps done_gen for the
//                               slot the published [T,2] block belongs to.
//
// Both are inert unless the host ran KvConfigure (d_config.decode_ctl != null
// and enabled) — bench builds and N=0 runs never enter the loop.

#include "core/shared/buffer_types.cuh"

struct DataBlock;

namespace tapid {

#ifdef __CUDACC__
__device__ void DecodeLoopDaemon();
__device__ void NotifyDecodeLoopTerminal(DataBlock* cleaning_output);
#endif

}  // namespace tapid

#endif  // TAPID_DECODE_LOOP_DAEMON_CUH
