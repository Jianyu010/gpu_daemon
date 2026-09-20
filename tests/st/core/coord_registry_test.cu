// Phase 5a Step 5 coordination gate.
//
// Cases:
//   --case testecho-persistent-lifecycle
//   --case oneshot-echo-reclaim
//   --case expertshare-full-house
//   --case layer-arbitration
//   --case same-type-contention
//   --case mixed-runtime-control
//   --case host-signal-and-aba
//   --case segment-stop-and-unready-rearm
//
// Bring-up note: this file reuses the existing TestEcho lifecycle runner while
// Step 5 lands the full eight-case harness in the same target.
#include "coord_registry_runner.cu"
