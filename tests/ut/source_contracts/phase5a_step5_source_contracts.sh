#!/usr/bin/env bash
set -euo pipefail

# grep -E, not ripgrep: rg is not installed on every GPU box, and a contract gate that
# silently skips is a coverage hole that looks like a pass.

test -f include/tapid/coordination.cuh

grep -qE "REGISTER_COORD_TRIGGER" include/tapid/coordination.cuh
grep -qE "REGISTER_REQUEST_OP" include/tapid/coordination.cuh
grep -qE "REGISTER_GRANT_OP" include/tapid/coordination.cuh
grep -qE "REGISTER_COORD_PROTOCOL" include/tapid/coordination.cuh
grep -qE "REGISTER_HOST_SIGNAL" include/tapid/coordination.cuh
grep -qE "CoordUserView" include/tapid/coordination.cuh
grep -qE "HostSignalView" include/tapid/coordination.cuh

if grep -nE "switch \\(t\\)|switch \\(grant\\.type\\)|switch \\(instr\\.type\\)" src/core/device_side/daemon/coordinate_daemons.cu src/core/host_side/device_agent.cu; then
  echo "Step 5 must dissolve CoordType/host-signal switch dispatch sites" >&2
  exit 1
fi

grep -qE "g_request_ops" src/core/shared/registries.cu include/core/device_side/daemon/coordinate_daemons.cuh
grep -qE "g_grant_ops" src/core/shared/registries.cu include/core/device_side/daemon/coordinate_daemons.cuh
grep -qE "g_coord_proto" src/core/shared/registries.cu include/core/device_side/daemon/coordinate_daemons.cuh
grep -qE "g_coord_triggers" src/core/shared/registries.cu include/core/device_side/daemon/coordinate_daemons.cuh
grep -qE "g_host_signal_handlers" src/core/shared/registries.cu

grep -qE "coord-registry-test" Makefile
grep -qE -- "--case" tests/st/core/coord_registry_test.cu
grep -qE "testecho-persistent-lifecycle" tests/st/core/coord_registry_test.cu
grep -qE "oneshot-echo-reclaim" tests/st/core/coord_registry_test.cu
grep -qE "mixed-runtime-control" tests/st/core/coord_registry_test.cu

# HostActionQueue is cudaHostAllocMapped. Device-side atomic RMW instructions are
# invalid on platforms without native host atomics (issue #88); its SPSC metadata
# must use acquire-load/release-store publication instead.
if grep -nE 'local_haq->(tail|count)\.(compare_exchange|fetch_)' src/core/device_side/daemon/coordinate_daemons.cu; then
  echo "mapped HostActionQueue metadata must not use device atomic RMW" >&2
  exit 1
fi
