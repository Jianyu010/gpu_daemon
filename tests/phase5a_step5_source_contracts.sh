#!/usr/bin/env bash
set -euo pipefail

test -f include/tapid/coordination.cuh

rg -q "REGISTER_COORD_TRIGGER" include/tapid/coordination.cuh
rg -q "REGISTER_REQUEST_OP" include/tapid/coordination.cuh
rg -q "REGISTER_GRANT_OP" include/tapid/coordination.cuh
rg -q "REGISTER_COORD_PROTOCOL" include/tapid/coordination.cuh
rg -q "REGISTER_HOST_SIGNAL" include/tapid/coordination.cuh
rg -q "CoordUserView" include/tapid/coordination.cuh
rg -q "HostSignalView" include/tapid/coordination.cuh

if rg -n "switch \\(t\\)|switch \\(grant\\.type\\)|switch \\(instr\\.type\\)" src/coordinate_daemons.cu src/device_agent.cu; then
  echo "Step 5 must dissolve CoordType/host-signal switch dispatch sites" >&2
  exit 1
fi

rg -q "g_request_ops" src/registries.cu include/coordinate_daemons.cuh
rg -q "g_grant_ops" src/registries.cu include/coordinate_daemons.cuh
rg -q "g_coord_proto" src/registries.cu include/coordinate_daemons.cuh
rg -q "g_coord_triggers" src/registries.cu include/coordinate_daemons.cuh
rg -q "g_host_signal_handlers" src/registries.cu

rg -q "coord-registry-test" Makefile
rg -q -- "--case" tests/coord_registry_test.cu
rg -q "testecho-persistent-lifecycle" tests/coord_registry_test.cu
rg -q "oneshot-echo-reclaim" tests/coord_registry_test.cu
rg -q "mixed-runtime-control" tests/coord_registry_test.cu
