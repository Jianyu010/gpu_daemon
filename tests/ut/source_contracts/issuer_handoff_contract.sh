#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$root"

rg -q 'source_epoch' include/core/shared/auxiliary.cuh
rg -q 'source_epoch\.fetch_add' src/core/device_side/daemon/scheduler_daemons.cu
rg -q 'kSourceEpochFallbackPolls' src/core/device_side/daemon/scheduler_daemons.cu

if ! awk '
  /ready_blocks\[r\]->status\.store\(B_READY/ { publish = NR }
  publish && /source_epoch\.fetch_add/ { signal = NR; exit }
  END { exit !(publish && signal && publish < signal) }
' src/core/device_side/daemon/scheduler_daemons.cu; then
  echo "issuer handoff: source epoch must follow local B_READY publication" >&2
  exit 1
fi

echo "issuer_handoff_contract: OK"
