#!/usr/bin/env bash
set -euo pipefail

if ! grep -q 'void StopAllThreads();' include/device_agent.cuh; then
    echo "DeviceAgent::StopAllThreads must be callable by HostScheduler" >&2
    exit 1
fi

awk '
  /void HostScheduler::Shutdown\(\)/ { in_shutdown = 1 }
  /bool HostScheduler::StartIpcServer/ { in_shutdown = 0 }
  in_shutdown && /agents_\[i\]->Stop\(\)/ && !stop { stop = NR }
  in_shutdown && /agents_\[i\]->StopAllThreads\(\)/ && !join { join = NR }
  in_shutdown && /agents_\[i\]\.reset\(\)/ && !reset { reset = NR }
  END {
    if (!stop || !join || !reset) {
      print "Shutdown must stop, join, then reset all DeviceAgents" > "/dev/stderr"
      exit 1
    }
    if (!(stop < join && join < reset)) {
      print "Shutdown must join all DeviceAgent threads before any reset/free" > "/dev/stderr"
      exit 1
    }
  }
' src/host_scheduler.cu
