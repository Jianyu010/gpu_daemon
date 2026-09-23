#!/usr/bin/env bash
set -euo pipefail

if ! grep -q 'void StopAllThreads();' include/core/host_side/device_agent.cuh; then
    echo "DeviceAgent::StopAllThreads must be callable by HostScheduler" >&2
    exit 1
fi

# The acquisition path must not reintroduce an unbounded wait: a worker that
# spins inside acquisition instead of returning to the ShouldRun() test cannot
# be shut down. The retired AcquireJob is gone; the dynamic AcquireDynamicJob
# (host/device inline in graph_orchestration.cuh) must stay a single bounded
# pop with no retry loop.
if ! awk '
  /AcquireDynamicJob\(/ { in_fn = 1 }
  in_fn && /while *\(/ { bad = 1 }
  in_fn && /^}/ { if (in_fn) exit }
  END { exit bad ? 1 : 0 }
' include/core/device_side/daemon/graph_orchestration.cuh; then
    echo "AcquireDynamicJob must be a bounded scan; the only wait is PersistentCore's ShouldRun() loop" >&2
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
' src/core/host_side/host_scheduler.cu

awk '
  /void DeviceAgent::StopAllThreads\(\)/ { in_stop_all = 1 }
  /void DeviceAgent::CreateExperts\(\)/ { in_stop_all = 0 }
  in_stop_all && /feed_stop_ = true/ && !feed_stop { feed_stop = NR }
  in_stop_all && /token_queue_cv_\.notify_all\(\)/ && !wake { wake = NR }
  in_stop_all && /\.join\(\)/ && !join { join = NR }
  END {
    if (!feed_stop || !wake || !join) {
      print "StopAllThreads must publish MoveIn stop state, wake it, then join threads" > "/dev/stderr"
      exit 1
    }
    if (!(feed_stop < wake && wake < join)) {
      print "StopAllThreads must wake MoveIn before joining any thread" > "/dev/stderr"
      exit 1
    }
  }
' src/core/host_side/device_agent.cu

# S5c/S6: the queue retry wait this used to pin is gone with the queues. The
# property survives in a stronger form — the worker's ONLY wait is its main
# loop, gated on ShouldRun(), and acquisition itself is a bounded scan with no
# retry loop to get stuck in.
if ! grep -qF 'while (ShouldRun()) {' src/core/device_side/worker/workers.cu; then
    echo "PersistentCore's poll loop must observe ShouldRun() so shutdown drains" >&2
    exit 1
fi
# #161 follow-up: the worker loop has no idle sleep. Its round touches HBM only,
# so a sleep only delays reacting to a newly unlocked list.
if ! awk '
  /__device__ void PersistentCore\(/ { in_fn = 1 }
  in_fn && /__nanosleep|PollBackoffSleep/ { bad = 1 }
  in_fn && /^}/ { in_fn = 0 }
  END { exit bad ? 1 : 0 }
' src/core/device_side/worker/workers.cu; then
    echo "PersistentCore must not sleep in its idle poll (#161)" >&2
    exit 1
fi
# Every remaining poll loop in the scheduler must be ShouldRun()-gated: with the
# queues gone these are the only places a daemon can wait, so one ungated loop
# is one that shutdown cannot drain.
if awk '
  /while *\(true\)|while *\(1\)|for *\( *;; *\)/ { bad = NR }
  END { exit bad ? 1 : 0 }
' src/core/device_side/daemon/scheduler_daemons.cu src/core/device_side/worker/workers.cu; then
    :
else
    echo "scheduler/worker poll loops must be ShouldRun()-gated, not while(true)" >&2
    exit 1
fi
# Issue #161: device code reads the HBM stop word, never the host-mapped
# stop_flag. A thread_scope_system acquire on pinned host memory from every
# thread of every CTA per round stalls the whole device (hbm_poll_bench S7).
if ! awk '
  /__device__ bool ShouldRun\(\)/ { in_fn = 1 }
  in_fn && /stop_word->load\(/ { word = 1 }
  in_fn && /stop_flag/ { flag = 1 }
  in_fn && /^}/ { in_fn = 0 }
  END { exit (word && !flag) ? 0 : 1 }
' src/core/device_side/worker/workers.cu; then
    echo "ShouldRun() must load d_config.stop_word (HBM) and must not read stop_flag" >&2
    exit 1
fi
if git grep -nE 'stop_flag->load' -- src/core/device_side/worker/workers.cu src/core/device_side/daemon/scheduler_daemons.cu \
        src/core/device_side/daemon/coordinate_daemons.cu src/core/device_side/daemon/graph_orchestration.cu include >/dev/null 2>&1; then
    echo "device code must not load the host-mapped stop_flag; use ShouldRun()" >&2
    exit 1
fi
# Stop() writes the HBM word before the host flag: the device must start
# draining before host MoveOut/ActionMonitor stop observing it.
awk '
  /^void DeviceAgent::Stop\(\)/ { in_stop = 1 }
  in_stop && /cudaMemcpyAsync\(d_stop_word_/ && !word { word = NR }
  in_stop && /h_stopFlag_->store\(1u/ && !flag { flag = NR }
  in_stop && /^}/ { in_stop = 0 }
  END {
    if (!word || !flag || !(word < flag)) {
      print "DeviceAgent::Stop() must write the HBM stop word before the host stop_flag" > "/dev/stderr"
      exit 1
    }
  }
' src/core/host_side/device_agent.cu
# Termination() stores both copies, HBM first, so a device-initiated stop still
# stops every device loop AND the host threads.
awk '
  /__device__ void Termination\(/ { in_fn = 1 }
  in_fn && /stop_word->store\(1u/ && !word { word = NR }
  in_fn && /stop_flag->store\(1u/ && !flag { flag = NR }
  in_fn && /^}/ { in_fn = 0 }
  END {
    if (!word || !flag || !(word < flag)) {
      print "Termination() must store the HBM stop word, then the host stop_flag" > "/dev/stderr"
      exit 1
    }
  }
' src/core/device_side/daemon/scheduler_daemons.cu
if grep -qF '|| drain_head != h_hmq_->head.load(cuda::memory_order_acquire)' src/core/host_side/device_agent.cu; then
    echo "ActionMonitor must not wait for HMQ drain convergence after stop_flag is set" >&2
    exit 1
fi
if grep -qF 'CUDA_CHECK(cudaStreamSynchronize(action_stream_));' src/core/host_side/device_agent.cu; then
    echo "ActionMonitor stream wait must be stop-aware; use cudaStreamQuery polling" >&2
    exit 1
fi
