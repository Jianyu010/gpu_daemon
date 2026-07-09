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
' src/device_agent.cu

if ! grep -qF 'while (ShouldRun() && n_retry <= retry_limit)' src/workers.cu; then
    echo "worker queue retry waits must observe ShouldRun() before shutdown" >&2
    exit 1
fi
if ! grep -qF 'while (ShouldRun() && temp.ready.load(cuda::memory_order_acquire) == 0)' src/workers.cu; then
    echo "worker queue ready waits must observe ShouldRun() before shutdown" >&2
    exit 1
fi
if ! grep -qF 'while (ShouldRun() && n_retry <= retry_limit)' src/scheduler_daemons.cu; then
    echo "scheduler queue retry waits must observe ShouldRun() before shutdown" >&2
    exit 1
fi
if ! grep -qF 'if (!ShouldRun()) return false;' src/scheduler_daemons.cu; then
    echo "scheduler queue publish waits must bail out when shutdown starts" >&2
    exit 1
fi
if grep -qF '|| drain_head != h_hmq_->head.load(cuda::memory_order_acquire)' src/device_agent.cu; then
    echo "ActionMonitor must not wait for HMQ drain convergence after stop_flag is set" >&2
    exit 1
fi
if grep -qF 'CUDA_CHECK(cudaStreamSynchronize(action_stream_));' src/device_agent.cu; then
    echo "ActionMonitor stream wait must be stop-aware; use cudaStreamQuery polling" >&2
    exit 1
fi
