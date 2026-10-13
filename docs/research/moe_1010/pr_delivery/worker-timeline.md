# feat(profile): trace actual per-layer WorkerOP intervals

Emit begin/end events from actual CTA WorkerOP bodies into an opt-in 65536-record ring. Take layer identity from the installed program rather than a reusable cohort cache. Decode paired intervals with clock uncertainty, reject wrap/loss, and render GPU-by-time rectangles with task colors, blue waits, layer and step boundaries.

This patch is one part of the October 13 delivery. Its immediate predecessor is the PR base, so its diff contains only this patch. Merge in the listed stack order; the stack ultimately targets `codex/issue188-ep` (existing draft #193).

## Validation boundary

The frozen combined implementation was validated on real A800 GPUs before these review branches were split. Its immutable source is [`98e1004`](https://github.com/BESTTOOLBOX/gpu_daemon/tree/98e10045d5660e38b91f5b8c0cb776bccd793593). Those GPU results describe the complete stack, not an independently GPU-tested intermediate PR. The delivery checkout is on macOS; CUDA compilation and GPU reruns are unavailable here. Eight-GPU validation remains pending.

Frozen evidence: [GPU acceptance](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/NIGHT_20261012.md)

CPU checks for this scope: `git diff --check; python -m py_compile python/tapid/bench/moe_worker_timeline.py scripts/research/moe_1010/plot_worker_timeline.py`. Per-branch results are recorded in the PR body.

The frozen capture contains 293748 complete native intervals with no unmatched pairs or ring wrap. The sum of interval durations exactly matches aggregate WorkerOP body time for every captured window.

Review correction: compiled N_TRACE is exported at ABI index 26, and both trace readers size from that library value. Worker body stores end in a device fence. Capture only after every request is fetched and the explicit Window is closed; a live read is a best-effort snapshot, not an atomic commit cursor. Full/wrapped, missing, duplicate, unpaired or inconsistent records are rejected. Python plotting is under `python/tapid/bench/qwen35/plot_worker_timeline.py`; `Session.read_worker_intervals` supplies capacity and invokes the tested decoder.
