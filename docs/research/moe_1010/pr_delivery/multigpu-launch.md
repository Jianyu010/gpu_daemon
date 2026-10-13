# fix(runtime): prepare all peers before launching persistent kernels

Complete CUDA lazy module preparation on all devices before launching any persistent worker. Reject unsupported direct-P2P fabrics before allocation, surface launch failures through the shim, and close a partially launched Python session before releasing borrowed tensor storage.

This patch is one part of the October 13 delivery. Its immediate predecessor is the PR base, so its diff contains only this patch. Merge in the listed stack order; the stack ultimately targets `codex/issue188-ep` (existing draft #193).

## Validation boundary

The frozen combined implementation was validated on real A800 GPUs before these review branches were split. Its immutable source is [`98e1004`](https://github.com/BESTTOOLBOX/gpu_daemon/tree/98e10045d5660e38b91f5b8c0cb776bccd793593). Those GPU results describe the complete stack, not an independently GPU-tested intermediate PR. The delivery checkout is on macOS; CUDA compilation and GPU reruns are unavailable here. Eight-GPU validation remains pending.

Frozen evidence: [GPU acceptance](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/NIGHT_20261012.md)

CPU checks for this scope: `python -m pytest -q tests/ut/python/test_launch_failure.py tests/ut/python/test_bench_session_load_model.py`. Per-branch results are recorded in the PR body.

Every multi-GPU Session, including dense TP/PP, requires mutual direct CUDA P2P because coordination metadata also contains peer pointers. A fabric without peer access has no host-staged fallback. Check `nvidia-smi topo -m` and `torch.cuda.can_device_access_peer` for the selected ranks; initialization reports the failing pair before allocation.
