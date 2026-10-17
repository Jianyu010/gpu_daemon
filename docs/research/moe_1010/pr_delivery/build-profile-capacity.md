# Consistent deployment profile capacity overrides

`PROFILE=a100` previously supplied fixed worker and token-pool macros while
explicit `WORKERS`, `MAX_TOKENS` and `TOKEN_BUFFERS` did not consistently
override those defaults. Resolve profile defaults first, then use the same
effective capacities in all build flags and ABI headers. Preserve the legacy
`N_WORKERS`, `TAPID_WORKERS_PER_DEVICE` and `TAPID_N_TOKEN_BUFFER` aliases.

This independent patch targets `vllm_qwen3-6-27B_dev` at dense decode merge
`b88f89b`. It changes only Makefile capacity resolution, worker/token capacity
aliases and bounds, and their five Makefile configuration tests. It preserves
the existing device count, carrier width, decode ABI, KV cache and CUDA bodies.

Validation: all five Makefile configuration tests run on the actual target
checkout. CUDA compilation and GPU validation of this new head remain pending.
The earlier frozen MoE GPU results do not validate this newer dense decode tree.
