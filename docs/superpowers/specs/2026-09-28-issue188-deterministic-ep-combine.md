# Deterministic EP combine

Dispatch stamps the original router slot into `DestRoute.kv_loc`. Expert and
return transport preserve it. The window maps each arrival to a distinct
`(sequence, token position, slot)` before worker execution. Consume stores the
weighted vector; emit sums slots in ascending order. The existing consume/emit
completion fence prevents a read before all writes complete.

Vectors occupy tightly packed floats at `(token * R + slot) * N + column` in
the retained slab, independent of its physical row stride. Capacity is checked
in uint64 against `N_ROWS_BUFFER * token_col_cap`. At N=3072 and R=10,
2048 tokens need 240 MiB, within the existing 810 MiB slab. No additional slab
is allocated. Metadata stays token-indexed. Each window uses a separate
10240-by-9 uint32 membership bitmap (360 KiB) to reject duplicate slots.

The EP core SOP kind selects this layout. Other combine SOPs retain their
store/accumulate layout. Every arrival validates its declared slot count,
slot ordinal and consistent sequence length. The count is uniform within a
window. Fresh sequence membership is cleared before placement; payload storage
needs no initialization because each slot is written exactly once before emit.

Primary GPU verification: core regression 9/9, with cancellation-sensitive
values, eight arrival permutations, split batches and invalid ranges. Four-layer
Qwen output and all mixer/MoE prefixes are byte-identical across five repeats
at 4, 32, 64 and 1024 tokens. This norm-plus-combine build still has the independent
1024-token router-accumulation accuracy failure. Results are recorded in
`docs/results/issue188-primary-0927/deterministic-norm.json`.
