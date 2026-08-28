# Qwen3.6 PP concurrent work-slab scaling

## Goal

Remove the artificial two-request admission ceiling from the real-weight
Qwen3.6-27B 32+32 PP benchmark and remeasure concurrent prefill at batch counts
2, 4, 8, and 15 for 64 and 1024 input tokens.

## Capacity model

The pipeline has a per-batch local work-budget reserve peak of four slabs.
`N_WORK_SLABS=9` therefore admits only `floor(9 / 4) = 2` batches per device;
larger submitted waves mostly wait at admission. The terminal/scoreboard capacity
is 15, so an exact-capacity benchmark build uses 60 local work slabs.

The current cross-device receive-ring design parks landed slots. Its documented
invariant requires receive-ring depth to cover the budget-admitted concurrent
fan-out batches. Consequently the matching depth is 15, not the production
default of four.

These large values apply only to the pyshim and Python profiling flag sets. The
production default and unrelated executable test flag sets remain unchanged.

## Memory impact

Each work/receive slab is 68 MiB. With two active devices, one card allocates
60 local slabs plus 30 receive slabs, about 6.0 GiB. This is about 4.85 GiB more
per card than the prior 9-local/8-receive configuration and remains compatible
with the measured roughly 22.7 GiB per-card BF16 decoder weights and the L20's
44.4 GiB capacity.

## Measurement

Reuse the prior three-run serial means as the latency baseline. In one newly
built two-GPU session, run one untimed correctness warmup for each sequence
length, then submit concurrent waves of 2, 4, 8, and 15 without intervening
fetches. Preserve raw per-request submit-to-fetch latency.

Report throughput explicitly as **prefill input tok/s**:

`batch_count * input_tokens / (last_fetch_end - first_submit_start)`

This is aggregate processing of input token positions, not decode throughput;
the benchmark performs no autoregressive generation. The timing is client
end-to-end and includes request admission, queueing, and output retrieval.

## Acceptance criteria

- The pyshim reports 60 local work slabs and initializes depth-15 receive rings.
- The two-GPU route smoke test still passes.
- No work-budget starvation appears during the measured waves.
- Every wave returns the correct shape and its sampled output meets the existing
  cosine/relative-RMS thresholds.
- The new JSON records the reused serial baseline provenance, build capacity,
  raw timings, prefill input tok/s, and per-batch latency ratios.
