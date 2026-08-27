# Qwen3.6 32+32 PP latency and throughput benchmark

## Goal

Measure client-observed latency and throughput of the real-weight Qwen3.6-27B
32+32 TAPID pipeline on `gpu_l20` for 64-token and 1024-token inputs.

## Method

One two-GPU session binds layers 0–31 on logical GPU0 and layers 32–63 plus
final norm on logical GPU1. Weight preparation/binding and program installation
are outside every timing window. Each sequence length receives one untimed
warmup. Serial latency is the mean of three `submit` to matching `fetch`
measurements. Concurrent waves submit 2, 4, 8, then 15 requests without an
intervening fetch and subsequently fetch them in submission order.

Wave throughput is `batch_count * tokens / (last_fetch_end - first_submit_start)`.
Per-batch latency is measured from that request's submit start until its fetch
returns; report mean, p50, p95, max, and the mean/serial-mean ratio. This is an
end-to-end client metric and intentionally includes input admission and output
readback.

## Correctness and artifacts

Inputs and expected final-norm outputs come from the pinned 64- and 1024-token
reference artifacts. Every fetch must have the expected shape; the first result
of every measured configuration is compared with the reference and must meet
the existing cosine/relative-RMS thresholds. Results, checkpoint identity,
hardware placement, and all raw per-request latencies are written to JSON.

## Constraints

- Use only `/models/Qwen3.6-27B`.
- Use the existing F32-activation/BF16-weight production path.
- Do not include model load, weight bind, warmup, or post-timing correctness work.
- Do not exceed the 15 terminal/scoreboard slots compiled into the runtime.
- Do not modify TAPID scheduling or transport behavior for the benchmark.
