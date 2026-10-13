# Original simulation method on real GPUs

> Frozen validation: BESTTOOLBOX/gpu_daemon@98e1004, including Jianyu development snapshot 7dd5cfc.
> These are combined-stack GPU results from before dense decode merge b88f89b (PR #201).
> The split review heads have CPU checks; CUDA/GPU reruns and eight-GPU validation remain pending.

The real-device runner is `tests/st/real_weights/qwen35_122b_sim_help_timeline.py`.
Its policy adapter imports **the existing `HelpManager`**, rather than replacing
its choices with the newer hottest-expert/EWMA controller.

## Policy that is preserved

The committed implementation in `scripts/research/eplb_sim/tapid_sim.py` is the
authority. Some introductory comments describe an older per-expert threshold;
the executable `HelpManager.step` uses the following rules:

1. Aggregate observed routed-token counts across all resident MoE layers.
2. Mean load is the total divided by the fixed number of physical ranks.
3. A requester above `1.5 * mean` selects its **least-busy unhelped** expert,
   ordered by `(token_count, layer, expert)`. It requests at most once per step.
4. A provider at or below the mean volunteers in ascending rank order, subject
   to its **global pool capacity across layers**, not one pool per layer.
5. Helped keys route **exclusively** to the provider. Original base tensors
   stay allocated, while their binding/map entries are hidden.
6. All of a requester's help sessions retract when its effective load drops
   below `0.8 * mean`. Pending requests have a 50 ms TTL.

The adapter converts actual native dispatch histograms back to their original
primary owners, as expected by the simulation. It replaces the simulator's
7 ms transfer delay with actual CUDA copy and publication completion. No
simulated transfer or compute durations are used in a hardware report.

The simulation's effective-load calculation subtracts redirected tokens from
requesters but does not add them to providers. This behavior is intentionally
preserved for parity. It is a limitation of the existing policy, and these
experiments must not be presented as proof of globally optimal balancing.

## Hardware adaptation and lifetime rules

The current server uses one base GPU and one prestarted helper. Every resident
layer has all 256 primary experts on the base. The helper starts with no bound
expert and has an explicitly HBM-capped shared pool. This is a base-plus-helper
placement, an explicit input to the original help algorithm; the simulator's
default uniform initial placement spans its full physical world.

GateUp and Down storage is preallocated before persistent kernels launch.
Dense descriptors are replicated to the prestarted helper to satisfy the
existing submit readiness guard. The mixer group still contains only rank 0;
an unbound helper executes no mixer/router or expert bodies in the baseline.
Each request finishes fetching before the host changes placement. For a grant,
both matrices are copied through CUDA P2P, completion is awaited, the provider
is bound, and then the primary is hidden. No request is submitted during these
separate rank publications. On retraction, the primary is restored before the
provider is cleared and drained. A slot is never overwritten while published.

This is **publication between fetched requests in a fixed world**. It does not
implement a new runtime member joining a running communicator, globally atomic
publication under concurrent submission, or global repartitioning of all base
experts. Those require additional protocols and separate validation.

End-of-run cleanup is explicitly labelled `retracted`. It checks restoration
and freed pool slots; it is not evidence that the load threshold automatically
triggered retraction in that workload. Automatic threshold logic is enabled,
and earlier controller-based automatic retraction results remain separate.

## Timeline and utilization definitions

Build with `--worker-timeline`. Native event 32/33 records the actual begin/end
of each WorkerOP body, after the body has completed. Existing trace ABI and
existing event IDs remain unchanged. A 65,536-record diagnostic ring is used.
The parser rejects wrap, missing pairs, unknown operations, negative durations,
and disagreement between interval sums and the existing aggregate profiler.

Every GPU row has one thin lane for each persistent worker. The horizontal
colored rectangles are actual OP bodies; colors identify Router, GateUp,
Down, scan, normalization, projection, and EP operations. Blue means the
worker is outside a measured WorkerOP body. It can include scheduling, queue
wait, or control overhead; it is not a claim that the hardware SM is asleep.
`|` marks the first observed OP of a layer and `||` marks a measured request
step boundary. This runner uses independent prefill requests, not autoregressive
decode steps. Overlap is retained in the raw per-worker intervals.

For each GPU, **WorkerOP utilization = sum(body nanoseconds) /
(worker count * that GPU's explicit capture duration)**. Layer metrics use
the observed layer execution window. GPU clocks are calibrated to host
monotonic time with conservative bounds, retained in the reports. The figure
uses the center of those bounds. It shows separate request panels; CPU control
time between panels is omitted and is recorded in `control_events.jsonl`.

## Reproduction

Use the project environment and GPU UUID mapping from `PROJECT_STATUS.md`,
verify available HBM, then build in a fresh directory:

```sh
python scripts/research/moe_1010/build_profile_library.py \
  --build-dir build-real-help-timeline --workers 32 --max-tokens 640 \
  --token-buffers 4 --router-accum 5 --worker-timeline \
  --gdn-hf-operands --gdn-hf-chunk --fa-hf-operands --moe-hf-ffn \
  --cccl-include ../toolchain/cccl/nvidia/cuda_cccl/include

python tests/st/real_weights/qwen35_122b_sim_help_timeline.py \
  --checkpoint ../data/Qwen3.5-122B-A10B --reference-dir ../data/reference4 \
  --lib build-real-help-timeline/libtapid_profile_py.so \
  --clock-lib ../src/build-mixed-640-b2/libmoe_clock_probe.so \
  --gpus 0 1 --physical-gpu-labels 3 2 --base-ranks 1 \
  --layers 4 --tokens 64 --pool-slots 16 --help-steps 4 --repeats 2 \
  --output-dir ../data/results/new-real-help-timeline

python scripts/research/moe_1010/plot_worker_timeline.py \
  --results ../data/results/new-real-help-timeline \
  --output ../data/results/new-real-help-timeline/figures
```

The plotter needs Matplotlib. Select the arithmetic candidate from the pinned
run/build report; a successful help/EP gate is separate from full48 precision.
The grouped-expert arithmetic option selects `EP_SUM_PREFIX=8` automatically.
See [the precision method and backend diagnosis](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/PRECISION_20261013.md).

## Eight-card validation handoff

These commands are recipes, **not eight-card results**. On an isolated set of
eight mutually P2P GPUs, first run the existing four-layer `--mode ep8` gate:

Expose the allocated eight GPUs before running these commands; the current
server's two-UUID visibility setting must be replaced. For physical devices
0–7 in PCI order:

```sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
```

```sh
python tests/st/real_weights/qwen35_122b_g2_multi.py \
  --mode ep8 --gpus 0 1 2 3 4 5 6 7 \
  --checkpoint ../data/Qwen3.5-122B-A10B --reference-dir ../data/reference4 \
  --lib build-real-help-timeline/libtapid_profile_py.so \
  --token-lengths 4,32,64 --repeats 2 --work-slabs 16 \
  --report-path ../data/results/new-ep8-short.json
```

For original-method help with the existing T64 reference, use **two base
ranks plus one helper** on three of the allocated GPUs. Each layer has 128
primary experts per base rank; the helper's global pool is 16 entries.
Applying the original policy to tonight's measured counts gives loads
`[1061, 987, 0]` and an overload threshold of `1024`, so it requests help.
This is a CPU policy prediction, not a three-card execution result.
The [prediction report](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/evidence/night_20261012/eight-card-policy-prediction-v12.json)
replays the original manager against final v12 native baseline histograms.

The same measured counts with four base ranks plus one helper give
`[568, 522, 493, 465, 0]`, below the `614.4` threshold. That workload correctly
requests no help. Larger base groups require a different real workload and a
matching independently generated reference to demonstrate a hotspot. Do not
lower the threshold or fabricate counts to make the demo trigger.

```sh
python tests/st/real_weights/qwen35_122b_sim_help_timeline.py \
  --gpus 0 1 2 --base-ranks 2 --layers 4 --tokens 64 \
  --pool-slots 16 --help-steps 4 --repeats 2 \
  --checkpoint ../data/Qwen3.5-122B-A10B --reference-dir ../data/reference4 \
  --lib build-real-help-timeline/libtapid_profile_py.so \
  --clock-lib ../src/build-mixed-640-b2/libmoe_clock_probe.so \
  --output-dir ../data/results/new-two-plus-one-help
```

For T1024/full48, first build a separate rows=10240 library and measure HBM
fit on every rank. Do not enable dense per-job timeline on a small ring for
long-sequence full48; use aggregate profiling or a larger dedicated capture.
Then run `qwen35_122b_full48.py --gpus 0 1 2 3 4 5 6 7` with the pinned
48-layer reference and two repeats per origin. Resident EP8 remains pending
even after a streamed one-card numerical gate passes.

Use four token buffers for the eight-rank long build rather than the current
single-card B15 diagnosis build. With work-slabs=9 and recv-ring-depth=1,
the fixed pool uses `(2*4 + 9 + 8*1)` carrier blocks per rank. Add actual
dense/shared/routed weights, module memory, and allocator headroom before
launching. Eight-card full48 is not established by the streamed single-card
diagnosis.

```sh
python scripts/research/moe_1010/build_profile_library.py \
  --build-dir build-ep8-long --workers 80 --max-devices 8 \
  --max-tokens 10240 --token-buffers 4 --router-accum 5 \
  --gdn-hf-operands --gdn-hf-chunk --fa-hf-operands --moe-hf-ffn \
  --cccl-include ../toolchain/cccl/nvidia/cuda_cccl/include
python tests/st/real_weights/qwen35_122b_full48.py \
  --gpus 0 1 2 3 4 5 6 7 --checkpoint ../data/Qwen3.5-122B-A10B \
  --reference-dir ../data/reference48 --lib build-ep8-long/libtapid_profile_py.so \
  --token-lengths 4,32,64,1024 --repeats 2 --work-slabs 9 --recv-ring-depth 1 \
  --report-path ../data/results/new-full48-ep8.json
```
