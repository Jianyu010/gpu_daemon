# Precision PR necessity and prefill cost experiment

Date: October 13, 2026 (Asia/Shanghai). Current review-stack head:
`7cb27b743abe75ab74adb41277d2276c0af60ce3`. Its native Makefile/include/src/models
manifest matches the previously verified combined version at
`3dd4f0bb8cb30e97b41a02a0e2a8712ee7adff80348d6a5fd3a7ccc44d18f766`.

Questions: Can MoE slot/accumulation order alone meet the existing numerical
gate? Are the GDN and full-attention changes necessary? What is their prefill
latency and WorkerOP body-time cost?

The precision PRs being examined are #216 normalization/router, #217 GDN
operands/projection, #218 GDN chunk recurrence, #219 full attention, #220 FFN,
#221 ordered expert combine and #222 top-k tie ordering. Other runtime/EP
functionality remains fixed. No upstream PR or posted code branch is edited
by this experiment.

## Platform and oracle

Use only physical GPU3, A800 80GB PCIe, UUID
`GPU-a5cde4be-5c7b-eaf0-a2a6-3602e57d808d` on the existing authorized server.
Other GPUs contain unrelated jobs and are left alone. CUDA_VISIBLE_DEVICES
maps this device to logical0. Eight-A100 validation is a different scope.
CUDA 12.6 / CCCL 12.9.27 / torch2.6.0+cu124 / transformers5.14.1, TF32 disabled.
Real pinned Qwen3.5-122B-A10B weights and the existing FP32 streamed HF oracle.

Every new variant uses fresh complete W80/rows10240/B15/max-devices8 profiler
builds, timeline tracing disabled, and the same runtime quota/slab/ring settings.
Native source, library, build flags, logs, reference hashes and raw outputs are
sealed. The control uses the unmodified posted Python harness with an existing
sealed native library whose source is identical. The independent-switch FULL
variant is rebuilt and rerun to check the experiment itself preserves behavior.

## Independent switches

The existing MOE_HF_FFN switch also controls router shared-gate arithmetic,
top-k ties, probability-order slots and the actual expert matrix reductions.
Enabling it and calling that "combine only" would be a confounded experiment.
An isolated source copy adds two compile switches, leaving defaults equivalent:

- ABLATION_MOE_ORDER changes only whether probability-order route slots are
  preserved. EP_SUM_PREFIX independently selects the four-accumulator prefix.
- ABLATION_EXPERT_FFN changes only the routed/shared expert GateUp/Down bodies.
  Router shared-gate and top-k arithmetic continue to follow MOE_HF_FFN.

The exact source patch is saved on the server as `ablation_switches.patch`.
It does not enter the PR stack. FULL has both switches=1. The router5
comparisons retain #216's shared normalization/router improvements, including
the GDN gated-normalization path. Therefore "no_gdn" means removing #217/#218,
not removing every normalization change that happens to execute in a GDN layer.
The router0 order-only variant additionally uses the older normalization/router
paths; results must distinguish these two definitions of "only combine".

| Variant | GDN operands | GDN chunk | FA operands | Expert FFN | Router HF shared/ties | Probability order / prefix | Router mode |
|---|---:|---:|---:|---:|---:|---|---:|
| full | 1 | 1 | 1 | 1 | 1 | 1 / 8 | 5 |
| order_only_router5 | 0 | 0 | 0 | 0 | 0 | 1 / 8 | 5 |
| order_only_router0 | 0 | 0 | 0 | 0 | 0 | 1 / 8 | 0 |
| legacy_router5 | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 5 |
| no_gdn_operands | 0 | 1 | 1 | 1 | 1 | 1 / 8 | 5 |
| no_gdn_chunk | 1 | 0 | 1 | 1 | 1 | 1 / 8 | 5 |
| no_gdn | 0 | 0 | 1 | 1 | 1 | 1 / 8 | 5 |
| no_attention | 1 | 1 | 0 | 1 | 1 | 1 / 8 | 5 |
| no_expert_ffn | 1 | 1 | 1 | 0 | 1 | 1 / 8 | 5 |
| no_combine | 1 | 1 | 1 | 1 | 1 | 0 / 0 | 5 |

For router0 the row-based router does not call the warp HF tie implementation;
the table describes switch intent and the recorded compilation paths, not a
claim that disabled router fixes remain active there.

## Numerical protocol

Propagate actual native outputs through all 48 layers with fresh per-layer
CUDA processes. Only the initial checkpoint embedding is an HF input; do not
inject HF intermediate hidden states, golden expert IDs or substitute native
outputs. T4/32/64/1024, two repeats. Every layer and final norm must be finite
and pass the original every-element atol=.01/rtol=.01. Saved repeat bytes must
be identical. Record router set/order differences separately.

For an ablation, stop at the first actual finite/tolerance/repeat failure,
retaining its raw outputs, exact layer and errors. Then continue the failed
input length and T1024 to layer48/final norm, using those actual native outputs,
so both first-layer failure and actual final error are available. Non-failing
short lengths remain explicitly partial for rejected variants. No final error
is invented and the failed original gate is never turned green. Router differences
alone do not stop the run: this avoids confusing a changed expert order with
an already failed elementwise accuracy gate. FULL and any successful ablation
must finish all layers and final norm. The unmodified control also gets an
independent saved-file versus reference SHA256 audit.

## Performance protocol

Do not time the fresh-process streamed test as inference latency. After all
builds, run resident **first-four-layer native prefill** plus two isolated mixer
microbenchmarks (GDN L0 and attention L3) at T64 and T1024, on the same GPU.
Setup, checkpoint transfer, graph installation and two warmups are excluded.
Seven profile-off submit/fetch measurements in each of three fresh processes
give 21 samples per variant/test/length. Variant order is randomized per round
with a recorded seed; token order alternates. Record clocks/power/temperature.

The whole four-layer request starts from the identical checkpoint embedding
and propagates native states internally. Mixer microbenchmarks use identical
fixed stage inputs: embedding for GDN, saved HF L2 residual for attention. This
stage-input reuse is ONLY for fair operator timing, not numerical propagation
acceptance. Keep microbenchmarks and whole-request results separate.

Capture one additional explicit mode3 WorkerOP window per test/length/process.
Require body sample counts to equal job counts (sample rate1) and profiling to
preserve output bytes. Per-operator time is the SUM of worker body durations;
it is not kernel residence, elapsed GPU wall time or Nsight utilization.
Report these profiled body costs separately from profile-off host wall latency.

The standard Session.fetch path materializes millions of Python floats and then
constructs a Torch tensor. Its T1024 wall time can hide operator differences.
Therefore a second three-round timing suite covers FULL, GDN-off and
attention-off through the public C ABI: tapid_fetch writes into preallocated
contiguous CPU F32 tensors, with no Python list/tensor construction inside the
timing window. Inputs, kernels, warmups, numerical checks and output byte checks
are unchanged. This is a benchmark helper only; production Session is not edited.
`native_latency/` records these native submit-to-fetch measurements independently.

Failed-accuracy variants may still have measurable speed. Their timing does
not establish equal-quality acceleration. Accuracy is the gate for recommending
a smaller PR set. Resident48 latency, tokens-out quality and eight-GPU timing
are outside this experiment's performance scope.

## Evidence paths

Server root: `/datapool/BESTTOOLBOX/gpu-daemon/data/results/precision_ablation_20261013/`.
`full_control/` is the unmodified harness, `builds/` contains fresh sealed
libraries/logs, `accuracy/` contains ablation reports/raw F32 outputs, and
`performance/round-N/` contains 21-sample warm benchmark reports. `suite.json`
and `benchmark_suite.json` preserve running/completed/failed states.
Local report and figures will be produced after these gates finish.
