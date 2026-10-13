# EP verification — primary-run evidence

These results were launched and inspected by primary Codex, using only queued
`gpu run` on gpu_node. HP-laptop prepares patches; its reports are not acceptance.

## Baseline

Production source: `1a472a4f63d949332af233b0716c60b3078ddb3b` (PR head
`efdaecf` adds documentation only). Original library provenance is in
`baseline-provenance.txt`. The second run used a fresh isolated build:

```
make -j4 tapid-pyshim MODEL=qwen3_5_122b_moe ARCH=sm_89 NVCC=/usr/local/cuda/bin/nvcc
```

Actual commands/compiler flags are in `clean-baseline-build.log`; Makefile
defaults in the JSON are not build provenance. Fresh library SHA-256:
`6debfdab321b3769b2cf540518f868c8743ac87147a8dd082fa775b935d50470`.

Five repeats per token length, four-layer model, nine work slabs, quota one.
Reference directory: `/data/ljy/g2_1/qwen35-122b-4layer-reference-20260925`.
Tolerance is element-wise `atol=0.01, rtol=0.01`; relative RMS is diagnostic.

| Tokens | First run relative RMS | First run mismatches | First run repeat identity | Fresh-build unique final hashes / 5 |
|---|---:|---:|---|---:|
| 4 | 0.01578695 | 2068 | FAIL | 2 |
| 32 | 0.00631024 | 2177 | FAIL | 1 |
| 64 | 0.01017218 | 8990 | FAIL | 4 |
| 1024 | 0.00919906 | 89263 | FAIL | 5 |

Small-prompt variation is intermittent: the 32-token second run did not reproduce
it. One equal set of repeats is not evidence of determinism. Layer-0 mixer was
byte-identical at all lengths in the prefix scan. Layer-0 MoE varied at 64 and
1024; later prefixes varied even at 4/32. Full JSON is retained in
`baseline.json` and `baseline-bytes.json`; raw outputs remain on gpu_node at
`/data/ljy/issue188/primary-0927/baseline-bytes.raw/`.

## Verified source findings

- EP combine uses arrival-order FP32 `atomicAdd`. Dispatch/return scatter also
  permutes rows through atomic cursors. Stable logical contribution identity is
  required through transport and the window before a fixed reduction order can
  solve both within-block and cross-card ordering.
- Activation storage on this path is F32. The loader nevertheless computes
  zero-centered RMSNorm's `float(weight)+1` then rounds back to BF16, unlike the
  HF FP32 reference. Direct CPU checkpoint inspection found changed effective
  scales in 2953/3072 layer-0 input norm entries, 2830/3072 layer-3 input norm
  entries, and 1313/3072 final norm entries. Maximum rounding errors were
  0.00390625, 0.00390625 and 0.0078125 respectively.
- The new norm regression fails against the old loader (2 failed, 1 passed),
  and the loader regressions pass with FP32 scales. GPU results below isolate
  the remaining router failure independently.
- Host `RouteToDevice` ignores mixer masks for non-TP requests; AFD requires
  mixer-aware input placement. A single-origin EP smoke does not certify DP-attn.

## Review corrections

The initial HP verification helper used numeric equality while claiming byte
identity, and its aggregate verdict omitted accuracy/prefix failures. Primary
corrected these and verified signed-zero, NaN and repeatable-but-inaccurate cases
(3 CPU tests passed). Raw output hashes and raw F32 files are now retained.

The router unit checked its reference slot encoding instead of the device's.
Primary changed it to compare GPU expert/payload IDs exactly, reject non-finite
output, and expose a worker-body rejection. Multi-card harness review also found
duplicate K2 submits and inaccessible K2/redeploy branches; these are corrected.
A device timeline check was subsequently added to distinguish pending host
requests from genuinely overlapping device admissions.

## Current acceptance (September 28, primary-run)

All GPU jobs below used queued `gpu run`. Initial four-layer runs use the clean
library SHA-256 `67c53ba259bee5306d2528d41803f37ea618c1577f210650ac2bb4d2be4655eb`.
The build recipe is `make -B -j4 tapid-pyshim MODEL=qwen3_5_122b_moe ARCH=sm_89
NVCC=/usr/local/cuda/bin/nvcc`; compiler output is `clean-final-build.log`.
Tolerance remains element-wise `atol=0.01, rtol=0.01` and every output must be
finite and byte-identical across repeats. These are hidden-state comparisons,
not generation or performance claims.

| Check | Observed result | Evidence |
|---|---|---|
| Single card, 4/32/64/1024 tokens | PASS, five repeats; all 32 mixer/MoE prefix cases also pass five repeats | `final-single.json` |
| Fresh process, all four lengths | PASS, five repeats; final hashes equal the first process | `final-fresh.json` |
| EP2, both mixer origins | PASS, three repeats/origin/length; hashes equal single card | `final-ep2.json` |
| EP2 skew, all routed experts on GPU0 | PASS, both origins/all lengths, three repeats; zero mismatches | `final-ep2-skew.json` |
| K2 paired sequences | Numerical/byte checks PASS for all pairs; initial report did not prove overlap | `final-k2.json` |
| K2 with device timelines | Overlap and numerical PASS for 32+64 and 1024+1024, three cohorts each. Other pairs serialized; strict all-case overlap aggregate FAIL | `k2-traced.json` |
| Same-session single → EP2 → AFD 1A+1F | PASS at 4/32/64/1024 tokens, three repeats per origin; all 48 raw hashes and actual feed origins audited | `redeploy-all-lengths.json`, `redeploy-all-lengths-audit.json` |
| EP4, all four mixer origins | PASS, three repeats/origin/length; zero mismatches | `final-ep4.json` |
| Fresh AFD 1A+1F | PASS all four lengths, three repeats; clearing expert-only rank rejects submission | `accepted-afd-1a1f.json` |
| Fresh AFD 2A+2F | PASS both mixer origins/all lengths, three repeats; clear/reject regression passes | `accepted-afd-2a2f.json` |
| Full 48 layers on EP4 | Bitwise PASS all lengths/origins; numerical PASS 4/32/64, FAIL 1024 (relRMS 0.0207023) | `final-full48.json` |
| Full 48 layers on AFD 1A+3F | All 12 outputs finite and byte-identical per length; numerical PASS 4/32/64, FAIL 1024 (relRMS 0.0207023); actual origin 0 audited | `afd1a3f-full48-9.json`, `afd1a3f-full48-9-cpu-audit.json` |

Final relative RMS at 4/32/64/1024 tokens is respectively
2.7441e-6 / 2.2506e-6 / 2.1639e-6 / 2.0803e-6; **zero element-wise mismatches**.
Actual feed logs show 12 requests from each EP2 mixer and all K2 requests from
origin 0. K2 timeline evidence uses BudgetAdmit/Terminal timestamps on origin 0,
not submit/fetch timing. The strict timeline run remains failed because 4+32,
64+1024 and 1024+4 did not overlap; their numerical results are not disputed.

CPU suite: 285 passed, 7 skipped. Router GPU regression: 9/9. Deterministic
combine GPU regression: 9/9. Host pipeline: 21/0 **with device gate skipped**;
host lowering/routing: 66/0 and 12/0. No skipped device suite is called a pass.
Streaming HF references match the original four-layer artifacts bit-for-bit for
all four lengths; the full 48-layer exporter uses the same HF forward path.

Limits: repeated tests support determinism on these cases, while fixed slot order
removes the identified arrival-order source. FP64 router performance is unmeasured.
The program command ABI grows from 440 to 1592 bytes; fixed-layout clients must
rebuild. Packed combine membership costs 720 KiB for two windows; a K2 cohort of
2×1024 tokens uses 240 MiB of contribution storage inside the existing slab.
Weight rebinding requires drained requests; keepalive storage persists until
session close. At the time of this run, full-model EP2 exceeded the then-4096
expert-table entries/device; the full-model loader targeted EP4 (3120
entries/device). The later 8192-slot patch removes that count limit but not
the measured HBM limit described below.

## Controlled fixes (primary runs, September 28)

The norm-only build removes all final tolerance failures at 4/32/64 tokens,
with relative RMS 2.3–2.6e-6. At 1024 tokens relative RMS falls to 0.001147,
but 2266 elements still fail. Every one is in token row 462. This falsifies the
old claim that the discrepancy is inherent to the checkpoint's BF16 weights.

The terminal-router diagnostic isolates the remaining discrepancy to layer 2.
GPU routes row 462 to expert 143 instead of 60. The HF logits at the eighth/ninth
boundary differ by 7.629e-6. Recomputing logits from the GPU's own normalized
carrier selects expert 60 with both a CPU FP32 matrix product and FP64 dot.
The serial FP32 router accumulation is the source of the route flip. Raw carrier
and `router-probe.log` are retained. A cancellation regression fails on the old
router and passes with FP64 accumulation; the router suite passes 9/9 using an
FP64 scalar reference for routing decisions (the old serial FP32 unit reference
also misranked close choices).

The norm-plus-deterministic-combine build produces one unique raw-output hash
across five repeats at every length. All 32 prefix cases (four lengths × four
layers × mixer/MoE) are also byte-identical across five repeats. Core combine
regression: 9/9, including shuffled orders and split arrivals. That build still
has the independent router accuracy failure at 1024 tokens; its report overall
correctly fails. See `deterministic-norm.json`.

A primary EP2 smoke on original production code completed 4/32-token requests
across two cards; errors reproduce the baseline. This proves transport progress
for a single mixer origin, not DP-attention or numerical acceptance.

The combined clean-build results are listed above. An incremental build
was discarded after a host SIGFPE: copied source timestamps predated an old
`pyshim.o`, leaving a mismatched HostScheduler layout. The old library also lacked
the new clear-expert symbol. The forced rebuild includes that symbol. This is
recorded as a build failure, not an inference result.

## Fresh AFD admission correction

The first fresh AFD 2A+2F run exited 2 before admitting a request. `IsWeightBound`
recognized dense tensors and the legacy ExpertPool, but omitted the newer
per-layer ExpertWeightTable. The earlier redeploy run did not expose this because
its expert-only rank retained dense bindings from EP2. DeviceAgent now publishes
its expert-table bound state only after successful upload; an empty clear revokes
it. Fresh AFD 1A+1F passes all lengths and the clear/reject regression.
This host-only fix was independently reviewed and force-built; library SHA-256
`a114e7ed9e7d7dfed03211aa63c293c415e5914902c16088885fa45163db22b7`.
Build log and production source hashes are retained separately from the earlier
numerical build. Core numerical kernels are unchanged.

A second K2 run on this library demonstrates real same-origin overlap for both
32+64 and 64+32 in all five cohorts, with zero mismatches and stable hashes.
Its additional 64+64 cohort serialized, so its strict aggregate also remains
failed (`k2-overlap-32-64.json`). No serialized cohort is counted as concurrency
coverage. The earlier 1024+1024 trace provides the maximum-size overlap witness.

The same-session redeploy gate now checks every requested length after each
transition, rather than just the first. On the host-admission library above,
the two-card queued run completed all twelve deployment/length cases with
three repeats per expected origin, zero `.01/.01` element mismatches, finite
outputs, and one raw F32 SHA-256 per length across all three deployments.
I recomputed all 48 output-file SHA-256 values from their bytes and checked
their lengths; none disagreed with the report. The CPU auditor independently
matched all 48 `[feed]` records to contiguous request IDs and the expected
origin sequence (`redeploy-all-lengths-audit.json`). This is a four-layer
same-process result, not full48 EP2 or full48 AFD acceptance.

## Full48 AFD capacity preflight

The 8192-slot expert-table change and full48 AFD 2A+2F runner are preparatory.
I force-built the capacity patch from source commit `adbade60334db05698c58c23b21643d73bebb31c`
with CUDA 13.0 and `make -B -j4 tapid-pyshim MODEL=qwen3_5_122b_moe ARCH=sm_89`;
the build exited 0 and produced library SHA-256
`16ad2fd96ce4470dd2583b9d644dbe04fb1294231a4f57c0a6709848a264e023`
(`cap-build-0929.log`). The five EP-specific CPU test modules passed 59/59
with GPUs hidden. The broad Python run reported 301 pass and two failures:
those two `test_bench_abi.py` cases expect Qwen27 example operators absent
from this Qwen3.5-specific build. They are not counted as passes. A separate
queued one-GPU check on this rebuilt library bound and cleared 4,128 and
8,192 distinct table keys, then rejected 8,193 (`cap-bind-0929.json`, exit 0;
script and log retained). Every key pointed to the same two tiny BF16 tensors,
so this verifies the real-device table bind/clear capacity path, not model
inference or actual-weight HBM fit. A primary four-GPU queued HBM probe used
the prior numerical library (`67c53ba2…`), launched a nine-slab session, and retained
one expert rank's 128 routed experts per layer. It deliberately did not bind
the expert table or install a program, so the old 4096-slot limit did not
affect this measurement (`afd-expert-hbm-9.json`, exit 1).

The expert rank had 94,009.938 MiB free after runtime launch. Each complete
128-expert layer then consumed about 2,560 MiB, more than the earlier static
2,304 MiB estimate. After layers 0–32 (4,224 bindings), 9,515.938 MiB
remained; the probe stopped before layer 33 to preserve its 8,192 MiB reserve.
All 48 layers would require about 122,880 MiB of expert weights against
94,010 MiB available after launch, a deficit of about 28,870 MiB even before
binding/program overhead. Full48 AFD 2A+2F therefore cannot fit in this
measured nine-slab configuration, and its acceptance runner was not launched.
The next four-card candidate is one mixer plus three expert ranks; that
placement needs its own measured preflight before acceptance.

The 1A+3F preflight then ran on the rebuilt 8192-slot library
`16ad2fd9…` from source `84fac5c`, again through queued four-GPU `gpu run`
(`afd1a3f-plan-hbm-9.json`, exit 0). It first installed the actual full48
program with nine work slabs and masks `ep_group=0b1110`,
`mixer_group=0b0001`, settling the plan-pool admission question. It retained
all 48 layers × 86 routed experts on the largest expert rank: 4,128 borrowed
binding pairs. Free HBM declined from 94,009.938 MiB after launch/program to
11,435.938 MiB after layer 47, which is 3,243.938 MiB above the probe's
8,192 MiB reserve floor. The probe did not bind the full table or execute
requests; it was a capacity and program-admission gate only.

The subsequent queued full48 1A+3F inference run used the same library and
source `84fac5c` (`afd1a3f-full48-9.json`, log, exit 1 due to the known
1024-token numerical gate). It bound 48 shared experts on mixer rank 0 and
4,128/4,080/4,080 routed experts on ranks 1/2/3, then completed three
repeats at each of 4/32/64/1024 tokens. All outputs were finite and had one
raw F32 SHA-256 per length. The independent CPU auditor reread all 12 raw
files, recalculated every checksum and `.01/.01` element mismatch count, and
matched all 12 `[feed]` records to contiguous request IDs with actual origin
0 (`afd1a3f-full48-9-cpu-audit.json`). The final hashes are identical to
the earlier EP4 run at every length; relative RMS and element mismatches
are identical too. Golden tolerance passes at 4/32/64 and fails at 1024:
426,953 mismatched elements per repeat, relative RMS 0.0207023226. This
validates full-model multi-card execution and byte determinism for this
topology while preserving the full48/1024 numerical failure.

## Full48/1024 prefix isolation

The complete EP4 output is bitwise identical across 12 runs but misses the
element-wise tolerance at 1024 tokens (relative RMS 0.0207023). The same HF
reference's embedding and first four layer residuals are byte-identical to the
previous four-layer reference. A primary queued prefix scan compared each
mixer and MoE terminal against the 48-layer HF artifact: layers 0–33 and
layer 34 mixer remain within tolerance; the **first failure is layer 34 MoE,
row 147** (19 mismatched elements in that prefix, relative RMS 0.001511).
The preceding layer-34 mixer has relative RMS 7.95e-6 and zero mismatches.
An isolated GPU router fed the exact HF mixer output at each of 48 layers
selected the same expert IDs as HF at all 1024 rows. Thus a fixed wrong
router mapping is ruled out. The queued four-card actual-carrier capture is now
complete (`full48-route-at34.json`, library SHA-256
`67c53ba259bee5306d2528d41803f37ea618c1577f210650ac2bb4d2be4655eb`).
It found different selected expert IDs on rows 147 and 890. On row 147, the
running router selected expert 249 instead of HF's 21. Replaying the captured
carrier against the checkpoint router weights ranks 249 above 21 with either
FP64 dots (gap 1.5639e-6) or FP32 dots (gap 1.9073e-6). HF ranks 21 above
249 (logit gap 4.2915e-6). The first failing prefix is therefore a real
route change caused by the input arriving at this router, not a wrong fixed
expert mapping or an FP32-versus-FP64 dot-product choice at this layer.

The first HF boundary at layer 34/token row 147 is expert 21 versus 249:
HF logits are -4.3795108795 and -4.3795151711 (gap 4.2915e-6).
Recomputing the two expert FFNs from the checkpoint and replacing expert 21
with 249 at HF's eighth-expert weight predicts the observed MoE-output error
almost exactly: cosine similarity 0.99999988, predicted RMS 0.003836744,
observed RMS 0.003836738, residual RMS 3.8e-7. This is strong evidence for a
single routing change. The actual-carrier capture confirms the selected ID.
The standalone router agrees with HF on the exact HF input.

A CPU replay using the checkpoint's widened BF16 router weights and the
captured layer-34 mixer residual decomposed the logit-gap reversal
(`layer34-cpu-decompose.json`). For row 147, replacing the golden mixer
residual with the actual one shifts the expert-21-minus-249 gap by
-5.5428e-6; the RMSNorm scalar change contributes only +1.1e-12 and the
remaining CPU-versus-captured carrier gap is +1.34e-8. Row 890 shows the
same pattern: a -2.5421e-5 shift from the mixer residual, versus -1.1e-11
from the RMSNorm scalar. I reran this CPU probe with GPUs hidden and reproduced
both records. This localizes the route flips to the layer-34 mixer input,
without yet identifying which earlier operation accumulated the drift.

The queued four-card prefix trace then completed all router boundaries through
layer 34 (`full48-route-trace-0-34.json`, exit 0, same library SHA-256 as the
full48 numerical run). The selected expert-ID **sets match HF on every one
of the 1024 rows at each layer 0–33**. The first set mismatches are at layer
34, rows 147 and 890, exactly matching the separate actual-carrier capture.
I independently checked that the layer-34 router carrier's residual payload
is bitwise equal to the earlier layer-34 mixer capture and that the selected
IDs agree across both runs. Across all rows, mixer-residual relative RMS is
1.15e-6 at layer 0, 1.60e-6 at layer 19, 2.91e-6 at layer 27, 5.72e-6 at
layer 31, and 7.95e-6 at layer 34. This is accumulated numerical drift from
the beginning of the stack, not an earlier discrete routing mismatch. The
near-tied layer-34 boundaries are where it first changes the selected set.
The trace does not identify one erroneous upstream operation, so there is
still no justified code correction for the full48/1024 gate.
As a prioritization clue from the same saved trace, several of the largest
adjacent-layer relative-RMS increases occur at full-attention layers:
layer 3 rises from 1.04e-6 to 1.38e-6, layer 23 from 1.59e-6 to
1.89e-6, layer 27 from 2.23e-6 to 2.91e-6, and layer 31 from
4.16e-6 to 5.72e-6. These are comparisons of output-error magnitudes,
not isolated local error increments: they do not establish whether those
full-attention operators introduce new error or amplify incoming drift.

I resolved that ambiguity at layer 31 with a new queued four-card, one-session
EP4 diagnostic, using the same full48 library (SHA-256
`67c53ba259bee5306d2528d41803f37ea618c1577f210650ac2bb4d2be4655eb`).
It fetched the **actual** residual after layer-30 MoE, the full-prefix
layer-31 mixer h1, and isolated layer-31 FA h1 on both that actual residual
and the exact HF residual. The isolated-on-actual output matched the
full-prefix output **bitwise**, a same-session repeat matched bitwise, and
the FP64 vector identity closed with zero residual. The queued job exited 0.
Script: `python/tapid/bench/qwen35/qwen35_122b_fa_input_decomposition.py`
(SHA-256 `8e32c9777f67b9762cdbb7406b1f23270defde1ff452c82f91fdad03f5389d53`);
report: `fa31-input-decomposition.json` (SHA-256
`a6b1c1e9948db18a30f9f7f3ff34f6246773f6e9b92f6a9b4e3ef21c09b455a3`).
The six raw F32 [1024,3072] tensors remain at
`/data/ljy/issue188/primary-0927/fa31-input-decomposition/layer-31-inputs-and-outputs.safetensors`
(SHA-256 `245d191f99d5e864a7d8ead96334c9b61d7570cc678cfb377fe3733817d550dc`).
I independently checked the raw file hash, shapes, finiteness, bitwise equality,
and every whole/row147/row890 RMS against the report.

The exact decomposition is
`TAPID_FA(actual_input) - HF_FA(HF_input)` =
`[TAPID_FA(actual_input) - TAPID_FA(HF_input)]` +
`[TAPID_FA(HF_input) - HF_FA(HF_input)]`.
Whole-matrix relative RMS of the incoming-input effect is **5.699e-6**;
same-input local FA error is **0.917e-6**; observed full-prefix error is
**5.722e-6**. The incoming term projects onto 98.3% of the observed error
vector and increases the entering residual's absolute error RMS by 1.20x
through this mixer. Row147 incoming/local/full absolute RMS is
2.181e-7/5.807e-8/2.161e-7; row890 is
3.998e-7/4.601e-8/4.064e-7. Thus layer 31 primarily propagates and
amplifies existing input drift in this measured run. Its local arithmetic
error is real but is not the main source of its propagated h1 error.
The earlier layers that generated the incoming drift remain to be isolated;
the full48/1024 golden gate is still failed.

The same script and library then ran once more, in a new queued four-card
session, for earlier full-attention layers **3, 23, and 27** (no layer-31
rerun). All three full-prefix h1 tensors equaled their isolated-on-actual
counterparts bitwise; the repeated isolated outputs were bit-identical;
and every FP64 vector decomposition closed exactly. Exit 0. I independently
audited all 18 raw F32 [1024,3072] tensors for hashes, shapes, finiteness,
bitwise equality, and whole/row147/row890 RMS. The report is
`fa-earlier-input-decomposition.json` (SHA-256
`586cbd0ac580f0abccaf0f3ac243a555b895057d61ce931611ad323279202f0a`).
Raw captures remain under
`/data/ljy/issue188/primary-0927/fa-earlier-input-decomposition/`:
layer-3 SHA-256 `f782a4525af6233e3bc8e467e9122880ae127cff52d06fbcdefb0fad8a642d10`,
layer-23 `b3d298f235f77e9f7445246d76c001cf26934566fb185b8dad7f77386e4e2bc2`,
layer-27 `e9078d9998829cf3be706ba9b4625d3c642a59ae27a76b53b4f0d77e2f6f1d61`.

| FA layer | Incoming effect relRMS | Same-input local error relRMS | Full-prefix error relRMS | Incoming RMS gain through mixer |
|---:|---:|---:|---:|---:|
| 3 | 1.343e-6 | 0.423e-6 | 1.380e-6 | 1.35x |
| 23 | 1.866e-6 | 0.527e-6 | 1.892e-6 | 1.13x |
| 27 | 2.881e-6 | 0.673e-6 | 2.910e-6 | 1.17x |

The incoming term projects onto 92.7%, 94.8%, and 96.3% of the respective
observed error vectors at layers 3, 23, and 27. As at layer 31, these
attention stages amplify a drift already present in their incoming residuals;
their same-input local arithmetic differences are smaller. Layer 3's
incoming residual follows only GDN/MoE layers 0–2, so the investigation can
now move to the beginning of the stack without attributing the entire
failure to a later attention or GDN stage.

At layer 0, I ran an existing debug-only GDN library in one queued GPU job
on the exact HF embedding input. It copied stage-5 scratch in three slices
and also ran the normal isolated mixer in the same Session. The four selected
rows were 420 and 1002 (the largest layer-0 h1 errors), plus route-relevant
147 and 890. The installed HF chunk mixer replayed the saved reference
**bitwise**, the three diagnostic layer slots bound identical checkpoint
weight objects, and a CPU ascending-K FP32 FMA projection of captured TAPID
stage 5 reproduced all four isolated TAPID h1 rows **bitwise**. GPU exit 0.
Runner: `python/tapid/bench/qwen35/qwen35_122b_gdn_stage5_direct_layer0.py`
(SHA-256 `b9cad599b62e1ffb66fbc07c75727b21eaaf00a9c13bfd3fd97fff9a6bdc619e`);
report: `gdn-stage5-direct-layer0.json` (SHA-256
`757f9f2b0bab1e5b638dfa006db71c54d822a6d04ae1e83ad4e95c18aad05cdf`).
The raw six-field capture at
`/data/ljy/issue188/primary-0927/gdn-stage5-direct-layer0/gdn-stage5-direct-rows.safetensors`
has SHA-256 `bedb9bb5c96c521d5413eecbded5c8927d5ef8cc6693038bbd85d97d1007986a`.
I checked its hash, shapes, finiteness, per-row metrics and bitwise replay.

An independent CPU-only audit then held the exact BF16 checkpoint out-proj
weights widened to FP32 and the rounded FP32 embedding residual fixed. It
decomposed each isolated layer-0 h1 error into (a) changing the stage-5
values under TAPID's ordered FMA projection and (b) using that ordered
projection instead of HF's projection on the same HF stage-5 values. The
vector identity closed **exactly**, including the FP32 residual add.
I personally reran the auditor with GPUs hidden and obtained the identical
JSON SHA-256 `2ca5d0bbda8bd1d90095c03fc625739b54a85ae545c2f1b915028a9e74de5b0d`.
Script: `python/tapid/bench/qwen35/qwen35_122b_layer0_stage5_cpu_audit.py`
(SHA-256 `3b50478275b51fb66db11469bc717a26b89953a8bc9aca34b4a90274e58a8c82`);
report: `layer0-stage5-cpu-audit.json`; reusable serial FMA source:
`gdn-serial-projection.cc` (SHA-256
`4873cb258f393d2ae6419a1dd6d136aeb9b2635806f1fe5230c08962f4c82bff`).

| Layer-0 row | Total h1 error RMS | Stage-5 input effect RMS | Projection-order effect RMS |
|---:|---:|---:|---:|
| 420 | 9.182e-8 | 6.526e-9 | 8.746e-8 |
| 1002 | 8.994e-8 | 7.475e-9 | 9.087e-8 |
| 147 | 4.961e-9 | 2.144e-9 | 4.709e-9 |
| 890 | 3.524e-8 | 4.885e-9 | 3.569e-8 |

At the two largest-error rows, the ordered-projection effect is aligned
with the total error (cosines 0.9985/0.9966) and projects onto
95.1%/100.7% of it; the stage-5 value effect is much smaller. This is
a concrete **layer-0** source of drift before any full-attention layer.
It does not show that a particular replacement reduction will match HF or
pass full48/1024; that requires controlled numerical comparison and a
production-build/full-model acceptance run.

A CPU-only reduction study held those captured stage-5 rows, the exact
checkpoint weight matrix, and the HF chunk reference fixed. Its original
ascending-K serial implementation matched the independent serial source on
all eight input rows and reproduced the four isolated TAPID h1 rows bitwise.
Against HF's output projection on the **same HF stage-5 values**, the
four-row/12,288-element RMS error fell from `6.559e-8` for serial FP32 FMA
to `3.158e-9` for serial FP64 accumulation rounded to FP32, `4.396e-9`
for eight interleaved FP32 accumulators, and `3.140e-9` for 128-term FP32
block sums. On TAPID stage-5 values after the exact FP32 residual add, the
same four-row error fell from `6.668e-8` to `4.474e-9`, `4.926e-9`, and
`4.589e-9`, respectively. None of these alternatives matched HF bitwise;
they cover four selected rows, not a full matrix or full-model run. The
CPU-only driver is
`python/tapid/bench/qwen35/qwen35_122b_layer0_projection_reductions.py`
(SHA-256 `70028a7462ec7cd2f7331b97ce521a31ea076b1d6d1b7d9eced7e58c2259abe0`),
the C++ methods are `layer0-projection-reductions.cc`
(SHA-256 `5670a5f4a1362eb1973dce25b822f4e06785af916682c1e82cc027d1f4b690af`),
and the report is `layer0-projection-reductions.json`
(SHA-256 `5e33731256fb7de4e839d508a81296edbf27ffc624ba5d0e876f5479714e1277`).
These sampled values support evaluating a fixed grouped reduction in the
production mixer; they do not establish a 1024-token fix.

I tested that reduction in an **isolated experiment**, without adding the
kernel change to PR #193. The patch `block128-122b-experiment.patch` (SHA-256
`2e9519f6a9e27a61e20d07c60f5f09c4c89ef7dd20310bf0984bd1e1e88f6124`)
selects ordered 128-term FP32 blocks only for the 122B GDN dimensions
`K=8192, N=3072`; the shared 27B kernel retains its serial specialization.
Source commit `21b101a492c0ff198dac4ae3ef0d5439201281a1` was rebuilt under
queued `gpu run` with CUDA 13.0, producing library SHA-256
`2a79ed8bbbd7555a70babd28ef18d558554c90595c73fa091b1e47618d8c1af4`.
`cuobjdump` reported `REG:254, LOCAL:0` for the serial microbody and
`REG:255, LOCAL:0` for the block microbody. This does not measure latency.
The first four-layer attempt requested four launch slabs and stopped at
admission before inference (minimum six); the corrected nine-slab run is
the numerical evidence below.

The corrected one-GPU four-layer run passed the 4/32/64/1024 final golden
and all eight mixer/MoE prefix cases per length. Five repeats were byte-
identical for all 36 cases. I independently verified the hashes and sizes
of all 180 raw F32 captures against `block128-fourlayer-9.json` (SHA-256
`6bc855c2984d3c8683354360925416f7fa382aa24924888461de30494cdf77a5`).
The 1024-token final relative RMS improved from `2.080e-6` in the accepted
serial build to `1.794e-6` here, with zero element-wise mismatches.

The decisive queued four-card full48 1A+3F run **still fails at 1024**.
It completed 12 requests and exited 1 for the numerical gate. Three repeats
per length were byte-identical and finite. The independent CPU auditor
rehashed every raw output, recomputed every golden mismatch count, and
verified all 12 actual `[feed]` origins as 0 (`block128-full48-afd1a3f-audit.json`,
SHA-256 `4c38086b0558d1fa47629a2958a69a52276460cee7d996ab8f7b9770c1d36807`).

| Tokens | Accepted serial full48 relRMS / mismatches | Block128 full48 relRMS / mismatches |
|---:|---:|---:|
| 4 | `4.431e-6` / 0 | `6.795e-6` / 0 |
| 32 | `3.273e-6` / 0 | `3.325e-6` / 0 |
| 64 | `3.077e-6` / 0 | `3.211e-6` / 0 |
| 1024 | `0.0207023` / 426,953 | `0.0208773` / 427,803 |

For both builds, the first final-output tolerance failure is token 147 and
852 of 1024 tokens fail. This does not identify the experimental run's first
router-ID divergence, which was not captured. The result rules out this
block128 projection change **alone** as the 1024-token accuracy fix; it will
not be promoted into the production PR. Full report:
`block128-full48-afd1a3f.json` (SHA-256
`640345dbda3a9f7b97ac2879bd1ebacb5e67a1f14186f3bdb93b69bd355ae259`);
full log: `block128-full48-afd1a3f.log` (SHA-256
`5162b16c809dbf279e3ee4239de952e7e2760eb812b37914825437c42291d91a`).

To separate accumulated input drift from the layer31–34 suffix, I personally
queued a four-card, one-session counterfactual with the **accepted serial
library**, not the block128 experiment. Arm A replayed layers31–34 from the
saved actual residual entering FA31; arm B used the exact HF residual at that
same boundary; arm C ran isolated layer34 from the exact HF layer33 residual.
Each arm ran twice. A's entire 1024×6174 router carrier and IDs matched the
saved full-prefix layer34 capture bitwise, and both repeats of every arm were
bitwise equal. The raw 26-field safetensors file at
`/data/ljy/issue188/primary-0927/suffix-splice-31-34/suffix-splice-31-34.safetensors`
has SHA-256 `6bfa642a5ea199bb3cdf07504ba5e999bc89a55fb1958f6c00692aca44682554`;
I independently checked its hash, shapes, finiteness, encoded device IDs,
repeat equality, A-versus-baseline equality, and reported gaps. GPU exit 0.

| Input to suffix | Layer34 route-membership mismatches vs HF | Whole layer34 mixer h1 relRMS | Recomputed gap 21−249 at row147 | Recomputed gap 231−205 at row890 |
|---|---|---:|---:|---:|
| A: actual residual entering FA31 | 147, 890 | `7.954e-6` | `−1.564e-6` | `−7.385e-6` |
| B: exact HF residual entering FA31 | none | `1.941e-6` | `+0.280e-6` | `+15.303e-6` |
| C: exact HF residual entering GDN34 | none | `0.920e-6` | `+4.293e-6` | `+18.038e-6` |
| HF reference | none | 0 | `+4.292e-6` | `+17.166e-6` |

Replacing the incoming residual at FA31 is sufficient to restore all 1024
layer34 expert sets in this controlled suffix run, so the observed route flips
require pre31 input drift in this context. The suffix's own arithmetic still
erodes the row147 gap from about `+4.293e-6` with exact HF layer34 input to
only `+0.280e-6` when starting from exact HF layer31 input. Thus the flip is
sensitive to both accumulated input and local suffix error; this replay does
not identify the first upstream numerical source or establish a production
fix. The gaps in the table are **CPU-recomputed** FP64 checkpoint-weight dots
from each captured device-normalized carrier, not raw device logits. Their
rounded FP32 top-8 IDs match the captured device IDs on all 1024 rows in
each arm. Script:
`python/tapid/bench/qwen35/qwen35_122b_suffix_splice_31_34.py` (SHA-256
`d287f05479551a0b793137b8c1ce03ad4b95484539898cc1de529f41e8cf3de9`);
CPU preflight: `suffix-splice-31-34-cpu-preflight.log` (SHA-256
`623c9c2facc3fbb068b0136b74a5ade2efef37e2d5cc8252816499078a5971ca`);
report: `suffix-splice-31-34.json` (SHA-256
`0f6b52ac2e1ddfcb6719237a20db0e3cc7d86dd2f5dfeeeed2fd124d0e7beaa4`);
GPU log: `suffix-splice-31-34.log` (SHA-256
`d48859e585ce2397d6eb299f15dfe3d212a68dc65e9f56ac75c2b517adbafdb1`).

The next queued four-card replay moved the intervention boundary back to
FA3. It used the same accepted serial library and exact saved actual/HF
residuals entering layer3. The 95-step, three-section program ran layers3–34
twice per arm. The actual-input arm reproduced the saved full-prefix layer34
router carrier and IDs **bitwise**, and both arms repeated bitwise. I audited
the raw safetensors hash, 18 tensor shapes, encoded IDs, row gaps and repeats.
GPU exit 0; the raw file remains at
`/data/ljy/issue188/primary-0927/suffix-splice-3-34/suffix-splice-3-34.safetensors`
(SHA-256 `be5e589ec21a3ba2d6763384aae14e622ee70b8ec55176d100622ab88bfc75ce`).

| Input to layers3–34 | Layer34 route-membership mismatches vs HF | Whole layer34 mixer h1 relRMS | Recomputed gap 21−249 at row147 | Recomputed gap 231−205 at row890 |
|---|---|---:|---:|---:|
| Captured actual input to FA3 | 147, 890 | `7.954e-6` | `−1.564e-6` | `−7.385e-6` |
| Exact HF input to FA3 | 147, 890 | `7.563e-6` | `−4.368e-6` | `−18.136e-6` |

Exact HF input at layer3 **does not** repair either route flip; in these two
rows it moves the recomputed gap further toward the wrong expert. Combined
with the passing HF-input intervention at layer31 above, this shows that
drift generated in layers3–30 is sufficient to produce the flips in this
replay. It does not exclude a contribution from layers0–2 in the actual run,
or identify an individual layer/operation within 3–30. Gaps again are
CPU-recomputed from device-captured normalized carriers, not raw device
logits; rounded FP32 recomputed top-8 IDs match device IDs on all 1024 rows
in both arms. Script: `python/tapid/bench/qwen35/qwen35_122b_suffix_splice_3_34.py`
(SHA-256 `d055420abcae233bbdce0e9a1ff65f31b4141de8af4d6dd1833144ea1f2e27a0`);
CPU preflight: `suffix-splice-3-34-cpu-preflight.log` (SHA-256
`a67ecb7b9f166511633c7a050cc42e435286532f91b0dff1b9bcccc13943c901`);
report: `suffix-splice-3-34.json` (SHA-256
`e95ebefe95bf4aafdd188abcac22e8df9dc2498dd219cc72254f1ac112816e75`);
GPU log: `suffix-splice-3-34.log` (SHA-256
`4b8af3191d750b560b1319fbe691ddb3da0cb4bf1873e31519b03172086197ae`).

A follow-up isolated-mixer sweep completed with the same numerical library
(`full48-isolated-mixer-0-34.json`, exit 0). It fed each layer 0–34 the exact
HF incoming residual and compared that layer's mixer output separately.
All 35 mixers have zero element-wise `.01/.01` mismatches. The isolated
relative RMS for layers 1–34 ranges from 1.50e-7 to 9.35e-7; layer 34 is
9.20e-7, matching the earlier one-card isolated check exactly, versus
7.95e-6 for the propagated prefix (8.65 times larger). Layer 0's isolated
error is identical to its full-prefix error, as it must be. I checked those
facts against the raw JSON and the previous capture. This rules out a single
large local mixer error through layer 34, but it does not establish which
small arithmetic differences cause the later route flip.

One concrete difference is that the installed HF reference computes GDN with
64-token chunks while TAPID uses a tokenwise FP32 recurrence. A queued
one-card experiment reconstructed HF layer-34 GDN on the saved exact HF input:
the chunk calculation reproduced its saved mixer output **bitwise**, while
the HF recurrent implementation differed from that output by relative RMS
1.388e-6 (absolute RMS 4.379e-8; `gdn-chunk-vs-recurrent-34.json`). This
establishes that the mathematically equivalent update orders have measurably
different FP32 outputs. A second queued run aligned the HF recurrent-minus-
chunk difference with TAPID's saved isolated layer-34 mixer error on the same
input, including the FP32 residual addition (`gdn-chunk-vs-recurrent-residual-align-34.json`,
exit 0). The saved HF residual was checked bitwise against the reference.
Across the whole tensor the vectors have cosine 0.598; subtracting the
recurrent difference leaves 80.3% of TAPID's error RMS. At the first
route-changing row 147 the cosine is only 0.225 and 97.8% of error RMS
remains. This demonstrates that the update order is a contributor to local
numerical error, but cannot alone explain that row's local difference or the
full-stack route flip. No GDN change is justified by this experiment alone.

A further queued one-GPU component test held HF's recurrent GDN output-projection
input fixed and replayed only the bias-free projection with a CPU ascending-K
FP32 FMA loop, matching TAPID's documented thin/staged accumulation order
(`gdn-projection-order-34.json`, exit 0). The HF chunk replay still matched
the saved reference bitwise, and the TAPID capture's golden residual matched
the HF residual bitwise. On row 147, the recurrent-only difference left 97.8%
of TAPID's isolated error RMS; additionally accounting for this projection
order left 57.3% of the original error RMS. On row 890, it left 22.3%. The
projection-order vector has cosine 0.817 with the row-147 recurrent-subtracted
error and 0.956 on row 890. This makes projection order a substantial local
contributor, but the experiment uses HF's gated input rather than a captured
TAPID pre-projection tensor. CPU FMA behavior may differ from GPU FTZ handling,
and the remaining row-147 error is material. Neither a root cause for all
local error nor a full-stack numerical fix is established.

The next queued one-GPU diagnostic captured that missing boundary at layer 34
(`gdn-stage5-34.json`, exit 0). Three diagnostic mixer slots 34–36 reuse the
**same checkpoint layer-34 norm, input projections, convolution, recurrence,
and gate-norm weights**; only their BF16 output-projection weights differ.
Those weights are identity slices covering stage-5 columns [0,3072),
[3072,6144), and [6144,8192), respectively. The script's CPU preflight
checked every selected column and the run fetched all 1024 rows from each
slot. HF's chunk mixer replay matched the saved reference bitwise. The
captured TAPID residual-added stage-5 vector differs from HF recurrent by
RMS 1.7341e-8 at row 147 and 8.8964e-9 at row 890; HF recurrent differs
from HF chunk by 1.1274e-8 and 2.4846e-8 on those rows, respectively.
I loaded the raw safetensors with GPUs hidden, checked all six tensors are
finite F32 [2,8192], and independently recomputed all four paired RMS
values. Raw capture: `/data/ljy/issue188/primary-0927/gdn-stage5-34/gdn-stage5-rows.safetensors`,
SHA-256 `f66af37f812836e219607783ad5fe879518d5241b816b65119306cd32b8eb8e9`.
Probe source SHA-256 `70f8c323cb2837ddd48e342d7ecca508ce778098174e74fdc52d74048e965bee`;
the library is the force-built 8192-slot version `16ad2fd9…`.

A separate **CPU-only** replay projected the captured stage-5 rows through
the exact BF16 checkpoint output weights widened to F32 with the same
ascending-K FP32 FMA helper (`gdn-stage5-replay-34.json`). It predicted the
isolated TAPID mixer output within 23.2% of the actual error RMS on row 147
and 9.45% on row 890. The corresponding predicted-versus-actual error-vector
cosines are 0.974 and 0.996. This supports a substantial difference before
the final output projection. It does **not** isolate which earlier GDN stage
caused it: the TAPID stage-5 input was reconstructed by subtracting the
residual from an already rounded F32 sum, so lost low bits can affect the
8192-term replay. The measured residual ULP is only a scale estimate, not
an error bound. As a control, applying the identical residual-add/subtract
reconstruction to HF's **known** recurrent stage-5 tensor and then replaying
the projection changes the output by RMS 1.439e-8 on row 147 and 7.375e-9
on row 890. Those are comparable to the TAPID replay remainders of 1.534e-8
and 7.228e-9. The control's error-vector cosine with the TAPID remainder is
only 0.190/0.310, so it shows a measurement-scale floor, not a pointwise
explanation. A direct stage-5 capture is needed before attributing the small
remainder. No production numerical fix follows from this capture alone.

To eliminate that capture floor, I force-built a **separate diagnostic-only**
library from the unchanged EP source plus `gdn-stage5-direct-debug.patch`.
Three new debug SOPs retain production stages 0–5 and replace stage 6 with
a one-input, zero-weight FP32 scratch-slice copy. They never project or add
the residual. The private gpu_node checkout is
`/data/ljy/worktrees/ep188-gdn-direct-0929` at base `84fac5c`; patch SHA-256
`2980bab892e1de51e35d43d939b65ba16a8b7f10e0bcbea2a02abafd92055ff9`.
The forced CUDA 13.0/sm_89 build exited 0 (`gdn-stage5-direct-build.log`)
and produced library SHA-256
`103e9d663af232cbbc335c982a8c9063061d784a15121c853ffcac9cdc49e8fe`.
CPU preflight checked the three exact slices before I queued the one-GPU run
through `gpu run`; it exited 0 (`gdn-stage5-direct-34.log`,
`gdn-stage5-direct-34.json`). The saved HF chunk mixer replay matched its
reference bitwise. I inspected the raw safetensors: all three tensors are
finite F32 [2,8192], independently recomputed their reported RMS values,
and verified that adding the saved residual to direct TAPID stage 5 gives
the earlier identity-slice GPU output **bitwise**. Raw file:
`/data/ljy/issue188/primary-0927/gdn-stage5-direct-34/gdn-stage5-direct-rows.safetensors`,
SHA-256 `94268dc707cc1d6d232292e1b72e3f1b11ff92e0cc8827478812feb60a31f6e5`.
Direct TAPID stage 5 differs from HF recurrent by RMS 1.7001e-8 on row 147
and 8.7854e-9 on row 890. The HF recurrent–chunk difference is 1.1274e-8
and 2.4846e-8 on those rows.

The CPU replay then projected the **direct** captured stage-5 rows through
the exact checkpoint output weights widened from BF16 to F32, with ascending-K
FP32 FMA (`gdn-stage5-direct-replay-34.json`). After adding the original
residual, it matched the isolated TAPID mixer output **bitwise on both rows**:
zero RMS difference for all 3072 elements in each row. This accounts for the
isolated layer-34 output with the measured stage-5 values and verified
projection order, without the residual-subtraction uncertainty. It proves
a difference exists by the stage-5 boundary on exact HF layer input; it
does not tell which of stages 0–5 first differs from HF or establish a
correction for the propagated full48/1024 route flip. The debug SOPs are
retained only as a reproducible patch, not enabled in the production library.

A second **diagnostic-only** library adds six terminal scratch copies after
stage 4, reconstructing `[scan_out(8192) | z(8192)]` without gate norm,
projection, or residual (`gdn-stage4-direct-on-stage5.patch` applies after
the stage-5 debug patch). It was force-built in a separate worktree at
`/data/ljy/worktrees/ep188-gdn-stage4-0929` with CUDA 13.0/sm_89; build exit
0 and library SHA-256
`bec8ddff023bfe8ed85d7f976532068cf3adbf70b2c2cb965c14a219b36879df`.
The one-GPU run was queued through `gpu run`, exited 0, and fetched all six
1024-row slices (`gdn-stage4-direct-34.log`, `gdn-stage4-direct-34.json`).
HF chunk replay again matched its saved mixer golden bitwise; its norm
pre-hook captured HF scan/z just before gate norm. I loaded and checked all
five raw F32 [2,8192] tensors, finiteness and reported RMS values.
Raw file: `/data/ljy/issue188/primary-0927/gdn-stage4-direct-34/gdn-stage4-direct-rows.safetensors`,
SHA-256 `182ef09051c9e80ca4173c4cafe4221f5dca1d383738e82d24bac494f75d3954`.
At rows 147/890, TAPID scan versus HF recurrent RMS is
3.277e-10 / 2.277e-10, while TAPID z versus HF RMS is
3.525e-7 / 2.605e-7. HF chunk/recurrent z agrees exactly. Thus differences
are already present by the stage-4 boundary; stage 5 did not introduce all
of the observed drift. This does not identify which earlier stage first
created either difference.

To avoid mistaking the larger raw z RMS for a larger effect at stage 5, I
replayed the checkpoint's gate-norm formula in F64 with the captured scan/z
values (`gdn-stage4-sensitivity-34.json`). On row 147, replacing scan alone
produces a 1.438e-8 stage-5 delta (cosine 0.862 with the observed 1.700e-8
delta); replacing z alone produces 8.305e-9 (cosine 0.518). Replacing both
leaves RMS 2.355e-9, cosine 0.990. On row 890, replacing both leaves
1.003e-9, cosine 0.993. The F64 HF formula itself differs from saved HF
stage 5 by 1.739e-9/0.778e-9, so these are sensitivity estimates rather
than exact GPU operation-by-operation attribution. The raw scan difference
is small but its gate-normalized contribution is material; both inputs
matter. No production change follows without locating a concrete defect
and re-running full48/1024 acceptance.

A third diagnostic-only library exposes stage 3's prepared
`[q_norm|k_norm|v|z|g|beta|dims]` before the scan. Seven debug terminal copies
were added by `gdn-stage3-direct-on-stage4.patch` after the prior two debug
patches. The separate `/data/ljy/worktrees/ep188-gdn-stage3-0929` library was
force-built with CUDA 13.0/sm_89 (exit 0, SHA-256
`cf48ccbf64541df7af82af6b91a5780cb3ef8de8ad5d6db65d98150d17aedd55`).
The single-GPU job was queued through `gpu run` and exited 0 after fetching
all seven 1024-row slices (`gdn-stage3-direct-34.log`,
`gdn-stage3-direct-34.json`). HF chunk replay matched the saved mixer golden
bitwise; HF chunk and recurrent inputs at this boundary were bitwise equal.
I audited every saved F32 field's shape/finiteness and independently
recomputed all twelve reported RMS values. The stage-3 z vector is also
**bitwise identical** to the earlier TAPID stage-4 z capture. Raw file:
`/data/ljy/issue188/primary-0927/gdn-stage3-direct-34/gdn-stage3-direct-rows.safetensors`,
SHA-256 `56c09e92fba1df5f3823166dafa80d4eaf1eb5303da002723639bcee43b6dadb`.

On rows 147/890, TAPID versus HF RMS is q 2.539e-8/1.914e-8,
k 2.486e-8/1.608e-8, v 9.441e-9/7.556e-9, z 3.525e-7/2.605e-7,
g 3.322e-7/1.546e-7, beta 2.811e-7/2.254e-7. These differences already
exist in the prepared inputs, before the stage-4 recurrence. The result does
not separate stage-3 preparation arithmetic from differences inherited from
earlier norm, projection, or convolution stages. No production fix is
justified from this boundary comparison alone.

The next diagnostic-only library retained stages 0–2 and copied stage-2
`[conv_q|conv_k|conv_v|z|b|a|dims]` before scan preparation. Its seven SOPs
reuse the prior raw-copy WorkerOPs (`gdn-stage2-direct-on-stage3.patch`).
The separate `/data/ljy/worktrees/ep188-gdn-stage2-0929` build exited 0;
library SHA-256
`7545f483efc63789cda08712954e319e368300437997a9cd6f035ae03dec36be`.
The queued one-GPU run exited 0 and fetched all seven 1024-row slices
(`gdn-stage2-direct-34.log`, `gdn-stage2-direct-34.json`). Its HF Conv1d
hook captured the forward-path sliced/SiLU output and in-projection hooks
captured raw z/b/a; chunk replay matched the saved mixer golden bitwise.
I loaded all twelve raw F32 fields, checked shapes and finiteness, and
independently recomputed the reported RMS values. TAPID stage-2 z and
conv-v are **bitwise identical** to their earlier stage-3 pass-through
captures. Raw file:
`/data/ljy/issue188/primary-0927/gdn-stage2-direct-34/gdn-stage2-direct-rows.safetensors`,
SHA-256 `b10bc9ef49885a91d376725e7b9cc2624d271b2b1db252222e0af7c570a4578a`.

At rows 147/890, TAPID versus HF RMS is conv-q
4.255e-8/2.951e-8, conv-k 1.306e-8/9.491e-9, conv-v
9.441e-9/7.556e-9, z 3.525e-7/2.605e-7, raw b
3.030e-6/5.364e-6, and raw a 5.181e-6/9.863e-6. The pass-through
z/b/a differences already exist before scan preparation; conv q/k/v
differences exist before the stage-3 preparation as well. This still does
not distinguish the initial normalization, input projection, and convolution
arithmetic. No production correction is justified yet.

Stage 1 was captured next with seven direct slices of the raw input
projections, before convolution (`gdn-stage1-direct-on-stage2.patch`). The
private `/data/ljy/worktrees/ep188-gdn-stage1-0929` build exited 0 and has
library SHA-256
`30f97d4bb250b7af9725ef1e3984bb3346c81bcf59abbab3694d7148fb5b7fad`.
Its one-GPU `gpu run` exited 0 after all seven slices; HF chunk replay
matched the saved mixer output bitwise (`gdn-stage1-direct-34.log`,
`gdn-stage1-direct-34.json`). I checked all twelve raw F32 fields, their
reported RMS values, and that stage-1 z/b/a passes through to the saved
stage-2 outputs **bitwise**. Raw file:
`/data/ljy/issue188/primary-0927/gdn-stage1-direct-34/gdn-stage1-direct-rows.safetensors`,
SHA-256 `8da82a5446d55e255f8e641b23dd09f5a11615151ebebf84b3c3ac7ca535bf13`.
On rows 147/890, TAPID versus HF RMS is raw q 3.745e-7/2.334e-7,
k 3.551e-7/2.583e-7, v 3.593e-7/2.347e-7, z
3.525e-7/2.605e-7, b 3.030e-6/5.364e-6, and a
5.181e-6/9.863e-6. These pre-convolution differences do not prove a
projection-kernel fault until the normalized input is compared.

That stage-0 normalized-input comparison was run in a sixth, separate
diagnostic-only library (`gdn-stage0-direct-on-stage1.patch`) at
`/data/ljy/worktrees/ep188-gdn-stage0-0929`. Its force build exited 0;
library SHA-256
`01284f009f96c7358c608cdb1aea4cb9178a3610fa535531d52b1ab61af5a2af`.
The queued one-GPU run exited 0. A standalone HF RMSNorm with the exact
checkpoint centered BF16 weight widened to F32 reproduced the saved HF
pre-projection tensor **bitwise**. TAPID stage 0 did **not** match it
bitwise: whole-tensor relative RMS 8.7542e-8, absolute RMS 5.492e-8;
row 147/890 absolute RMS 7.828e-8/5.212e-8
(`gdn-stage0-direct-34.json`). I independently checked the two raw F32
[2,3072] rows and confirmed their HF rows equal the reference bitwise.
Raw file: `/data/ljy/issue188/primary-0927/gdn-stage0-direct-34/gdn-stage0-direct-rows.safetensors`,
SHA-256 `79c50766fe7cc1c9fc99d98db3f4e5f84e30fa8afe03158ec3eb92df669d7608`.
This is the **first observed divergent stage on exact HF layer-34 input**.
It may account for some later projection differences, but the magnitude
and cause have not yet been apportioned. No production fix or full48/1024
acceptance claim follows from this boundary observation.

A controlled projection-input sensitivity run then held the installed HF
`F.linear` path, exact checkpoint BF16 weights widened to FP32, and full
1024-row input shape fixed. It replaced only rows 147/890 of the HF stage-0
input with the captured TAPID stage-0 rows. The baseline replay matched every
saved HF stage-1 q/k/v/z/b/a projection **bitwise**. The one-GPU job was queued
through `gpu run` and exited 0; its report is
`gdn-projection-input-sensitivity-34.json` (SHA-256
`4c716632e255bf6970294ae895f74cb5d4dbd92d90b519bc999b52721229bef6`).
The script is `python/tapid/bench/qwen35/qwen35_122b_gdn_projection_input_sensitivity.py`
(SHA-256 `f0b8c8db2aca38cb0e5f7e1bbce04b0e1cfaa71650f3816fc41cc31455577d92`);
source capture hashes are embedded in the report and match the stage-0/1 raw
files above.

For q/k/v/z, changing only that normalized input reproduced the *entire*
observed TAPID-versus-HF stage-1 difference exactly at both rows: the
remaining error was zero. For b/a, the same input change explains little.
Across the two rows, b observed/input-effect/remaining RMS is
4.356e-6/3.073e-7/4.369e-6, and a is
7.878e-6/6.206e-7/7.961e-6. This confines the additional b/a discrepancy
to their projection path, including possible accumulation order or packed
weight indexing; it does **not** yet distinguish those causes. The reported
differences are on isolated exact HF layer-34 input and do not quantify the
share of full48 carrier drift or prove a full48/1024 fix.

An independent **CPU-only** replay then read those same stage-0/stage-1 raw
rows and layer-34 BF16 b/a checkpoint weights, widened the weights exactly to
FP32, and accumulated each dot in ascending K with one `fmaf` per term. The
packed b-then-a column layout was checked against the checkpoint tensors.
The replay equals the captured TAPID b and a **bitwise on all 256 values**
(two rows, 64 columns per field). On exact HF stage-0 input, the same serial
arithmetic differs from saved HF b on 127/128 values (RMS 4.378e-6) and a on
125/128 (RMS 8.014e-6). Thus the captured TAPID b/a outputs are exactly
accounted for by the documented projection order and weights; a b/a index or
packing fault is not supported by these rows. The two paths have different
reduction arithmetic. This does not identify HF's exact GEMM algorithm or
establish whether adopting it would pass the full48/1024 gate.

Reproducible CPU files: `gdn-ba-serial-fma-cpu-audit.py`,
`gdn-ba-serial-fma.c`, and `gdn-ba-serial-fma-cpu-audit.json`. Their SHA-256
values are `bad84c37fb9f40dfe724dd84f0ab6458ad71fc9c99d33f926a58ca5677920d1f`,
`114d885478b73490e9b9bf0256b239374dda850c56ae156cbde22b0944af5b40`,
and `237f2a93ff3017b88c24e912d0cc3b70c09fa3bb36016de82e9a53a3c7ad4344`.
The report records the input, checkpoint, script, and compiled-helper hashes.
On `gpu_node` this ran with `CUDA_VISIBLE_DEVICES=""`; no GPU command was
executed for the CPU replay.

To measure downstream effect without conflating other stages, a separate
queued one-GPU run replayed the complete 1024-token HF layer-34 mixer and
router on the exact saved HF input. Forward hooks replaced only b/a projection
outputs with captured TAPID values at row 147, row 890, or both. Its baseline
matched the saved HF b/a, mixer output, router logits and IDs **bitwise**;
a repeat matched bitwise, and every intervention preserved the unpatched
prefix. The job exited 0. The script is
`python/tapid/bench/qwen35/qwen35_122b_ba_downstream_intervention.py` (SHA-256
`235de8bc1cd2337bdb6573c3b01c2d3db8d250dcdfa4d59706a6daee0376a403`),
and the report is `gdn-ba-downstream-intervention-34.json` (SHA-256
`85f132bce6e378c43c1409f45f55a58955d2a036ce3da8ceaa66e46c7a8da1d9`).
Its source/reference hashes and exact control results are in the report.

Changing row 147's b/a altered the mixer from row 147 through the end of
the sequence (877 rows), confirming causal state propagation. At row 147 it
changed the mixer by RMS 1.295e-8 and router logits by RMS 5.880e-7;
the HF eighth/ninth logit gap for experts 21/249 remained 4.292e-6 after
FP32 rounding. Changing row 890 alone altered 134 rows starting at 890;
its local mixer/logit RMS changes were 4.675e-9/5.136e-7. All three
interventions retained the HF selected expert IDs at rows 147 and 890.
The row-147-only intervention changed row 890 as expected, so the report
also records the two-row interaction. This isolates a measurable b/a
arithmetic component on the exact HF carrier, but neither reproduces the
isolated TAPID mixer mismatch nor changes the selected experts on the two
inspected rows; it does not
establish that a b/a projection change would repair the full48 actual
carrier. The 1024-token golden gate remains failed.

A follow-up queued one-GPU HF replay extended the same controlled intervention
to all stage-1 projections (`q/k/v/z/b/a`). The script first checked the
saved HF q/k/v split, then required **bitwise** agreement for all six baseline
projection hooks, mixer output, router logits/IDs, repeated baseline, and
unpatched causal prefixes. All controls passed and the job exited 0. It ran
five scenarios: b/a on both rows, q/k/v/z on both, all six on both, and all
six separately on row 147 or 890. The script is
`python/tapid/bench/qwen35/qwen35_122b_all_stage1_downstream_intervention.py`
(SHA-256 `efb76f98095a3a97783e320aabd164db4a972fdcf85f5edd698c9f99a3de4155`);
the report is `gdn-all-stage1-downstream-intervention-34.json` (SHA-256
`d35b898e86e7899f2b7d95237001c38df1f987922762b1673e0830d5de6d0e5c`).

All five scenarios changed **zero router-ID rows** across the full
1024-token sequence. On row 147, q/k/v/z-only changed the mixer and logits
by RMS 2.148e-8 and 1.354e-6; all six changed them by 2.301e-8 and
1.399e-6. The HF expert-21-minus-249 gap stayed positive, moving from
4.292e-6 to 4.768e-6 with all six. On row 890, all six on both rows
changed the mixer by 9.253e-9; the selected IDs also stayed HF. Against
the isolated TAPID h1 on row 147, all-six substitution reduced RMS from
6.623e-8 to 6.268e-8, about 5.4%; on row 890 it changed 7.649e-8 to
7.594e-8, about 0.7%. The substitutions therefore account for a small
part of the isolated mixer difference **at these two exact-HF-input rows**.
They do not quantify all other rows or the accumulated full48 actual-carrier
drift, and they justify no production correction by themselves.

An additional one-card GPU check ran only layer 34's mixer/router on the exact
HF layer-33 residual. It matched all 1024 HF expert-ID sets and selected expert
21 on row 147; mixer relative RMS was 9.20e-7 (`isolated-layer34.json`). This
points to accumulated pre-layer-34 carrier drift rather than a fixed layer-34
weight or index mapping. A CPU recomputation from the actual checkpoint makes
the swap prediction reproducible (`expert-swap-34-147.json`).

HF and TAPID also sum selected experts in different fixed orders. CPU sampling
on row 147 at layers 0, 2, 23, 31, 33 and 34 measured relative differences
5.4–7.6e-8 from reordering identical contribution vectors. That is a possible
small source of cumulative drift, but does **not** by itself establish the
cause of the layer-34 route flip. No speculative order change was merged.

An attempted one-card replay with one session per layer matched layer 0's
four-card result exactly, then its second session timed out. A same-session
one-card replay also completed layer 0 but was stopped because repacking all
256 experts at every layer could not finish within its scheduled GPU window.
Neither one-card attempt supplies a layer-34 actual carrier; both are excluded
from acceptance. The completed four-card capture is the authoritative route
observation. Upstream drift remains under investigation; the full48/1024
accuracy gate is still failed.


## Audited midpoint suffix replay: layers 23/27 to router 34

The accepted baseline library was used in one queued four-card EP4 session,
with two repeats of each actual-input and exact-HF-input arm. The job exited 0.
Both actual-input arms reproduced the saved full-prefix layer34 carrier and
expert IDs bitwise. All four arms repeated bitwise. The primary independently
inspected the raw 34-tensor capture, hashes, encoded device IDs and report.
CPU-recomputed top-8 matched captured device IDs on all 1024 rows in every arm.
Exact HF23/HF27 feeds were checked against saved layer22/layer26 residuals.
The respective suffix programs contained 35/23 steps across three sections.

| Incoming residual | Layer34 expert-set mismatch rows | Mixer h1 relRMS vs HF | Row147 gap (21−249) | Row890 gap (231−205) |
| --- | --- | --- | --- | --- |
| Actual23 or actual27 | 147, 890 | 7.95438e-6 | −1.563889e-6 | −7.384649e-6 |
| Exact HF23 | 890 | 3.86053e-6 | +5.362722e-7 | −4.941904e-6 |
| Exact HF27 | None | 2.86754e-6 | +1.658609e-7 | +8.003411e-6 |

Gaps are **CPU FP64 recomputations from device-captured normalized carriers
and exact BF16 checkpoint weights**, not device-captured logits. Row147's
HF27 recomputed gap rounds to zero in FP32; the captured device IDs still
select expert21 and match HF. The small margin remains relevant.

Together with the prior HF3/HF31 interventions, these results narrow the
accumulation windows: HF3 still flips both rows, HF23 repairs row147 only,
and HF27/HF31 repair both. Under these controlled suffix interventions,
layers3–22 can generate sufficient drift for row147, and layers23–26 can
generate sufficient drift for row890. This does not isolate a unique faulty
operation or quantify additive contributions; propagation and routing are
nonlinear. It also does not demonstrate full48 final-output acceptance.

**Production status remains unchanged:** full48 EP4/AFD1A3F is byte-identical
and passes golden at 4/32/64; 1024 fails (relRMS 0.0207023, 426,953 element
mismatches). The block128 experiment was rejected after its full48/1024
result worsened to 0.0208773/427,803. No production accuracy fix is established,
and PR #193 remains draft. No new GPU tests were run for this documentation
update; existing completed evidence was inspected and archived.

Artifacts:

- Script: `python/tapid/bench/qwen35/qwen35_122b_suffix_splice_23_27_34.py`.
- Report: `suffix-splice-23-27-34.json`.
- GPU log: `suffix-splice-23-27-34.log`; exit 0.
- CPU preflight: `suffix-splice-23-27-34-cpu-preflight.log`.
- Raw capture (retained on gpu_node):
  `/data/ljy/issue188/primary-0927/suffix-splice-23-27-34/suffix-splice-23-27-34.safetensors`,
  SHA-256 `e498a3e0cf5dbcf99bacb101dcc57cdefab0cf205a642b214fb09942ba7b204c`.
- Accepted library SHA-256:
  `67c53ba259bee5306d2528d41803f37ea618c1577f210650ac2bb4d2be4655eb`.

SHA-256 `qwen35_122b_suffix_splice_23_27_34.py`: `cc83b0433e6461cac0f9337842e8853c805d5750287f690063183a72fed3bbbf`.

SHA-256 `suffix-splice-23-27-34.json`: `151868663cfec2fa4e02d278f370021db2ea864562e10073e5fb20fa57232c07`.

SHA-256 `suffix-splice-23-27-34.log`: `892c784399e3db55f7093f3cda87affe1242f0195a3de8e54902c13aedd590ec`.

SHA-256 `suffix-splice-23-27-34-cpu-preflight.log`: `3d31eac6b9ca2a9caf8370cfc3e67b1ecd4875c862ef708485c09e46a839562e`.
