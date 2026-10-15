# Qwen dense / MoE WorkerOP isolation

October 15, 2026. This update addresses shared-operator effects on Qwen3.6-27B dense. It does not change the EP expansion algorithm or claim completion of the four/eight-GPU gates.

## What changed and why

Previously the MoE build explicitly linked eleven translation units from `models/workerop/qwen3_6_27b_dense`. Several precision patches put optional HF arithmetic into those shared files. The regular dense Make configuration did not enable most of those options, but shared source, registrations and helper changes made the model boundary insufficiently explicit.

Now MoE owns eleven `qwen35_*.cu` translation units in `models/workerop/qwen3_5_122b_moe`, with separate WorkerOP IDs and registration tags. Its mixer/final-norm SOPs select these IDs. The MoE build no longer links dense mixer translation units. Distinct file basenames also prevent Make object-name collisions. Dense keeps its existing IDs and arithmetic.

| Operation | Dense ID | MoE ID | MoE registration |
|---|---:|---:|---|
| RMSNorm | 64 | 186 | `qwen35_122b_rmsnorm` |
| GDN input projection | 76 | 187 | `qwen35_122b_gdn_input_proj` |
| GDN convolution / SiLU | 73 | 188 | `qwen35_122b_gdn_conv_silu` |
| GDN scan preparation | 77 | 189 | `qwen35_122b_gdn_scan_prep` |
| GDN scan | 74 | 190 | `qwen35_122b_gdn_scan` |
| GDN gate normalization | 75 | 191 | `qwen35_122b_gdn_gate_norm` |
| GDN output projection | 69 | 192 | `qwen35_122b_out_proj_accum` |
| QKV projection | 78 | 193 | `qwen35_122b_qkv_proj` |
| QK normalization / RoPE | 70 | 194 | `qwen35_122b_qk_norm_rope` |
| Attention prefill | 71 | 195 | `qwen35_122b_full_attn_prefill` |
| Attention output projection | 79 | 196 | `qwen35_122b_fa_out_proj_accum` |

The GDN/FA descriptor and metadata helpers are private snapshots in the MoE model. Their unencoded fallback constants retain the old values to preserve existing arithmetic; production MoE SOPs explicitly encode the real MoE dimensions. Shared tiling utilities remain read-only. Precision-only helpers (`hf_projection`, `hf_gdn_chunk`, `hf_eager_attention`, `gdn_accumulation`) move from `workerop/common` into the MoE directory. The FFN helper includes the relocated projection helper directly.

The eleven migrated bodies match the previous combined implementation after only namespace, registration, include and comment substitutions; their arithmetic and control flow are unchanged. [Source comparison](workerop_isolation_20261015/source_equivalence.json) records the old commit, inspected commit and file hashes. The entire dense WorkerOP/SOP/model-assembly trees and the common WorkerOP tree match stack ancestor `7dd5cfc81096ff5fa1ed3a36738138c4e887dc56` byte for byte.

## Are gate/up/down the same?

The mathematical form is the same: `h = SiLU(x W_gate) * (x W_up)`, followed by `h W_down`. The deployed paths are different:

| Property | Qwen3.6-27B dense | Qwen3.5-122B-A10B MoE |
|---|---|---|
| Hidden / intermediate dimensions | 5120 / 17408 | 3072 / 1024 per expert |
| Weight selection | One MLP per layer | 256 routed experts, top-8 selection, plus shared expert |
| Gate/up WorkerOP | Common `GateUpSwiGLU`, ID 8 | `MoeGateUp`, ID 184 |
| Down WorkerOP | Dense `DownAccum`, ID 68 | `MoeDown`, ID 185 |
| Residual | Added by dense DownAccum | Added after weighted EP combine |
| Precision path | Original dense arithmetic | Optional segment-dependent HF FFN reductions |

The common `expert_ffn.cu/.cuh` implementation is unchanged. This isolation neither replaces the dense MLP with the MoE FFN nor changes dense gate/up/down.

## Validation and measurement boundary

| Check | Result |
|---|---|
| Both model registrations in one CUDA binary, all MoE precision switches ON | **PASS: 15 golden operators; 0 failed; 0 skipped** |
| MoE SOP registration contract | **PASS** |
| Normal dense real-weight layer-0 MLP | **PASS: T4/32/64/1024** |
| Streamed native MoE 48 layers + final norm | **PASS: T4/32/64/1024, two repeats each** |
| Independent saved-output audit | **PASS** |
| Every endpoint vs October 13 repaired control | **392/392 SHA-256 matches** |

The native source manifest matches all 137 recorded files in the submitted implementation; the three GPU test/reproduction entrypoints also match. [Build-source comparison](workerop_isolation_20261015/build_source_match.json) and the archived library manifest establish this boundary. The final documentation commit does not change that native source.

### Dense MLP numerical results

| Tokens | Final max absolute error | Original atol=0.01, rtol=0.01 |
|---:|---:|---|
| 4 | 1.00135803223e-05 | PASS |
| 32 | 2.14576721191e-05 | PASS |
| 64 | 2.09808349609e-05 | PASS |
| 1024 | 4.24385070801e-05 | PASS |

These are real layer-0 MLP weights and FP32 activations. Relative error near a zero reference can be large; PASS uses the original combined absolute/relative tolerance. Initialization-inclusive adapter timings are not used as operator latency measurements.

### MoE final numerical results

| Tokens | Layers + final | Repeats | Max absolute error | Relative RMS | Out-of-tolerance elements |
|---:|---|---:|---:|---:|---:|
| 4 | 48 + 1 | 2 | 0.000635147094727 | 5.19335157258e-06 | 0 |
| 32 | 48 + 1 | 2 | 0.000504493713379 | 2.68630572616e-06 | 0 |
| 64 | 48 + 1 | 2 | 0.00035285949707 | 2.66603607386e-06 | 0 |
| 1024 | 48 + 1 | 2 | 0 | 0 | 0 |

Repeat 1 has identical output bytes. Every layer also passes numerical, finiteness and route set/order checks. All 392 saved endpoints match the October 13 repaired implementation, not just final outputs. T1024 additionally matches HF bytes at every layer and final norm; shorter inputs pass tolerance and repeat identity without claiming exact HF bytes.

### Per-head CPU checks

| PR | Tested commit | Result |
|---|---|---|
| #216 | `dd8c90a4e476` | 396 passed, 10 skipped in 5.32s |
| #217 | `6646512078cc` | 396 passed, 10 skipped in 4.33s |
| #218 | `92bf78e6fc1a` | 396 passed, 10 skipped in 4.29s |
| #219 | `8c4017657b22` | 396 passed, 10 skipped in 4.27s |
| #220 | `456c25f6fb62` | 396 passed, 10 skipped in 4.48s |
| #221 | `39df6ed5374d` | 396 passed, 10 skipped in 4.42s |
| #222 | `0b659192bda3` | 396 passed, 10 skipped in 4.38s |
| #223 | `25eca20ae7e3` | 409 passed, 10 skipped in 4.36s |
| #224 | `09d850601ff6` | 429 passed, 10 skipped in 4.44s |
| #225 | `dfd4d9ec5a4d` | 432 passed, 10 skipped in 4.40s |
| #226 | `81fec3e97467` | 439 passed, 10 skipped in 4.45s |
| #227 | `f8879ddf41c1` | 456 passed, 10 skipped in 4.63s |
| #229 | `f14d41450d56` | 444 passed, 10 skipped in 5.73s |

Ten skips are native-library/CUDA/model-dependent tests, not GPU passes. All thirteen heads also pass the proposed #232 architecture source contracts and `git diff --check`. The final #229 documentation/evidence commit is later than its recorded test commit; GPU/native files are unchanged.

[Machine-readable summary](workerop_isolation_20261015/validation-summary.json), [392 endpoint comparisons](workerop_isolation_20261015/endpoint-comparison.json), [exact CPU heads](workerop_isolation_20261015/head_checks.json), [local test logs](workerop_isolation_20261015/local_checks.tar.gz), and [raw GPU reports/build logs](workerop_isolation_20261015/gpu_reports.tar.gz). The GPU archive includes the first failed build/environment/test logs and the successful reruns. It excludes checkpoints, binaries and large F32 outputs; those remain at `/datapool/BESTTOOLBOX/gpu-daemon/data/results/workerop_isolation_20261015` on the measurement server.


The GPU validation uses one authorized A800 80GB PCIe, CUDA 12.6, Torch 2.6.0+cu124 and Transformers 5.14.1. MoE acceptance uses `sm_80`, W80, max devices 8, max tokens 10240, token buffers 15, `GDN_HF_OPERANDS=1 GDN_HF_CHUNK=1 FA_HF_OPERANDS=1 MOE_HF_FFN=1 ROUTER_ACCUM=5 EP_SUM_PREFIX=8 GDN_ACCUM=0`. Capacity 8 is not an eight-GPU execution claim.

No new latency A/B is assigned to the renaming/isolation change. Source equivalence and precision tests cannot establish a measured 0% performance difference. The [October 13 feature ablations](precision_pr_validation_20261013/PRECISION_PR_DETAILS.md) retain their original frozen source and measurements; they are MoE feature costs, not dense slowdowns or new-head timings.

### Test harness and environment corrections

The first coexistence run passed 13 golden operators and failed two output-projection cases. The direct test adapter constructed a zeroed `TileCtx` without the residual flag that production non-TP `BuildTileCtx` supplies. The adapter now sets `tp_degree_=1`, `tp_rank_=0`, `adds_residual_=true`. No production dense operator or golden tolerance was changed. The raw first failure and rerun are retained.

The first MoE library build exposed an include still pointing at the old common helper location; #220 now includes the private helper. The first Python load used Conda's older `libstdc++`, which lacks `GLIBCXX_3.4.32` required by the server compiler. The rerun selected the server's compatible system C++ runtime with a process-local `LD_PRELOAD`; no global environment was modified.

## Reproduce

Use the combined delivery branch for the executable reproduction workflow. Python benchmarks remain under `python/benchmarks/qwen35`; the shell launcher is under `scripts/benchmark`. Set paths for the actual host and select an authorized GPU UUID:

```bash
export TAPID_PYTHON=/path/to/env/bin/python3
export TAPID_ISOLATION_OUT=/absolute/path/to/fresh-results
export TAPID_CCCL_INCLUDE=/path/to/cccl/include
export TAPID_DENSE_CHECKPOINT=/path/to/Qwen3.6-27B
export TAPID_MOE_CHECKPOINT=/path/to/Qwen3.5-122B-A10B
export TAPID_REFERENCE48=/path/to/reference48
export CUDA_VISIBLE_DEVICES=GPU-your-authorized-uuid
export TAPID_ARCH=sm_80
export TAPID_NVCC=/usr/local/cuda-12.6/bin/nvcc
export PATH=/usr/local/cuda-12.6/bin:$PATH
export TAPID_GPU_LOCK=/absolute/path/to/shared-gpu.lock
bash scripts/benchmark/run_qwen_workerop_isolation.sh
```

On the measured host only, the Conda C++ runtime was older than the system compiler. The run additionally used `export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6`. Select a runtime compatible with your compiler; this path is not a portable requirement. The runner needs Torch, Transformers, safetensors, a CUDA compiler, CCCL and `flock`. It builds the dense and MoE libraries separately, and a coexistence binary with all MoE precision switches enabled while both models' workers are linked. Missing golden cases fail the shell gate rather than counting as a successful skipped test.

`reference48` contains the pinned HF oracle's initial embeddings and every layer/final endpoint for the specified token inputs. It is not model weights. See the existing [reference and full48 reproduction instructions](pr_delivery/precision-full48-audit.md). Native outputs feed subsequent native layers; HF intermediate outputs are not inserted into that propagation chain. The independent saved-byte audit is a separate final step.

Local source checks:

```bash
PYTHONPATH=python:. python3 -m pytest -q tests/ut/python
git diff --check
bash -n scripts/benchmark/run_qwen_workerop_isolation.sh
```

Architecture checks were also run with the proposed trusted contract from #232. These local results do not replace GitHub checks running the default branch's trusted workflow.

## PR ownership and remaining integration work

| PR | Isolation update |
|---|---|
| #216 | Introduce private mixer sources, IDs, helpers and SOP bindings; restore dense implementations; add model-isolation source contracts |
| #217 | Keep projection/operand precision changes in private MoE files |
| #218 | Keep the HF chunk implementation and descriptors private to MoE |
| #219 | Keep attention precision changes and helper files private to MoE |
| #220 | Point the MoE FFN helper at the relocated projection helper |
| #221–#226 | Propagate necessary stack ancestors, preserving each PR's original scope |
| #227 | Propagate the same ancestors to the optional controller branch |
| #229 | Coexistence regression, executable reproduction, evidence and documentation |

#210–#215, #228 and #232 are not changed by this isolation update. The PRs remain stacked toward `codex/issue188-ep`; this is not a merge to `main` or the default branch.

A read-only merge preview against default branch `8f9d605` (`vllm_qwen3-6-27B_dev`) preserves the latest upstream dense WorkerOP/SOP/model-assembly and common WorkerOP trees byte for byte, including upstream dense decode changes. The complete stack still has seven integration conflicts outside this operator isolation: `Makefile`, `include/core/shared/capacity.cuh`, `include/core/shared/config.cuh`, `python/tapid/bench/abi.py`, `src/core/host_side/host_scheduler.cu`, `src/core/host_side/pyshim.cu`, and `tests/ut/python/test_bench_abi.py`. This preview is not a build or GPU test of a resolved merge.

The new tests do not certify dense full-model prefill/decode, every intermediate PR on CUDA, fresh cross-card migration/help, resident full48 prompt-to-token inference, or eight-A100 acceptance. Jianyu owns the final four-GPU gate. Current-head reviews and online gates must be satisfied separately; no merge or gate waiver is performed here.
