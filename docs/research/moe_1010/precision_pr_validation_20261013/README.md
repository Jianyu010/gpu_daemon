# Precision PR measurements and reproducibility

These are the frozen **A800, single-card, prefill** measurements collected on
October 13, 2026. The full feature removal table, before/after implementation,
accuracy gate and per-operation costs are in
[PRECISION_PR_DETAILS.md](PRECISION_PR_DETAILS.md). They describe source commit
`7cb27b743abe75ab74adb41277d2276c0af60ce3` and native source manifest
`3dd4f0bb8cb30e97b41a02a0e2a8712ee7adff80348d6a5fd3a7ccc44d18f766`.
The [PR review repairs](../PR_REVIEW_20261013.md) have a separate validation
record. Historical latency numbers are not relabeled as timings of the repaired
heads, an eight-GPU speedup, or full48 resident inference.

## Regenerate all reported tables and figures without a GPU

Run from the repository root using Python 3.10 or newer. Model weights, CUDA
libraries and native F32 outputs are not needed for this mode.

```bash
python3 -m venv .venv-report
. .venv-report/bin/activate
python -m pip install -r python/benchmarks/qwen35/precision/requirements-report.txt
TAPID_PYTHON=python bash scripts/benchmark/run_precision_pr_ablation.sh \
  from-evidence --work-dir /absolute/path/new-precision-report
```

The command verifies both archived-report SHA256 files, extracts reports,
recalculates P50/P95 and paired-round ranges from the individual samples,
rebuilds the accuracy table from every saved endpoint record, and renders:

- `results/PRECISION_PR_DETAILS.md` and `results/RESULTS.md`;
- `results/accuracy_by_layer.csv`: 3,778 measured endpoint rows;
- `results/native_performance_cases.csv`: 72 native timing cases;
- `results/precision_pr_latency_effects.{png,pdf}`;
- `results/full48_precision_error_heatmap.{png,pdf}` and the mixer-cost figures;
- `verification.json`: exact comparison of reconstructed numerical summaries
  and both CSV files with the tracked data. A mismatch makes the command fail.

This documented command was executed successfully. See
[report_regeneration.json](../pr_review_fixes_20261013/report_regeneration.json).
Matplotlib and font versions can change pixels; numeric tables must agree.
Use a fresh work directory. Extracted historical scripts are archived evidence;
the maintained executable sources are under `python/benchmarks/qwen35/precision/`.

## Rerun the frozen numerical and performance experiment on a GPU

Use an authorized sm80 GPU with enough free HBM for the long runtime arena
(the original run used an otherwise idle A800 80GB). Select its UUID explicitly.
The reported software stack was Python 3.10, Torch **2.6.0+cu124**,
Transformers **5.14.1**, CUDA Toolkit **12.6.85**, and CCCL **12.9.27**.
Install those CUDA dependencies in the GPU environment and install the report
requirements above. The preflight checks Torch/Transformers versions and all
reference-file hashes. Hardware, host scheduling and CUDA differences can
change performance and arithmetic; keep new measurements separate.

Download the complete checkpoint at revision
`dc4d348443bc740c68e2d77492492c11606384d5` and generate the FP32 HF oracle.
The oracle is the set of saved embedding, mixer, router and residual tensors
for deterministic T4/32/64/1024 inputs. It is not a second model checkpoint.
The download keeps pinned `.tree` metadata used to identify the revision.

```bash
export TAPID_PYTHON=/absolute/path/cuda-environment/bin/python
export CUDA_VISIBLE_DEVICES=GPU-your-authorized-id
export CUDA_HOME=/usr/local/cuda-12.6
export PATH="$CUDA_HOME/bin:$PATH"
# Only if your environment needs the same system-libstdc++ workaround:
# export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6

"$TAPID_PYTHON" python/benchmarks/qwen35/download_checkpoint.py \
  --destination /absolute/path/Qwen3.5-122B-A10B \
  --revision dc4d348443bc740c68e2d77492492c11606384d5
"$TAPID_PYTHON" python/benchmarks/qwen35/qwen35_122b_reference.py \
  --checkpoint /absolute/path/Qwen3.5-122B-A10B \
  --output-dir /absolute/path/reference48 \
  --device cuda:0 --layers 48 --stream --token-lengths 4,32,64,1024

bash scripts/benchmark/run_precision_pr_ablation.sh prepare \
  --work-dir /absolute/path/new-precision-experiment \
  --python "$TAPID_PYTHON" \
  --checkpoint /absolute/path/Qwen3.5-122B-A10B \
  --reference-dir /absolute/path/reference48 \
  --cuda-home "$CUDA_HOME" \
  --cccl-include /absolute/path/cccl/nvidia/cuda_cccl/include \
  --gpu-uuid "$CUDA_VISIBLE_DEVICES" --gpu-label 3 \
  --gpu-lock /absolute/path/shared-gpu-test.lock
bash scripts/benchmark/run_precision_pr_ablation.sh preflight \
  --config /absolute/path/new-precision-experiment/config.json
bash scripts/benchmark/run_precision_pr_ablation.sh run \
  --config /absolute/path/new-precision-experiment/config.json
```

`prepare` exports isolated, source-pinned checkouts, verifies the native
manifest, and applies the two independent experiment switches. It does not
edit the caller's checkout or launch CUDA. The defaults preserve the original
math. The `run` command, on a fresh prepared directory, executes in this order:

1. Build the ten original arms before timing, using separate object directories.
2. Build and run the unmodified posted full48 control, then audit saved bytes.
3. Run the original every-layer ablations; preserve the first actual failure,
   then propagate rejected T1024 results through final norm. Run the original
   Python-interface timing suite separately.
4. Run the three-arm native C-ABI timing wave.
5. Build the tie-only and legacy router/norm group controls; measure ten arms
   in three randomized rounds and run their full48 accuracy checks.
6. Build and measure the prefix-only removal against its separate full control.
7. Collect all 14 accuracy configurations and 72 native timing cases and render
   the Markdown, CSV and PNG/PDF deliverables.

Each native timing case has two warmups plus seven profile-off samples in each
of three processes (21 samples), and one all-job mode=3 profile per process.
First-four-layer request latency and single-mixer latency are reported
separately. WorkerOP body time is summed across workers, not GPU wall time.
The elementwise gate stays `abs(native-HF) <= .01 + .01*abs(HF)`.
A failed feature removal remains failed even after its long propagation finishes.

The prefix-only and router0 counterfactuals deliberately compile incompatible
math combinations in the **frozen experimental source**. The repaired
production PRs reject those combinations at build time. Do not remove the
production guards to run an ablation on a newer tree.

## Validate the repaired implementation

Use the current checkout rather than the frozen ablation source:

```bash
export TAPID_REPO="$PWD"
export TAPID_CHECKPOINT=/absolute/path/Qwen3.5-122B-A10B
export TAPID_REFERENCE48=/absolute/path/reference48
export TAPID_REVIEW_OUT=/absolute/path/new-pr-review-run
export TAPID_CCCL_INCLUDE=/absolute/path/cccl/nvidia/cuda_cccl/include
export TAPID_GPU_LOCK=/absolute/path/shared-gpu-test.lock
export TAPID_GPU_LABEL=3
export TAPID_ARCH=sm_80
bash scripts/benchmark/run_moe_review_smoke.sh
```

Keep `TAPID_PYTHON`, `CUDA_VISIBLE_DEVICES` and the CUDA path from above.
This Linux launcher builds fresh W32 timeline and W80 long libraries, builds
`libmoe_clock.so`, checks two real prefill requests in one explicit Window,
then runs strict full48 acceptance and the independent saved-byte audit.
Its logs, JSON and interval CSV are retained in `TAPID_REVIEW_OUT`.
The complete global gate requires numerical tolerance, router set/order
matching, finiteness, and repeat identity at **every layer and final norm**.
The single-card test does not replace the eight-card EP/help run.
