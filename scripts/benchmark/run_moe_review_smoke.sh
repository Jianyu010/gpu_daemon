#!/usr/bin/env bash
set -euo pipefail
: "${TAPID_REPO:?set repository checkout}"
: "${TAPID_PYTHON:?set Python with CUDA torch and safetensors}"
: "${TAPID_CHECKPOINT:?set pinned Qwen3.5 checkpoint}"
: "${TAPID_REFERENCE48:?set full48 oracle directory}"
: "${TAPID_REVIEW_OUT:?set a fresh result directory}"
: "${TAPID_CCCL_INCLUDE:?set CCCL include directory}"
: "${CUDA_VISIBLE_DEVICES:?select only the authorized GPU UUID}"
TAPID_ARCH=${TAPID_ARCH:-sm_80}
TAPID_GPU_LOCK=${TAPID_GPU_LOCK:-$(dirname "$TAPID_REVIEW_OUT")/moe_review_gpu.lock}
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_MODULE_LOADING=EAGER CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1
unset PYTORCH_CUDA_ALLOC_CONF
mkdir "$TAPID_REVIEW_OUT"
exec 9>"$TAPID_GPU_LOCK"
flock -x 9
cd "$TAPID_REPO"
RUNNER=python/benchmarks/qwen35
"$TAPID_PYTHON" "$RUNNER/build_profile_library.py" --arch "$TAPID_ARCH" --build-dir "$TAPID_REVIEW_OUT/build-timeline" --workers 32 --max-devices 8 --max-tokens 640 --token-buffers 2 --gdn-hf-operands --gdn-hf-chunk --fa-hf-operands --moe-hf-ffn --worker-timeline --cccl-include "$TAPID_CCCL_INCLUDE"
"$TAPID_PYTHON" "$RUNNER/build_profile_library.py" --arch "$TAPID_ARCH" --build-dir "$TAPID_REVIEW_OUT/build-long" --workers 80 --max-devices 8 --max-tokens 10240 --token-buffers 15 --gdn-hf-operands --gdn-hf-chunk --fa-hf-operands --moe-hf-ffn --cccl-include "$TAPID_CCCL_INCLUDE"
make moe-clock-probe ARCH="$TAPID_ARCH" BUILD_DIR="$TAPID_REVIEW_OUT/build-clock"
"$TAPID_PYTHON" -u "$RUNNER/profile_window_smoke.py" --checkpoint "$TAPID_CHECKPOINT" --reference-dir "$TAPID_REFERENCE48" --lib "$TAPID_REVIEW_OUT/build-timeline/libtapid_profile_py.so" --clock-lib "$TAPID_REVIEW_OUT/build-clock/libmoe_clock.so" --gpu 0 --physical-gpu-label "${TAPID_GPU_LABEL:-0}" --output-dir "$TAPID_REVIEW_OUT/window" > "$TAPID_REVIEW_OUT/window.log" 2>&1
"$TAPID_PYTHON" -u "$RUNNER/qwen35_122b_streamed.py" --checkpoint "$TAPID_CHECKPOINT" --reference-dir "$TAPID_REFERENCE48" --lib "$TAPID_REVIEW_OUT/build-long/libtapid_profile_py.so" --layers 48 --gpu 0 --candidate hf-moe-ffn --require-build-provenance --token-lengths 4,32,64,1024 --repeats 2 --work-slabs 9 --timeout-ms 180000 --output-dir "$TAPID_REVIEW_OUT/full48" > "$TAPID_REVIEW_OUT/full48.log" 2>&1
"$TAPID_PYTHON" "$RUNNER/qwen35_122b_streamed_identity.py" --report "$TAPID_REVIEW_OUT/full48/report.json" --reference-dir "$TAPID_REFERENCE48" --output "$TAPID_REVIEW_OUT/full48/identity-audit.json" > "$TAPID_REVIEW_OUT/identity-audit.log" 2>&1
printf '%s\n' 'PASS: native Window and strict full48 acceptance; see raw reports.'
