#!/usr/bin/env bash
# Reproduce dense/MoE isolation on one explicitly selected CUDA device.
set -euo pipefail
: "${TAPID_PYTHON:?Python with torch, transformers and safetensors}"
: "${TAPID_ISOLATION_OUT:?Fresh absolute result directory}"
: "${TAPID_CCCL_INCLUDE:?CCCL include directory}"
: "${TAPID_DENSE_CHECKPOINT:?Local Qwen3.6-27B checkpoint}"
: "${TAPID_MOE_CHECKPOINT:?Local Qwen3.5-122B-A10B checkpoint}"
: "${TAPID_REFERENCE48:?Full48 MoE oracle directory}"
: "${CUDA_VISIBLE_DEVICES:?Select the authorized GPU UUID}"
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
TAPID_ARCH=${TAPID_ARCH:-sm_80}
TAPID_NVCC=${TAPID_NVCC:-nvcc}
export PYTHONPATH="$ROOT/python:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_MODULE_LOADING=EAGER
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TAPID_ISOLATION_OUT"
exec 9>"${TAPID_GPU_LOCK:-$TAPID_ISOLATION_OUT/gpu.lock}"
flock -x 9
cd "$ROOT"
flags=(-Iinclude -I. "-I$TAPID_CCCL_INCLUDE" -std=c++17 -O2 -rdc=true
       "-arch=$TAPID_ARCH" -DTAPID_WORKERS=80 -DTAPID_MAX_DEVICES=8
       -DTAPID_MAX_TOKENS=10240 -DTAPID_TOKEN_BUFFERS=15)

# Deliberately link both model implementations and enable every MoE precision
# switch in the same binary. Dense IDs still run the original arithmetic.
"$TAPID_NVCC" "${flags[@]}" -DTAPID_GDN_HF_OPERANDS=1 -DTAPID_GDN_HF_CHUNK=1 \
    -DTAPID_FA_HF_OPERANDS=1 -DTAPID_MOE_HF_FFN=1 -DTAPID_ROUTER_ACCUMULATION=5 \
    -DTAPID_GDN_ACCUMULATION=0 -DTAPID_EP_SUM_PREFIX=8 \
    tests/ut/models/qwen27b_kernel_test.cu src/core/shared/registries.cu \
    src/core/shared/auxiliary.cu models/workerop/common/*.cu \
    models/workerop/qwen3_6_27b_dense/*.cu \
    models/workerop/qwen3_5_122b_moe/qwen35_*.cu \
    -o "$TAPID_ISOLATION_OUT/dense_moe_coexistence" \
    > "$TAPID_ISOLATION_OUT/coexistence-build.log" 2>&1
"$TAPID_PYTHON" scripts/gen_golden.py --out "$TAPID_ISOLATION_OUT/golden" \
    --gdn-from-transformers > "$TAPID_ISOLATION_OUT/golden.log" 2>&1
"$TAPID_ISOLATION_OUT/dense_moe_coexistence" --require-moe-isolation \
    --golden-dir "$TAPID_ISOLATION_OUT/golden/tiny" \
    > "$TAPID_ISOLATION_OUT/coexistence-f32.log" 2>&1
grep -Eq '^ALL PASS  +[1-9][0-9]* passed, 0 failed, 0 skipped$' \
    "$TAPID_ISOLATION_OUT/coexistence-f32.log"
make MODEL=qwen3_5_122b_moe ARCH="$TAPID_ARCH" \
    CCCL_INCLUDE="$TAPID_CCCL_INCLUDE" BUILD_DIR="$TAPID_ISOLATION_OUT/build-contract" \
    qwen35-sop-registration-test > "$TAPID_ISOLATION_OUT/sop-build.log" 2>&1
"$TAPID_ISOLATION_OUT/build-contract/qwen35_sop_registration_test" \
    > "$TAPID_ISOLATION_OUT/sop-registration.log" 2>&1

make -j4 MODEL=qwen3_6_27b_dense ARCH="$TAPID_ARCH" WORKERS=80 \
    MAX_DEVICES=8 MAX_TOKENS=10240 TOKEN_BUFFERS=15 \
    CCCL_INCLUDE="$TAPID_CCCL_INCLUDE" BUILD_DIR="$TAPID_ISOLATION_OUT/build-dense" \
    tapid-pyshim > "$TAPID_ISOLATION_OUT/dense-build.log" 2>&1
for rows in 4 32 64 1024; do
    "$TAPID_PYTHON" tests/st/real_weights/qwen36_mlp_gate.py \
        --checkpoint "$TAPID_DENSE_CHECKPOINT" --rows "$rows" --gpu 0 \
        --activation-dtype f32 --lib "$TAPID_ISOLATION_OUT/build-dense/libtapid_py.so" \
        --report "$TAPID_ISOLATION_OUT/dense-mlp-T$rows.json" \
        > "$TAPID_ISOLATION_OUT/dense-mlp-T$rows.log" 2>&1
done

# Build provenance is mandatory; an existing build is accepted only by the
# runner's source/flag/hash validation, never by filename alone.
if [[ ! -f "$TAPID_ISOLATION_OUT/build-moe/libtapid_profile_py.build.json" ]]; then
    "$TAPID_PYTHON" python/benchmarks/qwen35/build_profile_library.py \
        --arch "$TAPID_ARCH" --build-dir "$TAPID_ISOLATION_OUT/build-moe" \
        --workers 80 --max-devices 8 --max-tokens 10240 --token-buffers 15 \
        --gdn-hf-operands --gdn-hf-chunk --fa-hf-operands --moe-hf-ffn \
        --cccl-include "$TAPID_CCCL_INCLUDE"
fi
"$TAPID_PYTHON" -u python/benchmarks/qwen35/qwen35_122b_streamed.py \
    --checkpoint "$TAPID_MOE_CHECKPOINT" --reference-dir "$TAPID_REFERENCE48" \
    --lib "$TAPID_ISOLATION_OUT/build-moe/libtapid_profile_py.so" --layers 48 --gpu 0 \
    --candidate hf-moe-ffn --require-build-provenance \
    --token-lengths 4,32,64,1024 --repeats 2 --work-slabs 9 --timeout-ms 180000 \
    --output-dir "$TAPID_ISOLATION_OUT/full48" > "$TAPID_ISOLATION_OUT/full48.log" 2>&1
"$TAPID_PYTHON" python/benchmarks/qwen35/qwen35_122b_streamed_identity.py \
    --report "$TAPID_ISOLATION_OUT/full48/report.json" --reference-dir "$TAPID_REFERENCE48" \
    --output "$TAPID_ISOLATION_OUT/full48/identity-audit.json" \
    > "$TAPID_ISOLATION_OUT/identity-audit.log" 2>&1
