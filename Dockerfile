FROM nvidia/cuda:12.3.1-devel-ubuntu22.04

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

WORKDIR /work
COPY . .

# Compile-only: no GPU needed. sm_80 is sufficient for syntax + static-assert checks.
ARG ARCH=sm_80
RUN make clean && make ARCH=${ARCH} all \
        datablock-test \
        qwen36-client-test \
        qwen36-rmsnorm-gpu-test \
        qwen36-fullpath-watchdog-gpu-test \
        test-contracts \
        test-device-agent-contracts \
        test-decoder-contracts \
        test-host-command-contracts \
        test-phase4-contracts \
        test-daemon-layout \
        test-jobissuer-pipeline-source \
        test-command-exercise-source \
        test-phase3c-source-contracts \
        phase5b-step1-model-format-test \
        test-phase4b-shutdown-contracts \
    2>&1 | tee /build.log \
    && ./build/qwen36_client_test \
    && echo "=== docker compile+contracts: OK ==="

CMD ["/bin/sh", "-c", \
     "echo '=== Build OK. Run E2E on Node_H200. ===' && echo 'phase3_e2e_runner:' && ls -lh /work/build/phase3_e2e_runner"]
