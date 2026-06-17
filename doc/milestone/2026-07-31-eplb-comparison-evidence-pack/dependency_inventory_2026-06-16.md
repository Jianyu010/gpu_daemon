# L20X-4 Dependency Inventory - 2026-06-16

## Scope

Read-only dependency inventory for preparing the vLLM side of the TAPID vs vLLM EPLB comparison on `L20X-4`.

No GPU workload was launched. No packages were installed. No files were deleted. Secret/token values were not printed.

Raw logs:
- `probe_logs/L20X-4_dependency_inventory_2026-06-16.txt`
- `probe_logs/L20X-4_python312_metadata_2026-06-16.txt`
- earlier context logs in `probe_logs/L20X-4_*_2026-06-16.txt`

## Runtime Shape

- SSH alias: `L20X-4`
- Runtime hostname: `dedicated-developjob-hsliu-vllm-cu130-dtz6a-f7b68b59f-qn2vm`
- OS: Ubuntu 22.04.5 LTS
- Kernel: `5.10.134-16.103.al8.x86_64`
- User: `root`
- Environment: Kubernetes/containerd job-scoped container
  - cgroup paths include `kubepods`
  - mountinfo includes `cri-containerd` overlay paths

This is not a bare-metal host shell. Docker-style image inspection is not available from inside this container.

## GPU State

Known from the light probe:
- 4 x `NVIDIA L20X`
- each GPU reports about `143771 MiB`
- all four GPUs were idle during the earlier probe
- topology reports `NV18` links among the four GPUs

The deeper inventory attempted an invalid `nvidia-smi --query-gpu` field for `cuda_version`, so the per-GPU CSV in that specific log failed. The earlier GPU inventory remains the usable GPU summary.

## Disk / Permissions

- Root filesystem: `3.5T` total, `2.3T` used, `1.3T` available.
- `/home/jylong` is readable and writable.
- `/home/jylong/GPU_Daemon` is readable and writable.
- `/tmp` is writable.
- `quota` command is unavailable.
- Open files soft limit: `1024`.

Important path state:
- `/home/jylong/GPU_Daemon` exists, but is not a git checkout.
- It contains `Makefile`, `include`, `src`, `tests`, and `build`.
- Existing build artifacts include `phase4_e2e_runner` dated `2026-06-15`.

## CUDA / Compiler Toolchain

Available:
- `nvcc`: `/usr/local/cuda/bin/nvcc`
- CUDA compilation tools: `13.0`, `V13.0.88`
- `gcc`: `11.4.0`
- `g++`: `11.4.0`
- `make`: `4.3`
- `ninja`: `/usr/local/bin/ninja`
- `git`: `2.34.1`
- `curl`, `wget`, `tar`, `gzip`, `unzip`, `ldd`, `ldconfig`

Missing:
- `cmake`
- `git-lfs`
- `rsync`

CUDA path note:
- `/usr/local/cuda/bin` is not in the default non-interactive SSH `PATH`.
- Use:

```bash
export PATH=/usr/local/cuda/bin:$PATH
make ARCH=sm_89
```

CUDA libraries observed include CUDA 13 and CUDA 12 runtime/math libraries. NCCL is present as system libraries and Python package metadata.

## Python / vLLM

Default Python:
- `/usr/bin/python3` is Python `3.10.12`
- no `pip`
- no visible vLLM/torch/transformers packages

vLLM Python:
- `/usr/bin/python3.12` is Python `3.12.13`
- `/usr/local/bin/vllm` uses `#!/usr/bin/python3.12`

Python 3.12 package metadata:

| Package | Version |
|---|---|
| `vllm` | `0.23.0` |
| `torch` | `2.11.0` |
| `transformers` | `4.57.6` |
| `huggingface-hub` | `0.36.2` |
| `modelscope` | `1.36.2` |
| `triton` | `3.6.0` |
| `numpy` | `2.2.6` |
| `safetensors` | `0.8.0` |
| `ray` | `2.55.1` |
| `nvidia-nccl-cu12` | `2.27.5` |
| `nvidia-nccl-cu13` | `2.28.9` |

vLLM version file:
- version: `0.23.0`
- commit id: `g0fc695fc6`

Current blocker:

```text
ImportError: /usr/local/lib/python3.12/dist-packages/torch/lib/libtorch_cuda.so:
undefined symbol: ncclDevCommDestroy
```

This happens before `vllm --version` can complete. The environment has both CUDA 12 and CUDA 13 NCCL Python distributions plus system NCCL `2.28.9`; the next diagnostic should determine which `libnccl.so` torch is actually loading.

## vLLM EPLB Support Hints

Static grep of the installed vLLM tree found EPLB support:
- `vllm/config/parallel.py`
  - `enable_expert_parallel`
  - `enable_eplb`
  - `eplb_config`
  - `num_redundant_experts`
- `vllm/distributed/eplb/*`
- `vllm/models/deepseek_v4/*` includes explicit EPLB integration paths

Because vLLM import currently fails, this is only static evidence. Runtime flag validation is still blocked.

## Container / Image Tooling

Unavailable inside the probed environment:
- `docker`
- `podman`
- `nerdctl`
- `crictl`
- `ctr`
- `kubectl`
- `singularity`
- `apptainer`
- `enroot`
- `nvidia-ctk`
- `nvidia-container-cli`

Result: I cannot list Docker/container images from inside this SSH session. The environment is already inside a Kubernetes/containerd runtime, but image names are not exposed by the tools available in the container. The hostname suggests a vLLM CUDA 13.0 image/job (`vllm-cu130`), but that is an inference from naming, not a verified image tag.

## Auth / Secrets

Environment variables checked and redacted:
- `HF_HOME`: unset
- `HUGGINGFACE_HUB_CACHE`: unset
- `TRANSFORMERS_CACHE`: unset
- `HF_DATASETS_CACHE`: unset
- `HF_TOKEN`: unset
- `HUGGING_FACE_HUB_TOKEN`: unset
- `MODELSCOPE_CACHE`: unset
- `MODELSCOPE_API_TOKEN`: unset
- `VLLM_USE_MODELSCOPE`: unset
- proxy variables: unset

Token/netrc files checked:
- no `/root/.cache/huggingface/token`
- no `/home/jylong/.cache/huggingface/token`
- no `/root/.netrc`
- no `/home/jylong/.netrc`
- no `/root/.huggingface/token`
- no `/home/jylong/.huggingface/token`

Conclusion: no Hugging Face or ModelScope auth token was visible in the checked env/files. Public model access works; gated/private downloads would not.

## Model Availability

Visible local caches:
- `/home/jylong`: small, about `8.0M`; no target Qwen cache.
- `/root/.cache`: large, about `578G`.
- `/root/.cache/huggingface/hub` contains smaller Qwen model caches:
  - `Qwen/Qwen2.5-7B-Instruct`
  - `Qwen/Qwen2.5-Omni-7B`
  - `Qwen/Qwen3-0.6B`
  - `Qwen/Qwen3-1.7B`
  - `Qwen/Qwen3-4B`
  - `Qwen/Qwen3-32B`
- no local cache was found for:
  - `Qwen/Qwen3.5-122B-A10B`
  - `Qwen/Qwen3.6-35B-A3B`

Note: project convention says new project/model state should be under `/home/jylong`, not `/root/...`. Existing `/root/.cache` is therefore useful only as evidence of previous activity, not as the desired landing location.

## Internet / Authorization Reachability

HTTP checks were metadata/HEAD only. No model weights were downloaded.

Reachable:
- `https://huggingface.co/`: HTTP 200
- `https://modelscope.cn/`: HTTP 200
- `https://pypi.org/simple/vllm/`: HTTP 200
- `https://github.com/`: HTTP 200

Target model metadata:
- `https://huggingface.co/api/models/Qwen/Qwen3.5-122B-A10B`: HTTP 200
- `https://huggingface.co/api/models/Qwen/Qwen3.6-35B-A3B`: HTTP 200
- Qwen3.5 config resolve path: HTTP 200 after redirect
- Qwen3.6 config resolve path: HTTP 200 after redirect

Observed Hugging Face rate limit headers:
- pages: `100 / 300s` window, one probe saw remaining `98`
- API: `500 / 300s` window, probes saw remaining `499`
- resolvers: `3000 / 300s` window, probes saw remaining `2999`

Conclusion: internet access is present and both target Qwen repos/configs are publicly visible from `L20X-4`. Large model downloads remain untested and should be planned carefully because target weights are not currently cached.

## Readiness Summary

Ready:
- CUDA compiler and core GNU toolchain are usable after PATH correction.
- Network access to Hugging Face, ModelScope, PyPI, and GitHub works.
- Target Qwen model metadata/configs are publicly reachable.
- Disk has about `1.3T` free in the visible overlay filesystem.
- vLLM 0.23.0 is installed with static EPLB support present in source.

Blocked / Missing:
- vLLM cannot import due to torch/NCCL symbol mismatch.
- Target Qwen3.5/Qwen3.6 model weights are not cached.
- No visible HF/ModelScope auth token.
- No Docker/container image listing tools are available from inside the current container.
- `/home/jylong/GPU_Daemon` is not a git checkout.
- `cmake`, `git-lfs`, and `rsync` are missing.

## Next Diagnostics Before Running Benchmarks

1. Diagnose torch/NCCL library resolution:
   - inspect `ldd /usr/local/lib/python3.12/dist-packages/torch/lib/libtorch_cuda.so`
   - compare loaded `libnccl.so` against installed cu12/cu13 NCCL packages
   - avoid changing packages until the loaded library path is known

2. Choose the model cache location under `/home/jylong`.
   - Avoid placing new model/project state under `/root`.
   - Expect large downloads for Qwen3.5/Qwen3.6 because target caches are absent.

3. Put a real git checkout under `/home/jylong/GPU_Daemon`.
   - The current partial copy can compile, but it cannot track scripts/docs/probe changes reliably.

4. Decide whether missing tools matter for the vLLM path:
   - `git-lfs` may matter for some model/artifact workflows.
   - `rsync` matters for quick local-to-server sync unless using `scp`/git.
   - `cmake` may matter for native extensions or future build paths, but current TAPID Makefile path does not require it.
