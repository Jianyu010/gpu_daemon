# vLLM EPLB Environment Probe - 2026-06-16

## Scope

Light, read-only probe for the vLLM side of the TAPID vs vLLM EPLB comparison.

Actions performed:
- SSH connectivity checks for `L20X-4` and `Node_H200`.
- GPU inventory and process checks via `nvidia-smi`.
- Python/vLLM/CUDA/container environment checks.
- Qwen model-cache directory search in common locations.
- No GPU workload launched.
- No process killed.
- No files deleted or modified on the remote hosts.

DeepSeek-V2-Lite is out of active scope. Existing DeepSeek-based scripts are scaffolding only; target models are the Qwen models in `monthly_milestone_workplan.md`.

Raw logs:
- `probe_logs/L20X-4_probe_2026-06-16.txt`
- `probe_logs/L20X-4_followup_2026-06-16.txt`
- `probe_logs/L20X-4_vllm_wrapper_2026-06-16.txt`
- `probe_logs/L20X-4_cuda_followup_2026-06-16.txt`
- `probe_logs/L20X-4_nvcc_version_2026-06-16.txt`
- `probe_logs/Node_H200_probe_2026-06-16.txt`
- `probe_logs/Node_H200_jylong_connect_2026-06-16.txt`
- `probe_logs/Node_H200_ssh_config_2026-06-16.txt`

Detailed follow-up:
- `dependency_inventory_2026-06-16.md`

## Server Convention

- Preferred host: `L20X-4`.
- Fallback host: `Node_H200`.
- Project work should land under `/home/jylong`, not `/root/jylong` or any `/root/...` project path.

MnemonicOS still retrieved stale `Node_H200`/`/root/jylong` notes during this session. Treat those notes as contested for current GPU_Daemon work.

## `L20X-4`

### Access

- SSH succeeded with alias `L20X-4`.
- Remote identity observed by SSH: `whoami=root`, `HOME=/root`.
- Runtime hostname: `dedicated-developjob-hsliu-vllm-cu130-dtz6a-f7b68b59f-qn2vm`.
- This is a Kubernetes/containerd job-scoped environment rather than a bare host login. `/proc/1/cgroup` and mountinfo show `kubepods` and `cri-containerd` paths.

### Project Paths

Observed:
- `/home/jylong` exists.
- `/home/jylong/GPU_Daemon` exists.
- `/home/jylong/local/software/GPU_Daemon` is missing.
- `/root/jylong` and `/root/jylong/GPU_Daemon` are missing.

`/home/jylong/GPU_Daemon` is present, but it is not a git checkout (`git rev-parse` reports "not a git repository"). It appears to be a partial source/build copy with `Makefile`, `include`, `src`, `tests`, and `build`.

### GPU State

Observed GPUs:

| GPU | Model | Total MiB | Used MiB | Util % |
|---|---|---:|---:|---:|
| 0 | NVIDIA L20X | 143771 | 0 | 0 |
| 1 | NVIDIA L20X | 143771 | 0 | 0 |
| 2 | NVIDIA L20X | 143771 | 0 | 0 |
| 3 | NVIDIA L20X | 143771 | 0 | 0 |

`nvidia-smi --query-compute-apps` returned no compute apps. At probe time, the GPUs appeared idle.

Topology: all four GPUs show `NV18` links to each other. NICs `mlx5_bond_0` through `mlx5_bond_7` are present in the topology output.

### CUDA / Python / vLLM

Default environment:
- `nvcc` is not in the default non-interactive SSH `PATH`.
- CUDA compiler does exist at `/usr/local/cuda/bin/nvcc` and `/usr/local/cuda-13.0/bin/nvcc`.
- Direct version check reports CUDA compilation tools 13.0, `V13.0.88`.
- `/usr/bin/python3` is Python 3.10.12.
- Default Python has no `pip`, `vllm`, `torch`, `transformers`, or `huggingface_hub`.
- No `conda` command found.
- No `docker`, `podman`, or `apptainer` command found.

To compile TAPID from this environment, use an explicit CUDA path or export PATH first:

```bash
export PATH=/usr/local/cuda/bin:$PATH
make ARCH=sm_89
```

The existing `/home/jylong/GPU_Daemon/build` directory contains CUDA build artifacts dated 2026-06-15, including `phase4_e2e_runner`, confirming that this environment or a close predecessor has been used for CUDA builds/tests.

vLLM:
- `/usr/local/bin/vllm` exists.
- Wrapper shebang: `#!/usr/bin/python3.12`.
- vLLM package directory exists at `/usr/local/lib/python3.12/dist-packages/vllm`.
- Torch package directory exists at `/usr/local/lib/python3.12/dist-packages/torch`.
- Running `vllm --version` fails during import:

```text
ImportError: /usr/local/lib/python3.12/dist-packages/torch/lib/libtorch_cuda.so:
undefined symbol: ncclDevCommDestroy
```

NCCL library evidence:
- `/usr/lib/x86_64-linux-gnu/libnccl.so.2.28.9`
- `/usr/local/lib/python3.12/dist-packages/nvidia_nccl_cu13-2.28.9.dist-info`
- `/usr/local/lib/python3.12/dist-packages/nvidia_nccl_cu12-2.27.5.dist-info`

Interpretation: vLLM is installed in the Python 3.12 environment, but the current torch/NCCL library resolution is broken. This must be fixed before any vLLM probe or benchmark can run.

### Model Cache Search

Searched common locations:
- `/home/jylong/.cache/huggingface/hub`
- `/home/jylong/.cache/modelscope/hub`
- `/home/jylong/models`
- `/home/jylong/model`
- `/data`
- `/data/models`
- `/mnt/data`
- `/mnt/data/models`
- `/mnt`
- broader `find` under `/home/jylong` and `/mnt` up to depth 6

No directories matching Qwen, Qwen3.5, Qwen3.6, 35B, 122B, A3B, or A10B were found.

Current conclusion: targeted Qwen model weights do not appear to be downloaded in the probed visible paths on `L20X-4`.

## `Node_H200`

### Access

SSH config resolves:
- alias: `Node_H200`
- user: `root`
- hostname: `47.79.124.13`
- port: `31342`

Connection attempts:
- `ssh Node_H200 ...` failed with permission denied for `root`.
- `ssh jylong@Node_H200 ...` also failed with permission denied.

No remote environment, GPU, vLLM, or model-cache checks could be performed on `Node_H200` from the current local credentials.

## Comparison Readiness

Ready:
- `L20X-4` is reachable.
- `L20X-4` has 4 visible idle L20X GPUs.
- `/home/jylong/GPU_Daemon` exists on `L20X-4`.
- Raw probe logs are captured locally under this milestone directory.

Blocked:
- `L20X-4` vLLM import currently fails due to a torch/NCCL symbol mismatch.
- Targeted Qwen model weights were not found on `L20X-4`.
- `Node_H200` is not accessible with current SSH credentials.
- No full git checkout was found at `/home/jylong/GPU_Daemon` on `L20X-4`; it appears to be a partial copy.

## Recommended Next Steps

1. Fix or select a working vLLM Python environment on `L20X-4`.
   - Resolve the torch/NCCL mismatch before running any benchmark.
   - Avoid changing system packages blindly; prefer identifying the intended image/env first.

2. Decide model-cache location under `/home/jylong`.
   - Recommended project-local convention: keep Qwen model paths and run artifacts under `/home/jylong`.
   - Do not use `/root/...` for model or project state.

3. Sync or clone a real git checkout under `/home/jylong/GPU_Daemon` on `L20X-4`.
   - The current directory is not a git repository.
   - Keep `scripts/eplb_sim` and the Qwen probe changes there so server-side probing is not bottlenecked by the local machine.

4. Restore or update access to `Node_H200` only if fallback validation is needed.
   - Current milestone should start from `L20X-4`.

5. After vLLM import works and Qwen weights are present, run a no-generation smoke command first:
   - import `vllm`, `torch`, and `transformers`
   - print versions
   - instantiate no model yet
   - then run the Qwen3.6 hook-discovery probe before the Qwen3.5 target.
