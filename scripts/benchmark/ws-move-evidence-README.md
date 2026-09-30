# /data/ljy/ws-move/ — evidence for job ws-move

Standalone data-movement microbenchmarks (no megakernel). Tool: `scripts/benchmark/move_probe.cu`,
built directly with nvcc (three register-cap builds + one sm_90a TMA build).

## Files

| file | what |
|---|---|
| `run1/run.log` | pass 1 (GPU 5, 2026-09-30 18:13, loadavg 34–38): M1 contiguous (1 & 132 CTA), M2 latency, M3 co-residency, M6 (LDS.128 + staged consumer). Also the discarded M4 (LdgStream2) and the crashed M5 (N=5120 < grid·256). |
| `run1/header.log` | pass 1 header (device, GPU, loadavg). |
| `run1/gpu-run.log` | pass 1 `gpu run` wrapper log (reservation, release). |
| `run.log` | pass 2 (GPU 5, 2026-09-30 18:29, loadavg 42–46): M5 cp.async (fixed N), m1s strided [K×N] (C=48/128/256), M4 ThinCol2 at caps 255/128/64, M1 re-run at caps 128/64. |
| `header.log` | pass 2 header. |
| `gpu-run3.log` | first TMA attempt (crashed: 1-D bulk over a strided [K×N] slab reads out of bounds). Superseded by the contiguous-slab `TmaBulk` in `gpu-run4.log`. |
| `gpu-run2.log` | pass 2 `gpu run` wrapper log. |
| `gpu-run4.log` | TMA-only run (GPU 3, ~18:39): M5 TMA bulk 1-D over a contiguous slab, chunk 4/16/64 KB (cp.async repeated for the sm_90a build). |
| `build-c255.log` | `nvcc -arch=sm_89 -Xptxas -v` (default cap): per-kernel register/spill table. |
| `build-c128.log` | same with `--maxrregcount=128`. |
| `build-c64.log` | same with `--maxrregcount=64`. |

## Scripts (also committed under scripts/benchmark/)

- `move_probe.cu` — the probe (kernels LdgStream, LdgStrided, ThinCol2, ChaseBase/Load, CpAsyncRing,
  TmaBulk, Lds128, StagedConsume; modes m1/m1s/m2/m3/m4/m5/m6). Every kernel records %smid per CTA.
- `run_move_probe.sh` — pass 1 driver.
- `run_move_probe2.sh` — pass 2 driver.

## How to reproduce

```sh
# on gpu_node, no GPU needed for build
export PATH=/usr/local/cuda/bin:$PATH
cd /data/ljy/worktrees/ws-move
nvcc -O3 -arch=sm_89 -std=c++17 scripts/benchmark/move_probe.cu -o build-move/move_probe
nvcc -O3 -arch=sm_89 -std=c++17 --maxrregcount=128 scripts/benchmark/move_probe.cu -o build-move128/move_probe
nvcc -O3 -arch=sm_89 -std=c++17 --maxrregcount=64  scripts/benchmark/move_probe.cu -o build-move64/move_probe
nvcc -O3 -arch=sm_90a -std=c++17 -DMOVE_PROBE_TMA=1 scripts/benchmark/move_probe.cu -o build-move90/move_probe
# run ONLY under gpu run:
gpu run --gpus 1 --wait 1d --timeout 6h --note 'ws-move M1-M6 probes' -- bash scripts/benchmark/run_move_probe2.sh
```