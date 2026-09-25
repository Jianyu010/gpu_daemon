# Issue #188 G2.1 — work-slab pool config result and a new combine-window stall (measured)

**Date:** 2026-09-26
**Branch:** `codex/issue188-ep` (PR #193), base commit `0e904ee`
**Node:** gpu_node, 1× L20X `sm_89`, all GPU work submitted via `gpu run` (queued)
**Plan:** [`2026-09-24-multicard-ep-moe.md`](../plans/2026-09-24-multicard-ep-moe.md) G2.1
**Outcome:** G2.1 is still NOT passing. The pool-insufficiency starvation is gone under
the harness config (`work_slabs=9` + `Deployment(inflight_quota=1)`), and the gate
advanced further than ever before — full phase 1 shape-complete, phase 2 through
layer-0/moe/4-tokens — then stalled on a **new, measured failure mode**: the pc=5
combine window stays in `WIN_EMIT` and never returns to `WIN_FREE`, so the next
request's arrivals gate on it forever. Per protocol the run was stopped, the trace
saved, and **no retry was made and no scheduler change was attempted**. The harness
config itself is deliberately left uncommitted in the worktrees until G2.1 passes.

---

## 1. Background: why the harness config

The prior G2.1 attempt (log preserved at
`/data/ljy/issue188/g2_1_gate_20260926_preserved.log`, `EXIT=143`) advanced through
MoeDown and the core EP return, then stalled at the `core_ep_combine` emit with the
watchdog showing, at pc=5, `reserve_peak=4`, `work_pool_free=3`, window
`consumed rows=40`, followed by repeated `budget starve: pc=5 req=0 want=4 free=3`.
The combine window retains its sink slab, so the emit's 4-slab reserve cannot fit in
the pyshim's default 4-slab pool (`SETFLAGS_pyshim` pins `TAPID_TEST_WORK_SLABS=4`).
The G2.1 default `Deployment()` carries `inflight_quota=0`, which makes
`CheckPoolSufficiency` skip I1 entirely (legacy "unlimited, unconstrained").

The runner (`tests/st/real_weights/qwen35_122b_g2_1.py`) is strictly one request in
flight — `_submit_fetch` submits and fetches before the next submit, in both phases —
so the smallest justified harness adjustment is to state that fact in the plan and
size the pool to the full-gate config:

- `Session(..., work_slabs=9)` — matches `SETFLAGS_wheel`/`SETFLAGS_full`
  (`TAPID_TEST_WORK_SLABS=9`), under `MAX_WORK_SLABS_CAP=16`;
- `Deployment(inflight_quota=1)` — makes the load-time plan check (issue #187 I1)
  enforce `inflight_quota * reserve_peak + MAX_COMBINE_WINDOWS <= work_slabs`,
  i.e. `1*4 + 2 <= 9` for this fixture, instead of silently running an
  over-subscribed pool.

This is a gate-harness configuration, not a scheduler fix. The exact working-tree
diff (uncommitted, on both the local worktree and gpu_node
`/data/ljy/worktrees/mc-ep`): add `--work-slabs` (default 9), open the session with
`work_slabs=args.work_slabs`, construct one `Deployment(inflight_quota=1)` used by
both `load_model` and the phase-2 `load_program` calls, and record
`work_slabs`/`inflight_quota` in the report. `python3 -m py_compile` passes locally
and on gpu_node.

## 2. Full Python suite under the DEFAULT model shim

The full suite had previously been run only under the Qwen35-only shim
(`MODEL=qwen3_5_122b_moe`): **255 passed / 2 failed**
(`/data/ljy/issue188/pytest_ut_python.log`) — both failures are
`test_bench_abi.py` tests expecting the `qwen27b_example_sop` /
`qwen27b_example_scale_stage` registrations that only link when
`MODEL=qwen3_6_27b_dense`. The default-model ABI subset had passed 7/7
(`/data/ljy/issue188/pytest_bench_abi_default_model.log`).

Fresh default-model run:

```
# build (forced relink; log: /data/ljy/g2_1/build_pyshim_default_qwen27.log, BUILD_EXIT=0)
cd /data/ljy/worktrees/mc-ep
rm -f build/libtapid_py.so
make MODEL=qwen3_6_27b_dense ARCH=sm_89 -j$(nproc) tapid-pyshim

# full suite (queued)
gpu run --gpus 1 --wait 30m --timeout 20m -- bash -c \
  'cd /data/ljy/worktrees/mc-ep && TAPID_PY_LIB=/data/ljy/worktrees/mc-ep/build/libtapid_py.so \
   python3 -m pytest -q -p no:cacheprovider tests/ut/python'
```

Result: **257 passed, 0 failed, 2 warnings, 11.20s, `PYTEST_EXIT=0`** — the first
full-suite green under the expected default model. Log:
`/data/ljy/issue188/pytest_default_full.log`.

The Qwen35-MoE pyshim was then restored
(`MODEL=qwen3_5_122b_moe`, forced relink, log
`/data/ljy/g2_1/build_pyshim_qwen35_restore.log`, `BUILD_EXIT=0`; MoE symbols
present, `qwen27b_example_sop` absent, as expected for that MODEL).

Note on the `gpu` wrapper syntax: bare `--wait` swallows the next token (it is a
string flag), so `--wait 30m --timeout 15m -- <cmd>` is the working form; the
docstring command in the runner was updated accordingly.

## 3. The single controlled G2.1 attempt

```
gpu run --gpus 1 --wait 15m --timeout 15m -- bash -c \
  'cd /data/ljy/worktrees/mc-ep && python3 tests/st/real_weights/qwen35_122b_g2_1.py \
     --checkpoint /data/models/Qwen3.5-122B-A10B \
     --reference-dir /data/ljy/g2_1/qwen35-122b-4layer-reference-20260925 \
     --lib /data/ljy/worktrees/mc-ep/build/libtapid_py.so --gpu 0 \
     --work-slabs 9 --watchdog-ms 30000'
```

- Log: `/data/ljy/issue188/g2_1_gate_workslabs9.log` (224 lines)
- Exit marker: `/data/ljy/issue188/g2_1_gate_workslabs9_exit.txt` — `EXIT=143`
- Runtime bound: 15m; 30s device watchdog; ONE attempt, not retried.

### What worked

- **Zero `budget starve` lines** in the whole log (the prior run starved
  immediately and repeatedly at pc=5).
- **Phase 1 (full pipeline, final-hidden gate): 8/8 requests fetched** with the
  expected shapes — 4/32/64/1024 tokens × 2 repeats, `rows×cols = tokens×3072`
  (log lines 41–64). The numerical verdict was NOT emitted: the report JSON only
  prints after all phases complete, so no pass claim is made for phase 1.
- **Phase 2**: layer-0 `mixer` 4/4 fetched; layer-0 `moe` fetched the 4-token
  request (`rid=0x52120004`).

### The new failure (measured)

The next request — layer-0 `moe`, 32 tokens, `rid=0x52120020` (log line 77) — was
submitted and never fetched. Watchdog dumps (+30s through +180s) show a persistent,
unchanged state:

```
[gpu0] win gate: pc=5 win=0x7fab1f019800 inflight=2 nseq=1 emitted=1 free=8
[dump gpu0] work[0]  B_STALED (data used, not safe to remove) pc=5 req=0 rows=4
[dump gpu0] work[12] B_READY (data ready to be used)           pc=5 req=0x52120020 rows=320
[trace] round=63201xx event=7 pc=5 ... src=12 ...   (spinning on work[12])
```

Interpretation (from the code, no changes made):

- `inflight=2` is `WIN_EMIT` (`scheduler_daemons.cu:630`
  `enum { WIN_FREE = 0, WIN_CONSUME = 1, WIN_EMIT = 2 }`). The pc=5 window from
  the completed 4-token request never returned to `WIN_FREE`.
- `work[0]` (`B_STALED`, `rows=4`) is that request's retained window sink at pc=5,
  never released; `work[12]` (`B_READY`, `rows=320` = 32 tokens ×
  `kCarrierSlots` 10, i.e. 8 routed + shared + residual, `model_spec.cuh:79`) is
  the 32-token request waiting for the same window.
- `OpenCombineWindow(pc)` returns the pc-matching window first, so every new
  arrival at pc=5 gates on the stuck window (`scheduler_daemons.cu:2437-2477`,
  the throttled `win gate` diagnostic at :2451). The pool itself is healthy:
  `free=8` of 9.
- The release path that did not complete is the ScoreBoardWatcher's #34
  window handshake (`scheduler_daemons.cu:4016-4027`, releasing `in_flight` to
  `WIN_FREE` after terminal cleanup). The host fetch of the 4-token request DID
  return, so the terminal was published — but the window/sink cleanup after it
  never landed. This is a pointer for diagnosis, not a proposed fix.
- The watchdog's own prints stop after `+180s`, i.e. its `debug_dump`/`read_trace`
  side froze as the device wedged deeper; the last flushed content is the state
  above.

### Run termination

The process was killed by an **external SIGTERM ~5.5 minutes into the run** —
before the 15-minute bound — with the remote shell reporting `Terminated` /
`EXIT=143`. `canhazgpu status` afterwards shows other users' reservations
appearing on the scheduler in the same minute (GPUs 0–3 and 6 at 05:27–05:29);
per protocol those processes were not inspected or touched, and the source of the
signal was not investigated further. The stall itself was already pinned by
watchdog evidence at +30s–+180s, so the kill only shortened the observation
window. No `qwen35_122b_g2_1` process remained afterwards (`pgrep` empty, GPU 7
reservation released).

## 4. Standing decisions

- No retry of G2.1 in this session; no speculative scheduler changes.
- The harness config (`--work-slabs 9`, `Deployment(inflight_quota=1)`) stays
  uncommitted in the worktrees (local `codex/issue188-ep` and gpu_node
  `/data/ljy/worktrees/mc-ep`); commit it together with the fix once G2.1 passes.
- PR #193 stays open; never merge. No later gates until G2.1 passes.
- Next session's entry point: why the SBW's #34 window release
  (`scheduler_daemons.cu:4016-4027`) did not run/match for the pc=5 window after
  the 4-token terminal was fetched — with `work[0] B_STALED rows=4` as the
  retained-sink witness. The 32-token request is the first one whose routed row
  count (320 vs 40) doubles the window cohort, in case cohort sizing is involved.
