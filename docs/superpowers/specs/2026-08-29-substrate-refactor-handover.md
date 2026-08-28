# Substrate refactor — handover at S5a

**Branch:** `substrate_refactor` — local worktree and the `gpu_node` worktree
(`/data/ljy/worktrees/substrate_refactor`) are both at `03c6fb6`, clean.

**Plan:** `docs/superpowers/plans/2026-08-28-substrate-refactor.md`
**Design:** `docs/architecture/graph_orchestration_design.html`

Everything below S5a is landed, green and byte-verified. S5b (the worker flip)
is designed and scoped but **not started** — no code written for it.

---

## Commits so far

| SHA | Step | What landed |
|---|---|---|
| `46d19a6` | Task 0 | two-layer MLP legacy oracle |
| `e4fd216` | S0 | dependency templates + static slab plans |
| `05db8f7` | S1 | graph upload + per-ScoreBoard shadow instances |
| `9d4a025` | S2 | work slabs bound from the load-time colouring |
| `a1410d1` | S3 | device-local watchdog (`DeviceHealth`, 64 B) |
| `bf1bb20` | S4 | shadow `RetireJob` |
| `03c6fb6` | S5a | `AcquireJob` + `DeriveJob`, derive proved against every stamped job |

---

## Verification status (gpu_node, L20X, `ARCH=sm_89`, everything under `gpu run`)

At `03c6fb6`:

```
sdk_sop 8/0 · graph_runtime 6/0 · pipeline 40/0 · sop 36/0
sop_unsupported 36/0 · wheel 23/0/0 · step6p5 31/0
movement 23 passed, 2 failed, 1 blocked   <-- T3.2d/e, PRE-EXISTING
```

`movement` T3.2d/e were **reproduced identically on the S0 baseline with the
changes reverted on the node** — they are not caused by this work. Do not chase
them; do re-confirm the same two case names if the count ever changes.

Real two-layer Qwen3.6-27B MLP raw F32 output, unchanged at every step since the
pre-S2 capture:

```
cd49e2e7c84c572eeea7dcd425c4ccadbce485548da6c494a284d32750cd09ae
```

Artifacts live in `/data/ljy/substrate_refactor/acceptance/` on gpu_node
(`s0-one-card.json`, `s1-legacy-binding.{json,f32}`, `s2-graph-binding.*`,
`s3-watchdog.*`, `s4-retire.*`, `s5a-derive.*`).

Gate command:

```bash
gpu run -g 4 -- scripts/run_gates.sh --arch sm_89 --gpus "0 1 2 3" --no-build --only graph_runtime,pipeline,sop,sop_unsupported,wheel,movement,step6p5,sdk_sop
```

MLP oracle:

```bash
gpu run -g 1 -- python3 tests/tools/qwen36_real_weights/qwen36_mlp_stack_gate.py --checkpoint /data/models/Qwen3.6-27B --layers 0,1 --rows 4 --repeats 2 --report /data/ljy/substrate_refactor/acceptance/sN.json --raw-output /data/ljy/substrate_refactor/acceptance/sN.f32
```

---

## Three shadow assertions are live and must stay silent

All three hard-stop the daemon (`D_GRAPH_SHADOW_MISMATCH`) on violation, so a
green gate run IS the proof. Zero violations in any log at `03c6fb6`.

1. **Accounting** (`src/scheduler_daemons.cu`, JobIssuer) —
   `sum(list.n_jobs_expected) == legacy n_jobs_expected` for every issued SOP.
2. **Retire** (`src/workers.cu` `ShadowRetireJob`) — the graph's unlocked set is
   a superset of what the promoter promoted, and the graph's SOP-completion
   transition lands on the same job as `CheckJobDone`.
3. **Derive** (`src/workers.cu` `ShadowDeriveJob`) — the job the worker ran is
   field-for-field what `DeriveJob` rebuilds from the node runtime.

---

## What S5a established (this is what makes S5b safe)

- **Every job-executing program in the whole gate suite now has a graph.**
  Exactly one program is graphless: Gate D's deliberately SOP-absent one
  (`build status 4` = `MissingSop`), which by construction never runs a job.
  Verify with `grep -h "no graph for this program" build/gate_logs/*.log`.
- **A job is derivable.** Every Job field is either per-stage (operands,
  weights, dtypes, strides, extents — `JobIssuer` resolves all of it once) or a
  pure function of the tile index. `NodeRuntime` (per ScoreBoard, ~3 KB) holds
  the per-stage prototype + strategy inputs; `DeriveJob(sb, graph, rt, list,
  tile, out)` rebuilds any job.
- **Scheduling ≠ binding.** `graph_sched_ok` (templates describe the firing) is
  much wider than `graph_colour_ok` (the colouring owns the slabs). Fan-out,
  gather AND retained combine windows are all *scheduled*; only their slab set
  falls back to the legacy claim, whose result is published into the same colour
  table so list headers stay correct either way.

---

## S5b — the remaining work, fully scoped

### 1. Flip the worker (`src/workers.cu`, `PersistentCore`)

Replace the `pq`/`jq` dequeue block (around the `try_dequeue_once` calls) with a
scoreboard scan + `AcquireJob` + `DeriveJob`:

```cpp
// rotate over d_config.sb[]; skip sb->in_use != 1
// AcquireJob(sb, d_config.graph, rotation, wctx, &list, &tile)
// DeriveJob(sb, d_config.graph, &d_config.node_rt[sb_idx], list, tile, &s_j)
```

**Trap:** `WorkerCtx::current_list` points into one ScoreBoard's `lists[]`.
Track the sb it belongs to and clear the ctx whenever the worker moves to a
different board, or `AcquireJob` will claim tiles from the wrong batch.

Keep the idle-poll backoff (#130) exactly as it is — it is worth 4.29x and its
two-queue rule becomes a one-source rule.

### 2. Stop stamping per-tile jobs (`src/scheduler_daemons.cu`)

The stamping loop should build only the **stage prototype** (tile 0). Concretely,
change

```cpp
for (int base = 0; base < stage_tiles; base += t.stride) {
    uint32_t idx = t.linear_id + base;
    int failed = 0;
    if (idx < stage_tiles) {
```

to run once with `idx == 0` on thread 0, and delete the `try_enqueue` /
`try_enqueue_waiting` tail. The per-tile `DecodedTileFitsPlan` check there is
**already redundant** — the planning phase earlier in the same issue decodes and
validates every tile through `AddRectTopologyTile`.

### 3. Delete the queue machinery (suggest a separate commit, S5c)

`JobPromoter`, `JobWaitingList`, `PromotionQueue`, `JobQueue`, their alloc/free
in `device_agent.cu`, `WorkerQueueTarget`, `try_enqueue*`, `try_dequeue_once`,
queue-only counters, and `N_DAEMON_BLOCKS` 8 -> 7.

**These source contracts reference the deleted names and will need updating:**
- `tests/phase5a_step3_source_contracts.sh` (greps `ClaimScratchFromReserved`)
- `tests/issue136_waitlist_source_contracts.sh`
- `tests/waitlist_sidecar_contracts` target and `waitlist-contention-bench`
- `make test-daemon-layout` (daemon count)
- `include/core_profile.cuh` queue vocabulary

Check `cuobjdump` resource usage afterwards: the persistent launch must still
fit 89 worker CTAs + daemons.

### 4. S6, then acceptance

S6 = move `CleanupTail` to the winning worker CTA (all 256 threads — 68 MiB of
cleaning must stay parallel), then remove `ScoreBoardWatcher`, `N_DAEMON_BLOCKS`
7 -> 6. `RetireJob` already returns `Retire::SopComplete` on the correct
(node-level) verdict, exactly once.

Then plan Task 11 (one-card acceptance, `--raw-output` already implemented) and
Task 12 (two-card bridge). Task 13's last bullet stands: **stop after acceptance
levels 1 and 2; the full GDN/FA/MoE graph is the next cycle**, per the user.

---

## Design decisions taken during implementation (deviations worth knowing)

1. **An inherited column width is marked, not refused.** S1 briefly returned
   `ShapeNotStatic` for any program whose entry SOP takes its width from the
   admitted block; that would have made those programs unschedulable at S5. A
   column group creates no list, so only the *count* is runtime: such stages
   carry `kListColsFromInput` and resolve against the node's input width, the
   same way row groups resolve against the runtime row count. `ShapeNotStatic`
   now covers only an inherited width whose `tile_cols` is neither
   `COL_DIM_PER_BLOCK` nor the full width.

2. **A graph-build failure does not reject the program** while the legacy
   scheduler is the acquisition authority — `set_program` publishes an *empty*
   graph instead. A stale graph beside a new program is worse than none. **This
   must be revisited at S5c:** once the queues are gone, a graphless program is
   unrunnable and should probably be rejected outright.

3. **SOP completion is a node verdict, not `IsSopTerminal(L)`.** A row-striped
   terminal stage has one terminal list per row group, so the list-level test
   fires once per group (eight times on a full batch).

4. **A SOP may pin its own row count** via `GemmParams::tile_m`; those nodes are
   templated at their declared rows, not the carrier maximum.

5. **`DeviceHealth` spends one reserved word** on `complete_sb_mask` plus one on
   `contradictions`, so the watchdog's classification can be compared against
   SBW's while both are alive. Still 64 B. Reclaimable at S6.

6. **The watchdog only reports a board it can reason about** — a stall needs a
   live graph instance with a list that still owes work. Counters alone cannot
   separate "wedged" from "legitimately waiting"; a retained combine window
   waits for seconds by design, and the watchdog cried wolf on `movement` before
   this rule.

---

## Traps that cost real time

- **`REGISTER_TILE_STRATEGY` functions must be `__host__ __device__.`** The
  load-time builder runs plan/decode on the HOST. A `__device__`-only function
  still compiles into the host payload but records an uncallable address, and
  the builder *segfaults with no diagnostic* (sop_test died silently at exit 1).
  `tests/tile_strategy_host_contract.sh` now catches it — verified to fail when
  the regression is reintroduced. Run it via
  `make test-tile-strategy-host-contract`.
- **macOS -> Linux sync writes AppleDouble `._*` files** that the Makefile's
  `$(wildcard src/*.cu)` and `find include -name '*.cuh'` then compile. Use
  `COPYFILE_DISABLE=1 tar` **and** `find . -name '._*' -delete` after untar.
  Helper scripts used this session (recreate if needed): a sync script that
  tars `git status --short` paths, and a push script that ships a `git bundle`
  and does `git fetch <bundle> substrate_refactor:refs/heads/inc && git reset
  --hard inc` so both worktrees stay on the same SHA.
- **Never `git clean -x`** in this repo — it deletes the gitignored
  `golden/real/` fixtures.
- **`make graph-runtime-test` is build-only on purpose.** It launches kernels,
  so it runs under `gpu run` via `scripts/run_gates.sh` (gate key
  `graph_runtime`), never straight off a make target.
- **Do not trust a `make` that prints "Nothing to be done".** Restoring files
  from a tar preserves mtimes; `touch` the sources before rebuilding.
- **Before blaming a gate failure on your change**, revert the working tree on
  the node, rebuild that one gate and re-run it. That is how `movement` T3.2d/e
  was proved pre-existing.
