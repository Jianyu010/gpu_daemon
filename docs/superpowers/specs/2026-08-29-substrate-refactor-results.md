# Graph-orchestrated substrate refactor — acceptance record

**Branch:** `substrate_refactor`
**Design:** `docs/architecture/graph_orchestration_design.html`
**Plan:** `docs/superpowers/plans/2026-08-28-substrate-refactor.md`
**Node:** gpu_node, 8× NVIDIA L20X, `ARCH=sm_89`, CUDA 13.0. Every GPU run under
`gpu run` (canhazgpu) — no reservations, no bare runs, no physical card ids.

TAPID's JobQueue / WaitList / JobPromoter / PromotionQueue orchestration has been
replaced by the load-built dependency graph. Both acceptance levels pass.

---

## The one number

```
cd49e2e7c84c572eeea7dcd425c4ccadbce485548da6c494a284d32750cd09ae
```

SHA-256 of the contiguous little-endian F32 output of the real two-layer
Qwen3.6-27B MLP (`--layers 0,1 --rows 4 --seed 20260828`, 81920 bytes,
4 × 5120). It is **identical** across:

| configuration | commit | scheduler |
|---|---|---|
| legacy oracle, one card | `98796e0` | JobQueue + WaitList + JobPromoter, SBW cleanup |
| graph, one card, run 1 | `0f1b501` | ready frontier, no queues, no promoter, no SBW |
| graph, one card, run 2 | `0f1b501` | same |
| graph, **two cards** + bridge | `0f1b501` | same, split across GPU0/GPU1 |

It also held unchanged at every intermediate step — S2, S3, S4, S5a, S5b, S5c,
S6 — which is what made each step's commit safe to take.

---

## Acceptance level 1 — one card

`tests/tools/qwen36_real_weights/qwen36_mlp_stack_gate.py --layers 0,1 --rows 4
--repeats 2 --raw-output <f32>`

- `passed: true`, `mismatched_elements: 0`, `rel_rms 2.925297654515416e-06`
  against the Torch reference — identical to the pre-refactor value.
- `bitwise_stable_across_repeats: true`.
- Raw-output SHA-256 equal to the legacy oracle, over two independent runs.
- Artifacts: `accept1-legacy.{json,f32}`, `accept1-graph-r{1,2}.{json,f32}`.

The legacy oracle was produced by rebuilding `tapid-pyshim` at `98796e0` on the
node — the last commit where the queues were the acquisition authority — with
the same checkpoint index hash (`a8ad2c26…`), seed, rows and weights.

## Acceptance level 2 — two cards with the bridge

`tests/tools/qwen36_real_weights/qwen36_mlp_pp_gate.py --rows 4 --gpu0 0 --gpu1 1`
(new fixture)

```
A (one card):  MLP(0) -> MLP(1)                    both weight sets on GPU0
B (two cards): MLP(0) -> route_to_dev1 -> MLP(1)   layer 0 on GPU0, layer 1 on GPU1
```

- `byte_identical: true`; `one_card_sha256 == two_card_sha256 ==` the hash above.
- `passed: true` on two separate runs (`--repeats 2` and `--repeats 3`),
  `bitwise_stable_across_repeats: true` and `finite: true` for both
  configurations in both runs.
- The bridge is the existing route body over the recv-ring/doorbell path, not a
  host round trip. A boundary that reordered, dropped or re-derived one row
  would not survive the SHA comparison.
- Artifacts: `accept2-pp-r{1,2}.{json,f32}`.

**How resource restoration is checked.** Each configuration submits the same
input `--repeats` times inside ONE session. A batch that failed to return its
work slabs, its recv-ring credits or its graph instance starves the next
submission — so a clean second and third pass is the observable form of
restoration, and it simultaneously rules out one-shot initialization success.
The Python session exposes no work-pool counter, so this is the honest check
rather than a synthetic one.

---

## Gate status at `0f1b501`

All pass:

```
datablock 18/0 · workerop 5/0 · expert_ffn · model_format 4/0
sdk_layer_shape 14/0 · sdk_workerop 6/0 · sdk_sop 8/0 · sdk_coord 9/0
graph_runtime 7/0 · pipeline 40/0 · sop 36/0 · sop_unsupported 36/0
runtime_api 23/0 · denseweight 19/0 · wheel 23/0/0 · movement 25/0/1
step6p5 31/0 · all source contracts
```

Stability: wheel 16/16 clean consecutive rounds; movement 25/0/1 and pipeline
40/0 for 8 further rounds each — 16 more launch/shutdown cycles with no hang.

`tapid-profile-pyshim`, `core-profile-test` and `runtime-shape-test` also build
clean at `ARCH=sm_89`; the profile build matters because it compiles the queue
profiling vocabulary the refactor rewrote.

One sweep under load showed `step6p5` at 29/2 with `T6 ... gather timeout` and a
184 s wall (against ~7 s normally). Four consecutive re-runs gave 31/0. That is
the documented tenant-load signature for this gate (issue #65), not a
regression — but it is the reason a sweep's `loadavg` line is worth reading
before believing any timing-sensitive verdict.

**`movement` improved.** T3.2d/e had been failing since before this work
(23 passed, 2 failed, 1 blocked). They now pass: 25/0/1. The graph scheduler
fixed them.

### Two known-failing gates, both proven pre-existing

| gate | at `0f1b501` | at `98796e0` | verdict |
|---|---|---|---|
| `sop_gate` | gdn, fa, final_norm fail | **same three fail** | pre-existing |
| `coord` `granter-urgency-serving` | 1 pass / 5 fail | **1 pass / 5 fail** | pre-existing flake, same rate |

Both were measured by reverting the working tree on the node, rebuilding that
one gate and re-running it — not inferred. The `coord` case was sampled six
times on each side at comparable load.

---

## Ladder

| commit | step | what landed |
|---|---|---|
| `46d19a6` | Task 0 | two-layer MLP legacy oracle |
| `e4fd216` | S0 | dependency templates + static slab plans |
| `05db8f7` | S1 | graph upload + per-ScoreBoard shadow instances |
| `9d4a025` | S2 | work slabs bound from the load-time colouring |
| `a1410d1` | S3 | device-local watchdog (64-byte `DeviceHealth`) |
| `bf1bb20` | S4 | shadow `RetireJob` |
| `03c6fb6` | S5a | `AcquireJob` + `DeriveJob`, derive proved against every stamped job |
| `85070bb` | S5b | workers acquire from the ready frontier |
| `f0b98c5` | S5c | queues, promoter and WaitList deleted; 8 → 7 daemons |
| `0f1b501` | S6 | cleanup moved to the completing worker; SBW removed; 7 → 6 daemons |

Daemons went 8 → 6: JobIssuer, the four coordination daemons, and
HostCommandDecoder.

---

## What the shadow assertions bought

Each step ran its successor's mechanism in shadow, hard-stopping the daemon on
disagreement, so a green gate run *was* the proof. They refuted four things:

1. **S1's `ShapeNotStatic` was wrong as a permanent rule.** A stage that
   inherits its column width has no load-time tile *count* but does have a
   load-time *topology* — a column group creates no list. Refusing those
   programs would have made them unschedulable at S5. They are marked
   `kListColsFromInput` and resolved at `InitBatch`, exactly as row groups are.
2. **Scheduling ≠ binding.** The colouring does not own a gather source set or
   a fan-out sink set, but the templates describe those nodes' firings
   perfectly. Splitting the two gates is what let every job-executing program
   in the suite get a graph.
3. **Work-first must not adopt `succ[0]` unconditionally.** Right for a chain,
   where the single predecessor is the completer; wrong under FullBarrier,
   where the first completer carried a still-blocked successor away. Caught on
   the sop gate as `deps 2->2` — a job running on a locked list.
4. **A registered tile strategy must be `__host__ __device__`.** The load-time
   builder runs plan/decode on the host; a `__device__`-only one records an
   uncallable address and segfaults the builder with no diagnostic.

The derive shadow was retired at S6 once it became tautological — since S5b the
job a worker runs *is* `DeriveJob`'s output.

---

## Out of scope for this cycle, by instruction

The full model graph (GDN / FA / MoE) acceptance is the next step and was not
run or claimed here. `sop_gate`'s gdn and fa cases remain in their
pre-existing failing state.

Deferred design work, unchanged from the plan:

- The interval colouring does not model a gather source set or a fan-out sink
  set (design §10); those nodes are graph-*scheduled* but their slabs still
  come from the legacy claim, whose result is published into the same colour
  table so the operand path stays uniform.
- `set_program` publishes an empty graph when a program cannot be templated
  rather than rejecting it. With the queues gone, a graphless program is
  unrunnable, so rejecting outright is now arguably the better contract — the
  only program in the suite that hits this is Gate D's deliberately SOP-absent
  one, which by construction never runs a job.
