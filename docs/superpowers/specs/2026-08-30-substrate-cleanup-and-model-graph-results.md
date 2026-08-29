# Substrate cleanup + full model graph acceptance — record

**Branch:** `substrate_refactor` (PR #150, second cycle)
**Design:** `docs/architecture/graph_orchestration_design.html`
**Node:** gpu_node, 8× NVIDIA L20X, `ARCH=sm_89`, CUDA 13.0. Every GPU run under
`gpu run` (canhazgpu) — no reservations, no bare runs, no physical card ids.

PR #150 landed the graph and listed four things it had not finished. This cycle
closes all four, and the fourth one turned out to be sitting on top of the bug
that had been failing `sop_gate`'s gdn and fa cases since before the refactor.

**`sop_gate` is 8/8 for the first time.** GDN, FA and final_norm now pass
against their PyTorch goldens.

---

## The headline

**`sop_gate` is 8/0** — GDN `max|err| = 2.980e-08` over 257x128, FA `2.980e-08`
over 257x128, final_norm `5.960e-08` over 8x5120. Those three had been failing
since before the refactor.

**The full 64-layer model runs, and it is faster than the pre-refactor
production build** — same `rel_rms` to the digit at every size, so this is one
number moving, not two:

| tokens | `prod` `b1de121` (s) | `now` `487e900` (s) | change |
|---:|---:|---:|---:|
| 4 | 5.0091 | **2.8154** | **−43.8%** (1.78x) |
| 64 | 5.3486 | **3.4378** | **−35.7%** (1.56x) |
| 1024 | 14.7609 | **11.5354** | **−21.9%** (1.28x) |

And **PR #150 as handed over did not run the full model at all** — the jobless-
list fix in section 6 is what makes it run, not just what turns `sop_gate`
green.

---

## 1. The per-stage completion bookkeeping is gone

`ScoreBoard` carried `stage_tile_done`, `stage_row_finished`,
`stage_col_finished`, `stage_jobs_expected/finished`, `current_stage` and
`stage_tile_rows/cols`. `InitScoreboard` reset all of it every batch;
`MarkJobFinished` bumped four of it per job; nothing read any of it.

Their last readers were four functions that had no callers of their own —
`CheckJobDone`, `IsStageTileDone`, `StageDependencySatisfied`,
`IsWaitingJobReady`, plus `check_all_zero`. Deleting those is what made the
fields deletable.

| removed | per |
|---|---|
| issue #122's 6144 atomic stores | batch |
| 4 of the 5 atomics in `MarkJobFinished` | job |
| ~24.8 KiB | ScoreBoard |

`stage_snapshot` did NOT go, and is renamed `stage_directive` to say why. The
watcher's snapshot is gone; the batch's stage directive table is not, because
`BuildTileCtx` reads `ctx.params` from it on every job (issue #33) and the
profile build reads `.dep` from it. That is an operand-path read, not
scheduling state.

The two invariants the deleted predicates carried moved to where they are
actually enforced, and `tests/graph_completion_order_contract.sh` now asserts
them there: the worker's `active_workers[]` claim spans `MarkJobFinished` and
the graph retire, and `SampleHealth` treats an outstanding claim as running
rather than wedged (with the scan behind the age test, so a healthy sweep never
pays for it). Both checks were verified to fail when their regression is
reintroduced.

## 2. `set_program` rejects a program it cannot template

It used to publish an EMPTY graph and install the program anyway. Correct while
the queues were the acquisition authority — the graph was a shadow, and turning
it off left a runnable program. Since S5 the graph IS the authority: a program
with no graph publishes no list, so no worker can ever acquire a job for it.

The build moved next to `ValidateAndUnrollProgram` and a failure returns
`InvalidPayload` **before the quiesce**, so a rejected program costs nothing —
no admission block, no drain, no device touched, previous program still running.

Making the graph mandatory also made a PARTIAL upload a correctness problem
rather than a shadow switching off, so `UploadGraphProgram` split into
`StageGraphProgram` + `CommitGraphProgram` and the scheduler stages every device
before committing any.

Gate D split along the line that now matters:

* **default** — no SOP for pc 1, so no graph. Rejected at load. D1 asserts the
  half a rejection can get wrong: the program Gate R installed is still live and
  still produces its result.
* **`--unsupported`** — a reserved capability is not a topology question, so it
  templates fine, loads, and is refused at runtime with `D_SOP_UNSUPPORTED`.

Observed: `[Host] set_program: program cannot be templated (graph build status
4) — rejected; the installed program is untouched`. The `sop` gate also dropped
34 s → 6 s, because Gate D no longer waits out a 30 s fetch on a program that
was never going to run.

## 3. The colouring owns the gather and fan-out slabs

See section 5.

## 4. A jobless list retires whatever its deps say — the GDN/FA fix

See section 6.

---
## 5. The colouring owns the gather and fan-out slabs (design section 10)

Two different questions had been collapsed into one flag. `graph_colour_ok`
excluded every node whose `fetch` was not `Single` or whose `fanout` was not
`SingleSink`, and those nodes fell back to the legacy `ClaimScratchFromReserved`
ping-pong claim whose result was then published into the same colour table so
the operand path stayed uniform.

Separating them makes most of the exclusion evaporate:

| what a node takes | is it ledger capacity? | coloured? |
|---|---|---|
| source, interior buffers, sink | yes | yes, always |
| a gather's ADDITIONAL sources | no — arrivals claimed out of the global work pool | no, and it does not need to be |
| a masked route's destinations | no — receiver ring capacity claimed on the peer | no, and it does not need to be |
| an unmasked `BulkByDevice`'s EXTRA sinks | **yes** — `ClaimFanoutSinkFromReserved` scanned the ledger for them | **now yes** |

So a gather node was excluded for owning nothing extra, and only the unmasked
fan-out was a real gap. `AssignStaticSlabs` now appends one dedicated range per
extra sink; they are the final colours by construction (every dedicated range
takes `used++`, and they are appended last), which is what `n_fanout_slabs` on
`GraphNodeTemplate` lets the runtime exploit without a second table.

Consequences:

* `graph_colour_ok` is now just "this is the program path and the graph
  schedules it". The one remaining exception is a retained combine window, whose
  source and sink are window-owned and outlive the batch.
* `BindNodeWorkSlabs` lost its legacy branch entirely: there is no shape the
  colouring cannot express, and a node without a colour table is a node
  `set_program` already refused (section 2).
* `ClaimScratchFromReserved` and `ClaimFanoutSinkFromReserved` are deleted.
  `ClaimFanoutOutputs` became `BindGraphFanoutOutputs`, a table lookup; the CAS
  stays, because it is the status flip `B_INUSE -> B_FILLING`, not a selection.
* The `stage % n_pingpong` operand path is deleted. It also carried a latent
  modulo-by-zero: a program-path stage with `n_pingpong == 0` would have divided
  by zero, and only the fact that every such SOP runs single-stage kept it off
  the reachable set.

### `n_pingpong` is no longer an input

`SopWorkDemand` charged `n_pingpong` for the scratch term. It now derives that
term from the same rule the colouring uses:

```
SopChainScratchSlabs(sop) = 0 (1 stage) | 1 (2 stages) | 2 (3+ stages)
```

A stage's output lives from the stage that writes it to the stage that reads
it, so consecutive interior intervals overlap PAIRWISE and never more: two
colours suffice for any chain length. That is the design's "a chain's M is
always 4, independent of stage count".

This reproduces the old number for **every SOP in the tree** — the derivation
and the declarations already agreed everywhere — so it is a change of authority,
not of behaviour. The one exception was `MakeFatDemandSop`, which declared
`n_pingpong = 2` on a two-stage chain precisely to over-demand for Gate H4; it
is now a three-stage chain, which over-demands for the same reason and is no
longer a self-contradiction.

Registration now checks the declaration AGAINST the derivation, in both
directions. Too few was already rejected; too many used to be accepted and
silently over-reserve. Gate H8 covers both.

The field stays in the SOP ABI as a documented redundancy. Deleting it touches
every SOP file in the tree plus `python/tests/test_gdn_sop_source.py`, and there
is no longer any risk in leaving it: it is validated, not consulted.

### Gate B's unit moved with the mechanism

`ScratchClaimUnit` drove `ClaimScratchFromReserved` over the real pool and
ledger. It now drives `BuildGraphSlabTable` + `MarkGraphScratchRoles` over the
same structures, asserting the same three properties: deterministic selection in
ledger order, roles marked and released at the boundary, and all-or-nothing on
shortfall. The last one got stronger — the colour bind fails having bound
nothing, where the claim had to roll marks back.

## 6. A jobless list retires whatever its deps say

`InitBatch`'s zero-job cascade only retired a list when `deps == 0 &&
n_jobs_expected == 0`. The deps half is a deadlock.

Under a FullBarrier every list of stage s+1 depends on every list of stage s, so
a row group outside the batch is jobless AND has live predecessors. A
deps-gated cascade skips it, and nothing else ever retires it: when those
predecessors finish, `RetireJob` pushes the jobless list to the frontier,
`AcquireJob` drains it through the exhaustion branch and returns false without
`RetireJob` ever running on it. Its successors wait forever.

GDN at 257 rows, 3 of 8 row groups live:

```
stage 2 rows 3..7   jobless, but still owe 3 deps to the live stage-1 lists
stage 3 rows 0..2   own 3 jobs each, keep 5 undischargeable deps, forever
```

The S3 watchdog said so exactly: `[gpu0] watchdog: stalled_sb=0x00000001
list=24 worst=2002ms` — list 24 is stage 3, row group 0.

A jobless list retires unconditionally now, which is the honest rule: it will
never run a job, so no successor has anything to wait for. Successor indices
strictly exceed their source, so one ascending pass still settles the cascade.
`RetireJob` no longer publishes a jobless successor — `InitBatch` already
retired it, and the push would only buy a pop that finds nothing.

**Only gdn and fa hung. final_norm was collateral**: `sop_gate_test` runs every
case through ONE scheduler, so a wedged batch takes the rest of the process with
it. Three symptoms, one cause.

**Why the MLP gates never saw it.** RowStripe wires row i to row i, so a jobless
list's only predecessor is also jobless and the deps-gated cascade reaches it.
It takes a barrier AND a batch that does not fill the carrier — and the existing
FullBarrier fixture in `graph_runtime_test` only ran at a full carrier.

### The tool that found it

`./build/sop_gate_test --dump-graph [case]` is host-only: no scheduler, no
devices, no weights. For each case it prints every node's lists with their tile
plans, deps, successors and colour slots at the case's own batch shape, then
replays the init cascade and names any list that cannot be reached.

```
** list 24 (stage 3 row 0) owes 3 job(s) ... — DEADLOCK
** list 25 (stage 3 row 1) ...
** list 26 (stage 3 row 2) ...
** list 32 (stage 4 row 0) ...
```

All four before a GPU was touched. Afterwards, every case reports
`every list reachable`.

### Regression coverage

`graph_runtime_test` runs the existing FullBarrier MLP fixture at 257 rows and
asserts the discriminator directly: stage 1's dead row groups still owe `groups`
deps and released their stage-2 successors anyway. Verified to fail when the
deps gate is reintroduced:

```
Assertion `st.n_zero_lists == 3u * (G - groups)' failed.
```

---
## 7. Gate status

Four-card sweep, taken before section 5 landed (`0de68ee`) — **everything
passes, with no documented exceptions left**:

```
datablock 18/0 · workerop 5/0 · expert_ffn · model_format 4/0
sdk_layer_shape 14/0 · sdk_workerop 6/0 · sdk_sop 8/0 · sdk_coord 9/0
graph_runtime 7/0 · pipeline 40/0 · sop 37/0 · sop_unsupported 37/0
runtime_api 23/0 · denseweight 19/0 · sop_gate 8/0 · wheel 23/0/0
movement 25/0/1 · step6p5 31/0 · coord 15 cases · all source contracts
```

`coord`'s `granter-urgency-serving` passed on this sweep. It is a documented
flake (roughly 1 pass in 6 historically), so one green run is not a fix — it is
one sample.

Four-card sweep at `487e900` (section 5):

```
datablock 18/0 · workerop 5/0 · expert_ffn · model_format 4/0
sdk_layer_shape 14/0 · sdk_workerop 6/0 · sdk_sop 8/0 · sdk_coord 9/0
graph_runtime 7/0 · pipeline 40/0 · sop 37/0 · sop_unsupported 37/0
runtime_api 23/0 · denseweight 19/0 · sop_gate 8/0 · wheel 23/0/0
movement 25/0/1 · step6p5 31/0 · all source contracts
coord: granter-urgency-serving FAIL  (the documented pre-existing flake)
```

`sop 37/0` is what covers section 5 on the device: Gate B's colour-bind unit and
Gate D both live in its four-device half. `wheel 23/0/0` is what exercises the
unmasked fan-out colouring — `BulkRoute` is the only in-tree SOP that takes
extra sinks from the local ledger.

`coord`'s `granter-urgency-serving` passed on the `0de68ee` sweep and failed on
this one, which is the documented ~1-in-6 rate and not a change.

There was also an intermediate single-card sweep, taken while gpu_node was fully
booked by other tenants, which is only worth recording for what it CANNOT say:
`runtime_api`, `wheel`, `movement`, `step6p5`, `coord` and `sop`'s device half
all refuse to start below four CUDA devices, so it proved nothing about the
fan-out path.

## 8. Full-model acceptance and the E2E benchmark

This is the design's acceptance level 3 — the whole 64-layer Qwen3.6-27B
pipeline, GDN and FA and all, against the existing prefill reference — and it is
also the E2E benchmark, because the harness reports `rel_rms` and wall clock
from the same run.

Protocol per `scripts/bench/README.md`: arms interleaved round-robin inside ONE
`gpu run` reservation with the order rotated each round, one warmup and one
measured repeat per invocation, hard per-arm timeout, medians AND spread
reported. Only the library varies between arms; the harness tree is the same
checkout for both. Model `Qwen/Qwen3.6-27B` at `/data/models/Qwen3.6-27B`,
single L20X, `--profile-mode off`.

| arm | commit | what it is |
|---|---|---|
| `prod` | `b1de121` | pre-refactor production: JobQueue + WaitList + JobPromoter + SBW |
| `now` | `487e900` | this branch |

### 4 tokens, 2 rounds, one reservation

| arm | n | median (s) | min | max | spread | `rel_rms` | correct |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `now` | 2 | **2.8154** | 2.7436 | 2.8871 | 5.1% | 0.003905663 | yes |
| `prod` | 2 | 5.0091 | 4.9718 | 5.0464 | 1.5% | 0.003905663 | yes |

**−43.8%, or 1.78x.**

### 64 tokens, 2 rounds, one reservation

| arm | n | median (s) | min | max | spread | `rel_rms` | correct |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `now` | 2 | **3.4378** | 3.3686 | 3.5069 | 4.0% | 0.004228761 | yes |
| `prod` | 2 | 5.3486 | 5.1300 | 5.5672 | 8.2% | 0.004228761 | yes |

**−35.7%, or 1.56x.**

### 1024 tokens, 2 rounds, one reservation

| arm | n | median (s) | min | max | spread | `rel_rms` | correct |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `now` | 2 | **11.5354** | 11.4658 | 11.6050 | 1.2% | 0.019233005 | yes |
| `prod` | 2 | 14.7609 | 14.1013 | 15.4205 | 8.9% | 0.019233005 | yes |

**−21.9%, or 1.28x.**

### The shape of it

| tokens | `prod` (s) | `now` (s) | change |
|---:|---:|---:|---:|
| 4 | 5.0091 | 2.8154 | **−43.8%** (1.78x) |
| 64 | 5.3486 | 3.4378 | **−35.7%** (1.56x) |
| 1024 | 14.7609 | 11.5354 | **−21.9%** (1.28x) |

The gain shrinks as the batch grows, which is what it should do if what the
graph removed is scheduling latency: a per-SOP-boundary cost that is
token-independent (the 2026-08-27 measurement put it at 20–24 ms per boundary
across 130 nodes, 99% token-independent) is most of a 4-token run and a
minority of a 1024-token one. Nothing here touched a kernel, so none of it can
be body work.

`rel_rms` is **identical to the digit** across the two schedulers —
at both sizes — which is the acceptance, not the speed. The kernels did not
change; only the orchestration did. Same answer, same digits, faster. Both
values also match the documented 2026-08-26 `b1de121` production baseline
(`0.003905663` at 4, `0.004228760812` at 64, `0.019233004853` at 1024), so the
reference is the same reference and the comparison is against numbers that were
already on record.

### PR #150 as handed over does not run the full model

The first attempt at this benchmark had three arms — `prod`, `pr150` (`3cce427`,
the branch as PR #150 left it) and `now`. In that reservation:

```
prod   completed in 174 s (warmup 5.546 s, measured 5.532 s)
pr150  no warmup line after 600 s; killed by the per-arm timeout, and
       SIGKILL did not reap it -- the process stayed in the driver
```

That is the section-6 deadlock, and the full model is where it bites hardest:
64 layers of GDN and FA nodes, every one of them with FullBarrier stage
boundaries, and a 4-token batch that leaves 7 of 8 row groups jobless at every
one of those boundaries. So the jobless-list fix is not only what turned
`sop_gate` green — it is what makes the graph run the real model at all.

Stated with its limit: this is one observation, and it wedged the reservation
rather than returning a verdict, so it is reported as "did not reach warmup
within 600 s while `prod` did the same work in 174 s in the same reservation",
not as a measured time.

---

## What is still owed

1. **`coord`'s `granter-urgency-serving`** is a pre-existing flake at roughly
   1 pass in 6. It passed one sweep and failed the next this cycle. Nothing in
   this work touched the coordination daemons; it wants its own investigation.
2. **`n_pingpong` can now be deleted from the SOP ABI.** It is validated against
   the derivation and consulted by nothing. Removing it touches every SOP file
   plus `python/tests/test_gdn_sop_source.py`, which is why it was not done in
   the same change as making it non-authoritative.
3. **`AssignStaticSlabs` could colour one slab tighter than `SopWorkDemand`
   charges.** When no later stage reads the SOP source, the source colour is
   reusable — the colouring already exploits this, but the demand formula is
   descriptor-free and cannot, so a chain with no residual over-reserves by one.
   Correct and conservative, but not tight.
4. **The design's own remaining performance lever is the body, not the
   scheduler.** Section 12 of the design puts the scheduling ceiling at about
   4.4x and the rest on the row clamp and `sA` staging. The 1.28x at 1024 tokens
   is consistent with that: the scheduler's share of a large batch is small.
