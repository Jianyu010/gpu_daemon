# Phase 5b Step 0 DESIGN - Preflight Contracts

## Goal

Freeze two prerequisites before model loading and deployment planning grow on
top of them:

1. the correctness-reference contract for Qwen text-prefill; and
2. the TAPID service device-pool contract.

Step 0 does not choose DP/EP or AFD placement. It establishes the immutable
device pool that both planners consume and the golden outputs used to verify
their execution.

## Compiler Capacity Versus Launched Topology

TAPID must distinguish compile-time storage capacity from launch-time realized
topology:

- `MAX_DEVICES` is a compile-time ABI capacity. It sizes fixed arrays, device
  structs, shared-memory arrays, and registry payloads. Changing it requires a
  full rebuild.
- `active_device_count` is a launch-time value in
  `1..MAX_DEVICES`. It is the number of logical devices created for one TAPID
  service instance.
- `tapid start <gpu0> ... <gpuN>` supplies the physical GPU ids. Their count
  becomes `active_device_count`; logical ids are the dense prefix
  `[0, active_device_count)` in the same order.
- the active pool is immutable until service restart. `load_model` and model
  reload may assign roles within this pool, but may not add, remove, or activate
  devices.

This split makes one binary usable on any active count up to its compiled cap
without making ABI-sized structures dynamic.

## Active-Prefix Invariant

Every fixed-capacity device-indexed table follows one rule:

```text
[0, active_device_count)          active and fully initialized
[active_device_count, MAX_DEVICES) inactive and zero/null
```

Inactive entries are capacity, not deployed hardware. They must never:

- receive a `DeviceAgent`, CUDA stream, daemon, or peer-access call;
- participate in host or device iteration, fan-out, routing, budgeting, or
  coordination scans;
- appear in a resolved placement or `dump_config` active-device list;
- be accepted as a `BlockRef.device_id`, `DestRoute.device_id`, output-mask
  bit, or deployment owner.

Code may iterate to `MAX_DEVICES` only for storage initialization, clearing, or
static-capacity validation. Semantic topology loops use
`active_device_count`.

## Allocation Rule

Fixed metadata and resource-heavy storage are different:

- ABI tables remain sized by `MAX_DEVICES`; their inactive tail is unused.
- host arrays may also remain fixed-capacity, but only the active prefix owns
  objects.
- CUDA allocations whose size depends on realized peers should use
  `active_device_count`. In particular, reception-ring demand is
  `active_device_count * N_RECV_RING_DEPTH`, not
  `MAX_DEVICES * N_RECV_RING_DEPTH`.
- a compile-time maximum such as `MAX_RECV_SLABS` may still size pointer tables,
  while a runtime `active_recv_slabs` controls allocation, scans, and budgets.

This avoids launching fewer devices while still paying the HBM cost of every
unused capacity slot.

## Ownership Boundaries

- **Compiler:** executable OP vocabulary and capacity limits:
  `REGISTER_SOP`, `REGISTER_WORKER_OP`, TriggerOP, RequestOP, GrantOP, and
  related registries; `MAX_DEVICES` and other ABI caps.
- **Launch:** selected physical GPU ids and immutable active pool; device
  discovery records properties and connectivity for those devices.
- **Runtime pipeline data:** arrangement of registered OPs, repetition,
  dimensions, row-availability semantics, and live constants.
- **Deployment planner:** policy plus overrides resolved over the launch-fixed
  pool into role groups, weight owners, boundary routes, and budgets.

The compiler does not own pipeline arrangement. The runtime validates that
every OP referenced by pipeline data exists in the compiled registry, then
installs the resolved program under the quiesce transaction.

## Reference Harness Contract

The existing Step 0 reference-harness scope remains intact:

- authored token-id inputs, with no tokenizer dependency;
- frozen named dumps from `embed_out` through per-layer internals to
  `head_logits`;
- model revision, dtype, tolerance, and input metadata stored with artifacts;
- per-layer and cumulative comparisons consumed by Steps 1-9.

The two Step 0 tracks meet in later verification: one declares where execution
may occur, while the other declares what correct execution produces.

## Exit Gate

Step 0 is complete only when both tracks pass:

- the Qwen reference harness produces stable persisted golden artifacts; and
- issue #63 lands, allowing one compiled TAPID binary to launch with a smaller
  active count than `MAX_DEVICES`, with inactive slots proven unused and
  out-of-active-range routing rejected.

