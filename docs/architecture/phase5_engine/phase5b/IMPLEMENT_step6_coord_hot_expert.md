# Phase 5b Step 6 IMPLEMENT - Coordination OPs and Hot-Expert Help

## Current Code Facts

- `include/tapid/coordination.cuh` exposes registration macros and typed payload
  views.
- `TapidRuntime` already exposes `enable_coord`, `disable_coord`, and
  `update_coord_params`.
- Existing coordination tests cover registered protocols, host signals, segment
  policy, and direct transport paths.
- `ExpertLocationMap`, `ResourceSlot`, and swap-expert structures exist in
  substrate vocabulary.
- The coord-control facade is caller-supplied-slot today: `enable_coord`
  consumes `EnableCoordPayload::slot`, and `disable_coord`/`update_coord_params`
  reuse it. Issue #57 tracks promoting this to a runtime-allocated `CoordSlot`
  handle. Not a correctness blocker; the caller-supplied path works for the Step
  6 gate, so #57 is a facade follow-up, not a Step 6 exit dependency.

## Coding Strategy

1. Move the hot-expert policy into a Qwen coordination TU that includes only
   public TAPID headers.
2. Define `ExpertSharePayload`, transport payload, cooldown params, and helper
   slot metadata.
3. Register trigger/request/grant/protocol leaves with the public macros.
4. Wire host signal DMA only through `REGISTER_HOST_SIGNAL`; do not call host
   queues directly from client code.
5. Connect dispatch's expert-location lookup to the published helper map.
6. Add runtime controls in the Qwen service path:
   `enable_coord`, `update_coord_params`, `disable_coord`.
7. Add diagnostics: helper active map, expert id, slot id, generation, and
   drain state in dumps or test logs.

## Failure Handling

- If a needed state transition is missing from substrate, open a core issue.
- If router-map publish can race reclaim, block the client and fix the generic
  publish-before-reclaim path.
- If helper drain cannot prove no in-flight users, keep ExpertShare disabled by
  default for correctness tests.

## Tests

- SDK drop-in registration test for Qwen ExpertShare leaves.
- Runtime enable/update/disable test with `dump_config` generation checks.
- Synthetic hotspot test that forces one helper publish and revoke.
- Qwen MoE dispatch test that observes helper availability in route decisions.
- Drain test: revoke helper, wait for in-flight work, then reclaim slot.

