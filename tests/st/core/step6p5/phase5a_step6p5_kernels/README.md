# Phase 5a · Step 6.5 — SDK-only developer kernel directory

This directory is the **kernel-developer persona** surface for Step 6.5
(DESIGN_step6p5 §2.1, IMPLEMENT_step6p5 §2 D1-D5). A developer authors SOPs,
WorkerOPs, coordination leaves, and a layer-shape template here using ONLY the
public `tapid/*.cuh` SDK headers, then links these TUs into the Step-6.5
integrated test binary. No file in this directory may include a private TAPID
core header (`host_scheduler.cuh`, `scheduler_daemons.cuh`,
`coordinate_daemons.cuh`, `device_agent.cuh`, `workers.cuh`,
`registry-storage` internals, `auxiliary.cuh`, `data_substrate.cuh`,
`kernels/...`). The boundary lint gate
(`tests/ut/source_contracts/sdk_boundary_lint.sh --extra-dropin-dir tests/st/core/step6p5/phase5a_step6p5_kernels`)
enforces this over every `*.cu` here.

## Files

| File | Provides |
|---|---|
| `step6p5_vocabulary.cuh` | Shared Step-6.5 id constants (node kinds, WorkerOP ids, coordination ids, layer-shape id, params struct). A public helper header — included by the TUs below so they agree on the same keyspace without naming private core. |
| `step6p5_workerops.cu` | SDK-only WorkerOP bodies + `KernelDescriptor`s: `AffineExact`, `RouteBySeq`, `DeviceTag`, `CombineBySeq`, `TerminalPass`. Registered via `REGISTER_WORKER_OP`. |
| `step6p5_sops.cu` | SDK-only SOP descriptors: straight affine, two-stage affine (RowStripe + FullBarrier), BulkByDevice route, device-weighted tag, per-sequence sum combine, terminal. Registered via `REGISTER_SOP`. |
| `step6p5_coord.cu` | SDK-only coordination leaves: one persistent protocol whose `propose_transport` returns `DirectWriteIntent`, and one one-shot self-reclaiming protocol, plus an Immediate host-signal handler. Registered via `REGISTER_COORD_*` / `REGISTER_HOST_SIGNAL`. |
| `step6p5_layer_shape.cu` | SDK-only layer-shape template that emits the full test pipeline fragment (`affine → multi_affine → route → dev_weighted → combine`; `load_model` appends the terminal tail). Registered via `REGISTER_LAYER_SHAPE`. |

## Public headers a TU here may include

Only `tapid/*.cuh` (which re-export the shared ABI `buffer_types.cuh` +
`config.cuh` transitively), standard `<...>` headers, and this directory's own
`step6p5_vocabulary.cuh` public helper. The `KernelDescriptor`/`TileCtx`/
`SOP`/`Step`/`CoordRequest`/`CoordGrant` types come through the public tapid
headers; no private core header is needed to author a kernel, a protocol, or a
layer-shape template.

## Bring-up scoping (see PROGRESS_step6p5)

- **Local flavor first.** The route SOP uses mask `1<<0` (one contributing
  device) and the combine SOP uses `expected_static=1`. This proves the full
  `load_model → feed → gather` chain with an exact CPU oracle. The
  cross-device flavor (mask = all devices, multi-contributor combine, route-back
  hop) is a follow-up slice; its vocabulary is reserved so no id renumbering is
  needed.
- **Weight-free transforms.** `WeightedProject` (real matvec over
  `WeightPool`-bound weights) is deferred: the production checkpoint/tensor
  loader is a Phase-5.2 item, and `WeightSource::DenseWeight` binding is not yet
  exercised by any SDK-only TU. The landed OPs use distinct per-OP scalar
  constants so the CPU oracle is exact and skipped/duplicated/reordered/misrouted
  stages still produce wrong outputs.
- **Coordination firing.** Both protocols are driven through the existing public
  `HostScheduler::InjectTestCoord(logical_id, CoordType, cookie)` test hook
  (scheduler-owner sub-persona) and witnessed via `ReadAgentCRQ` /
  `ReadAgentRtCfg`. The persistent protocol returns `DirectWriteIntent`
  (`propose_transport = true`, `xfer.bytes = 0` → the daemon's
  `CoordDirectTransport` advances the state machine with no peer write). The
  one-shot self-reclaims via the generic `OneShot` lifecycle reclaim in
  `FulfillFinalizeDispatch`. Driving the one-shot through the host-signal DMA
  path is avoided: `EmitTransportSignal` forces `SignalId::ExpertShareDma` for
  any non-test `CoordType`, which would hijack the production 256 MiB DMA
  handler with a null `src`; the registered Immediate host-signal handler is
  instead exercised through `HostScheduler::TriggerHostSignalProbe`.
