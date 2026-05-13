# Phase 3 Progress

**Status: NOT STARTED**

---

## Prerequisite Decision

- [ ] **Stage chaining strategy**: Option A (sequential per token) vs Option B (pipelined)
      → Recommendation: start with Option A
- [ ] **Intermediate buffer design**: reuse TokenOutBuffer via pointer swap, or allocate
      dedicated IntermediateBuffer pool?

---

## Implementation Checklist

### Data Structures (buffer_types.cuh)
- [ ] `StageDirective` struct
- [ ] `PipelineDescriptor` struct with seqlock version counter
- [ ] `HostCommand` struct with type enum + payload + ready flag
- [ ] `HostCommandQueue` struct (CMD_QUEUE_DEPTH slots)

### DeviceConfig (device_config.cuh)
- [ ] Add `PipelineDescriptor* pipeline`
- [ ] Add `HostCommandQueue* hcq`

### HostCommandDecoder (coordinate_daemons.cu)
- [ ] `HostCommandDecoder()` daemon loop
- [ ] `ApplySetPipeline(payload)` with seqlock write protocol
- [ ] `ApplyUpdateDirective(payload)` with seqlock write protocol
- [ ] Block 6 case in `omni_entry` switch

### Block Renumbering (config.cuh)
- [ ] `N_DAEMON_BLOCKS` 6 → 7
- [ ] Verify `PersistentCore` worker index calculation still correct
- [ ] Update block comments throughout codebase

### JobIssuer Changes (scheduler_daemons.cu)
- [ ] Seqlock read of `PipelineDescriptor` at start of each issue cycle
- [ ] Use `local_stages[stage_idx].func` instead of `buffer.func_type`
- [ ] Use `local_stages[stage_idx].tiling` instead of `buffer.directive_type`
- [ ] (Phase 3A: single-stage only) read `stages[0]` only; ignore n_stages for now

### ScoreBoardWatcher Changes (scheduler_daemons.cu)
- [ ] (Phase 3B: multi-stage) detect stage completion, trigger next stage issue
      rather than immediately marking output B_READY

### DeviceAgent Changes (device_agent.cu)
- [ ] Allocate pinned `PipelineDescriptor` (cudaHostAllocMapped)
- [ ] Allocate pinned `HostCommandQueue`
- [ ] Initialize PipelineDescriptor with default 1-stage Gemm pipeline
- [ ] Add host command serialization thread + `SendCommand()` method
- [ ] Wire `pipeline*` and `hcq*` into `DeviceConfig`

### HostScheduler Changes (host_scheduler.cu)
- [ ] `set_pipeline(stages)` → serializes `SetPipelinePayload`, calls `SendCommand`
- [ ] `update_directive(stage_idx, params)` → serializes `UpdateDirectivePayload`

### Tests
- [ ] Existing single-stage tests pass with default pipeline (no host set_pipeline call)
- [ ] `set_pipeline` call mid-run updates kernel correctly (verify via output values)
- [ ] `update_directive` changes tiling params without restart
