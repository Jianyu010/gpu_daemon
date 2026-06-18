# Phase 5a · Step 2 — Pipeline (program) (progress)

**Status: NOT STARTED.** Design: [DESIGN_step2_pipeline.md](DESIGN_step2_pipeline.md).
**Blocked on:** Step 1 (needs `(class, layer)` on DataBlock).

## Task checklist

### A. Types
- [ ] `PipelineEdge` + `Pipeline` in `buffer_types.cuh`.
- [ ] `BlockClass` values for the MoE-transformer program (AttnIn, NormRoute, Dispatch, ExpertIngress, CombineIn, OutputHead).
- [ ] Decide D2.1 (layer-band keying), D2.3 (terminal as class vs special case).

### B. Lookup + stamp
- [ ] Device `PipelineNext(class, layer) -> (class', layer')`.
- [ ] JobIssuer: compute successor, stamp sink in `InitOutBuffer`.
- [ ] Terminal edge → route sink to output path (not re-queued).
- [ ] Layer counter advance correctness (loop + terminate at `n_layers`).

### C. Host load path
- [ ] Host command to load a `Pipeline` graph (extend `HostCommandType`); versioned (D2.2).

### D. Tests
- [ ] `tests/pipeline_test.cu` — dummy-SOP `A→B→A` cycle; assert successor stamping + layer advance + terminate.
- [ ] Regression: Legacy single-op (self/terminal edge) green.
- [ ] `Makefile` target `pipeline-test`.

### E. Verify on node
- [ ] `make pipeline-test ARCH=sm_89 && ./build/pipeline_test` → PASS.
- [ ] Record commit + node result.

## Decisions log
- (pending) D2.1, D2.2, D2.3.

## Notes
- Dummy SOPs only here — real SOPs are Step 3. Keep this step about the **transition machinery**.
- Fan-out edges (`route→dispatch`) are single edges; N-way placement is Step 8 inside the SOP.
