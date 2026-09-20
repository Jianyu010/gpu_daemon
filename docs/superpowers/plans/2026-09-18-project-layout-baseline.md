# Project layout — compile baseline

Base commit: `ed3d279`. This is the reference table every later Phase's `VERIFY` run must match: no new FAIL in either table below, and the pytest line must stay `6 failed, 119 passed` with the same 6 failing test names (the pass count may change only if tests are moved/renamed, and that must be explained in that phase's commit).

## Binaries (33/33 ok)

| target | result |
|---|---|
| coord_registry_test | ok |
| datablock_test | ok |
| denseweight_gpu_test | ok |
| expert_ffn_test | ok |
| graph_runtime_test | ok |
| group_runtime_test | ok |
| movement_e2e_test | ok |
| phase5a_step6p5_full_procedure_test | ok |
| phase5b_step1_model_format_test | ok |
| pipeline_test | ok |
| runtime_api_test | ok |
| sdk_dropin_coord_test | ok |
| sdk_dropin_layer_shape_test | ok |
| sdk_dropin_sop_test | ok |
| sdk_dropin_workerop_test | ok |
| sop_gate_test | ok |
| sop_test | ok |
| wheel_e2e_test | ok |
| workerop_test | ok |
| tapid | ok |
| tapid_test | ok |
| phase3_e2e_runner | ok |
| phase4_e2e_runner | ok |
| ipc_e2e_runner | ok |
| coord_registry_runner | ok |
| libtapid_py.so | ok |
| libtapid_profile_py.so | ok |
| sop_gate_profile_test | ok |
| core_profile_test | ok |
| graph_builder_test | ok |
| op_body_bench | ok |
| runtime_shape_test | ok |
| qwen27b_kernel_test | ok |

Clean build wall: 159 s.

## Contracts (all PASS)

| contract | result |
|---|---|
| sdk-boundary-lint | PASS |
| test-daemon-layout | PASS |
| test-jobissuer-pipeline-source | PASS |
| test-command-exercise-source | PASS |
| test-phase3c-source-contracts | PASS |
| test-phase5a-step2-source-contracts | PASS |
| test-phase5a-step3-source-contracts | PASS |
| test-phase5a-step4-source-contracts | PASS |
| test-phase5a-step4p5-source-contracts | PASS |
| test-phase5a-step5-source-contracts | PASS |
| test-phase5a-step6p5-source-contracts | PASS |
| test-tile-strategy-host-contract | PASS |
| test-graph-completion-order | PASS |
| test-phase4b-shutdown-contracts | PASS |
| test-contracts | PASS |
| test-device-agent-contracts | PASS |
| test-decoder-contracts | PASS |
| test-host-command-contracts | PASS |
| test-phase4-contracts | PASS |
| graph-builder-test | PASS |
| runtime-shape-test | PASS |
| group-runtime-test | PASS |

## pytest (python/tests)

`6 failed, 119 passed`

Pre-existing failures (must reappear by these exact names, no more, no fewer):

- `test_core_profile_source.py::test_jobissuer_profile_names_every_requested_phase_and_stall`
- `test_core_profile_source.py::test_sbw_profile_separates_promotion_completion_cleanup_and_idle_scans`
- `test_core_profile_source.py::test_worker_profile_covers_dequeue_body_retirement_and_starvation_states`
- `test_fa_denseweight_case.py::test_fa_sop_uses_denseweight_roles_and_separate_metadata_word`
- `test_gdn_sop_source.py::test_sdev_links_workerops_and_gdn_runners_have_four_work_slabs`
- `test_phase5b_golden.py::test_gdn_scan_capture_is_reproducible`

## Rule for later phases

Every later phase's `VERIFY` table must match this baseline line by line: no new FAIL in the binary or contract tables, and pytest must show no new failing test names (the total pass count may change only when tests are moved or renamed, and that must be explained in that phase's commit).
