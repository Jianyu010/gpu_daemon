from pathlib import Path


def _shim_source() -> str:
    return (Path(__file__).resolve().parents[3] / "src/core/host_side/pyshim.cu").read_text(
        encoding="utf-8"
    )


def _function_source(source: str, name: str, next_name: str) -> str:
    return source.split(f"int {name}(", 1)[1].split(f"int {next_name}(", 1)[0]


def test_submit_entrypoints_prioritize_missing_plan_and_keep_race_defense():
    source = _shim_source()
    cases = (
        ("tapid_submit", "tapid_submit_v2", "s->sched.SubmitToken("),
        ("tapid_submit_v2", "tapid_fetch", "s->sched.SubmitTokenTyped("),
    )

    for name, next_name, dispatch in cases:
        body = _function_source(source, name, next_name)
        launched = body.find("s->launched")
        plan = body.find("s->sched.HasExecutionPlan()")
        weights = body.find("s->sched.IsWeightBound")
        submit = body.find(dispatch)
        race = body.find("shape == TensorShapeStatus::NoExecutionPlan", submit)

        assert launched >= 0, f"{name} must validate launched state"
        assert launched < plan < weights < submit, (
            f"{name} must report a missing execution plan before weight state "
            "and before scheduler submission"
        )
        assert race > submit, (
            f"{name} must retain the post-submit NoExecutionPlan race defense"
        )
        plan_branch = body[plan:weights]
        assert "return TAPID_ERR_STATE;" in plan_branch
        assert "no execution plan" in plan_branch


def test_tapid_submit_rejects_out_of_range_expert_before_forwarding():
    source = _shim_source()
    submit = source.split("int tapid_submit(", 1)[1].split("int64_t tapid_fetch(", 1)[0]

    bounds_check = submit.find("expert_hint >= (uint32_t)MAX_EXPERT_ID")
    forward = submit.find("s->sched.SubmitToken")

    assert bounds_check >= 0, "tapid_submit must reject expert_hint >= MAX_EXPERT_ID"
    assert bounds_check < forward, "expert_hint must be validated before SubmitToken"
    assert "return TAPID_ERR_ARG;" in submit[bounds_check:forward]


def test_tapid_submit_forwards_and_validates_the_explicit_runtime_shape():
    source = _shim_source()
    submit = source.split("int tapid_submit(", 1)[1].split("int64_t tapid_fetch(", 1)[0]

    assert "uint32_t n_rows, uint32_t n_cols" in submit
    assert (
        "SubmitToken(request_id, data, n, n_rows, n_cols, expert_hint)" in submit
    )
    assert "const TensorShapeStatus shape" in submit
    assert "shape != TensorShapeStatus::Ok" in submit


def test_tapid_submit_v2_preserves_explicit_storage_dtype():
    source = _shim_source()
    submit = source.split("int tapid_submit_v2(", 1)[1].split(
        "int64_t tapid_fetch(", 1
    )[0]
    assert "SubmitTokenTyped(" in submit
    assert "(DType)dtype" in submit


def test_python_denseweight_door_uses_current_bind_vocabulary_and_runtime_path():
    source = _shim_source()

    assert "int tapid_bind_weights_from_host(" in source
    assert "int tapid_bind_weights_from_host_v2(" in source
    assert "BindDenseWeightsFromHost(" in source
    assert "tapid_install_dense_weights" not in source
    assert "tapid_upload_expert_pool" not in source


def test_abi_size_table_does_not_export_model_weight_roles():
    source = _shim_source()
    table = source.split("static const uint32_t kValues[] = {", 1)[1].split("};", 1)[0]

    assert "WeightRole::" not in table
    assert "sizeof(TapidDenseWeightSpecV2)" in table
    assert "N_RECV_RING_DEPTH" in table


def test_tapid_fetch_consumes_the_shaped_result_payload():
    source = _shim_source()
    fetch = source.split("int64_t tapid_fetch(", 1)[1].split("}  // extern \"C\"", 1)[0]

    assert "uint32_t* out_rows, uint32_t* out_cols" in fetch
    assert "TensorResult r" in fetch
    assert "if (!r.ok)" in fetch
    assert "r.payload.size()" in fetch
    assert "r.payload.data()" in fetch
    assert "*out_rows = r.rows" in fetch
    assert "*out_cols = r.cols" in fetch


def test_expert_weight_binding_abi_is_append_only_and_validates_before_scheduler_call():
    source = _shim_source()
    assert 'struct TapidExpertWeightSpec' in source
    assert 'static_assert(sizeof(TapidExpertWeightSpec) == 32u' in source
    assert 'int tapid_bind_expert_weights(' in source
    bind = source.split('int tapid_bind_expert_weights(', 1)[1].split(
        'int tapid_expert_pool_bound(', 1)[0]
    for validation in (
        'MAX_LAYERS', 'MAX_EXPERTS_PER_LAYER', 'MAX_LOCAL_EXPERT_SLOTS',
        'EXPERT_SLOT_UNBOUND', 'DType::F32', 'DType::BF16',
        'in.gate_up == nullptr', 'in.down == nullptr', 'logical_id >= (int)s->n_devices',
    ):
        assert validation in bind, f'expert bind must validate {validation}'
    assert 's->sched.BindExpertWeights(' in bind
    assert 'logical_id, table' in bind
    assert bind.index('MAX_LOCAL_EXPERT_SLOTS') < bind.index('BindExpertWeights(')


def test_expert_weight_abi_size_is_appended_to_the_existing_size_table():
    source = _shim_source()
    table = source.split('static const uint32_t kValues[] = {', 1)[1].split('};', 1)[0]
    assert '(uint32_t)sizeof(TapidExpertWeightSpec)' in table


def test_clear_expert_weights_delegates_to_the_scheduler_clear():
    source = _shim_source()
    assert 'int tapid_clear_expert_weights(' in source
    clear = source.split('int tapid_clear_expert_weights(', 1)[1].split(
        'int tapid_expert_pool_bound(', 1)[0]
    assert 'logical_id >= (int)s->n_devices' in clear
    assert 's->sched.ClearExpertWeights(' in clear
    assert 'TAPID_ERR_REFUSED' in clear
    assert 'tapid_clear_expert_weights' in clear
