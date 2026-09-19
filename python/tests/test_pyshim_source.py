from pathlib import Path


def _shim_source() -> str:
    return (Path(__file__).resolve().parents[2] / "src/tapid/pyshim.cu").read_text(
        encoding="utf-8"
    )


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
