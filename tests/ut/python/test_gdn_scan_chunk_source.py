from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]


def test_gdn_scan_chunk_contract_is_wired_end_to_end():
    body = (ROOT / "models/workerop/qwen3_6_27b_dense/gdn_scan.cu").read_text(
        encoding="utf-8"
    )
    tiling = (ROOT / "models/sop/qwen3_6_27b_dense/qwen_tiling.cuh").read_text(
        encoding="utf-8"
    )
    sop = (ROOT / "models/sop/qwen3_6_27b_dense/gdn_sop.cu").read_text(
        encoding="utf-8"
    )
    ctx = (ROOT / "include/tapid/worker_op.cuh").read_text(encoding="utf-8")
    shape = (ROOT / "include/tapid/stage_tiling.cuh").read_text(encoding="utf-8")

    assert "kGdnScanChunkRows" in tiling
    assert "GdnScanTiling" in tiling
    assert "GdnScanTiling" in sop
    assert "execution_generation" in ctx
    assert "GdnSidecarLoadEpoch" in body
    assert "atomic_ref<uint32_t" in body
    assert "ctx.row_beg != 0u || DK >" not in body
    assert "shape == StageShape::Sequence && choice.tile_rows != rows" not in shape


def test_runtime_shape_only_collapses_full_barrier_lists():
    shape = (ROOT / "include/tapid/stage_tiling.cuh").read_text(encoding="utf-8")
    assert "out.lists_used = dep == StageDependency::FullBarrier" in shape
    assert "invalid_sequence" in shape
