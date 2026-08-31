from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_gdn_fixture_contract_is_public_and_core_free():
    contract = (ROOT / "include/models/gdn_prefill_e2e.cuh").read_text(encoding="utf-8")

    assert "kRows = 257u" in contract
    assert "kHidden = 128u" in contract
    assert "kKeyHeads = 2u" in contract
    assert "kKeyHeadDim = 16u" in contract
    assert "kValueHeads = 6u" in contract
    assert "kValueHeadDim = 16u" in contract
    assert "kEncodedDimsFlag" in contract
    assert "EncodeParams" in contract
    assert "DecodeParams" in contract
    assert "WeightLayout" in contract
    assert "kPaddedWeightElements = 131072u" in contract
    assert "include/tapid/" not in contract


def test_every_weighted_gdn_body_consumes_independent_denseweight_pointers():
    files = [
        "gdn_input_proj.cu",
        "gdn_conv_silu.cu",
        "gdn_scan_prep.cu",
        "gdn_gate_norm.cu",
        "gdn_out_proj_accum.cu",
    ]

    for name in files:
        source = (ROOT / "tests/qwen27b_ops" / name).read_text(encoding="utf-8")
        assert 'models/gdn_prefill_e2e.cuh' in source
        assert "HasEncodedDims(ctx.params.extended.metadata)" in source
        assert "MakeWeightLayout" not in source


def test_fused_gdn_weight_extents_are_explicitly_op_defined():
    contract = (ROOT / "include/models/qwen27b_contract.cuh").read_text(
        encoding="utf-8"
    )

    # GDN owns three specialized extents; Full Attention owns two more for its
    # heterogeneous Q/K/V and Q/K norm role sets.
    assert contract.count("tapid::WeightExtentRule::OpDefined") == 5


def test_gdn_sop_derives_scratch_slabs_from_real_dependencies_and_test_fixture():
    source = (ROOT / "tests/qwen27b_sops/gdn_sop.cu").read_text(encoding="utf-8")

    assert "REGISTER_TILE_STRATEGY(qwen27b_gdn_full_row" in source
    assert "REGISTER_TILE_STRATEGY(qwen27b_gdn_sequence_scan" in source
    assert "n_pingpong" not in source
    assert "s.weight_src = WeightSource::DenseWeight" in source
    for role in (
        "GdnNormScale",
        "GdnInputQkvz",
        "GdnInputBa",
        "GdnConv",
        "GdnALog",
        "GdnDtBias",
        "GdnGateNorm",
        "GdnOut",
    ):
        assert f"WeightRole::{role}" in source
    assert "MakeGdnSop(qwen27b::gdn_e2e::kHidden" in source
    assert "REGISTER_SOP(qwen27b_gdn_e2e" in source
    assert source.count("StageDependency::FullBarrier") >= 4
    assert source.count("StageDependency::RowStripe") >= 3


def test_sdev_links_workerops_and_gdn_runners_have_four_work_slabs():
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")

    assert "SETS := coord trace wheel full sopdev pyshim profilepy" in makefile
    assert (
        "SETFLAGS_sopdev := -DTAPID_TEST_PIPELINE_TRACE "
        "-DTAPID_TEST_WORK_SLABS=4"
    ) in makefile
    assert (
        "SETFLAGS_pyshim := -DTAPID_TEST_PIPELINE_TRACE "
        "-DTAPID_TEST_WORK_SLABS=4 -DTAPID_TEST_TOKEN_BUFFERS=2 "
        "-Xcompiler -fPIC"
    ) in makefile
    link_start = makefile.index("# Registered-SOP acceptance runner. Same")
    link = makefile[link_start:makefile.index("# Python pipeline scaffold", link_start)]
    assert "QWEN27B_KERNEL_SRCS" in link
    assert "LINK_SET,sopdev" in link
