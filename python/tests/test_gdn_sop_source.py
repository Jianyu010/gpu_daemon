from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_gdn_fixture_contract_is_public_and_core_free():
    contract = (ROOT / "include/models/gdn_prefill_e2e.cuh").read_text()

    assert "kRows = 257u" in contract
    assert "kHidden = 128u" in contract
    assert "kKeyHeads = 2u" in contract
    assert "kKeyHeadDim = 16u" in contract
    assert "kValueHeads = 6u" in contract
    assert "kValueHeadDim = 16u" in contract
    assert "kPackedFlag" in contract
    assert "EncodeParams" in contract
    assert "DecodeParams" in contract
    assert "WeightLayout" in contract
    assert "kPaddedWeightElements = 131072u" in contract
    assert "include/tapid/" not in contract


def test_every_weighted_gdn_body_supports_the_packed_fixture():
    files = [
        "gdn_input_proj.cu",
        "gdn_conv_silu.cu",
        "gdn_scan_prep.cu",
        "gdn_gate_norm.cu",
        "gdn_out_proj_accum.cu",
    ]

    for name in files:
        source = (ROOT / "tests/qwen27b_ops" / name).read_text()
        assert 'models/gdn_prefill_e2e.cuh' in source
        assert "IsPacked(ctx.params.gemm.split_k)" in source
        assert "MakeWeightLayout" in source


def test_gdn_sop_has_two_scratch_slabs_real_dependencies_and_test_fixture():
    source = (ROOT / "tests/qwen27b_sops/gdn_sop.cu").read_text()

    assert "REGISTER_TILE_STRATEGY(qwen27b_gdn_full_row" in source
    assert "REGISTER_TILE_STRATEGY(qwen27b_gdn_sequence_scan" in source
    assert "s.n_pingpong = 2u" in source
    assert "s.weight_src = WeightSource::RoutedExpert" in source
    assert "MakeGdnSop(qwen27b::gdn_e2e::kHidden" in source
    assert "REGISTER_SOP(qwen27b_gdn_e2e" in source
    assert source.count("StageDependency::FullBarrier") >= 4
    assert source.count("StageDependency::RowStripe") >= 3


def test_sdev_links_workerops_and_gdn_runners_have_four_work_slabs():
    makefile = (ROOT / "Makefile").read_text()

    assert "SETS := coord trace wheel full sopdev pyshim" in makefile
    assert (
        "SETFLAGS_sopdev := -DTAPID_TEST_PIPELINE_TRACE "
        "-DTAPID_TEST_WORK_SLABS=4"
    ) in makefile
    assert (
        "SETFLAGS_pyshim := -DTAPID_TEST_PIPELINE_TRACE "
        "-DTAPID_TEST_WORK_SLABS=4 -Xcompiler -fPIC"
    ) in makefile
    link_start = makefile.index("# Registered-SOP acceptance runner. Same")
    link = makefile[link_start:makefile.index("# Python pipeline scaffold", link_start)]
    assert "QWEN27B_KERNEL_SRCS" in link
    assert "LINK_SET,sopdev" in link
