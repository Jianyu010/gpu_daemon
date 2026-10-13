from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]


def test_gdn_fixture_contract_is_public_and_core_free():
    contract = (ROOT / "models/workerop/qwen3_6_27b_dense/gdn_prefill_e2e.cuh").read_text(encoding="utf-8")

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
        source = (ROOT / "models/workerop/qwen3_6_27b_dense" / name).read_text(encoding="utf-8")
        assert 'gdn_prefill_e2e.cuh' in source
        assert "HasEncodedDims(ctx.params.extended.metadata)" in source
        assert "MakeWeightLayout" not in source


def test_fused_gdn_weight_extents_are_explicitly_op_defined():
    contract = (ROOT / "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh").read_text(
        encoding="utf-8"
    )

    # GDN owns three specialized extents; Full Attention owns two more for its
    # heterogeneous Q/K/V and Q/K norm role sets; the LM head owns one — its
    # weight-column range is the body's sub-block mapping, not a DimRule
    # output width.
    assert contract.count("tapid::WeightExtentRule::OpDefined") == 6


def test_gdn_sop_has_two_scratch_slabs_real_dependencies_and_test_fixture():
    source = (ROOT / "models/sop/qwen3_6_27b_dense/gdn_sop.cu").read_text(encoding="utf-8")

    assert "REGISTER_SOP_TILING" in source
    assert "qwen27b_sopdev::GdnScanTiling" in source
    assert "s.n_pingpong = 2u" in source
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
        assert f"qwen27b::role::{role}" in source
    assert "MakeGdnSop(qwen27b::gdn_e2e::kHidden" in source
    assert "REGISTER_SOP(qwen27b_gdn_e2e" in source
    assert source.count("StageDependency::FullBarrier") >= 4
    assert source.count("StageDependency::RowStripe") >= 3


def test_pr2_non_gemm_tiling_keeps_scan_sequence_and_declares_reduction_units():
    tiling = (ROOT / "models/sop/qwen3_6_27b_dense/qwen_tiling.cuh").read_text(
        encoding="utf-8"
    )
    gdn = (ROOT / "models/sop/qwen3_6_27b_dense/gdn_sop.cu").read_text(
        encoding="utf-8"
    )
    fa = (ROOT / "models/sop/qwen3_6_27b_dense/fa_sop.cu").read_text(
        encoding="utf-8"
    )
    spec = (ROOT / "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh").read_text(
        encoding="utf-8"
    )

    for symbol in (
        "PointwiseRows", "GdnConvTiling", "GdnScanPrepTiling",
        "GdnGateNormTiling", "QkNormTiling",
    ):
        assert symbol in tiling
    assert "GdnConvTiling" in gdn and "GdnScanPrepTiling" in gdn
    assert "GdnGateNormTiling" in gdn
    assert "QkNormTiling" in fa
    assert "StageShape::Sequence" in spec and "GdnScan" in spec
    assert "StageShape::RowReduce, 0u, 128u, 0u, 0u, 0u, 128u" in spec
    assert "StageShape::RowReduce, tapid::capacity::kWorkerSmemBytes" in spec


def test_sdev_links_workerops_and_gdn_runners_have_four_work_slabs():
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")

    def words(variable):
        line = next(
            item for item in makefile.splitlines()
            if item.startswith(f"{variable} :=")
        )
        return set(line.split(":=", 1)[1].split())

    assert {"sopdev", "pyshim", "profilepy"} <= words("SETS")
    assert {
        "-DTAPID_TEST_PIPELINE_TRACE",
        "-DTAPID_TEST_WORK_SLABS=4",
    } <= words("SETFLAGS_sopdev")
    # pyshim's slab count is a knob, not a pin: PYSHIM_SLABS defaults to 4
    # (the normal configuration, matching sopdev/profilepy) and the a100
    # deployment profile overrides it to 16. A pinned
    # -DTAPID_TEST_WORK_SLABS=16 here would win the TAPID_TEST_ branch in
    # config.cuh on every profile and leak a deployment value into the
    # normal configuration.
    assert {
        "-DTAPID_TEST_PIPELINE_TRACE",
        "-DTAPID_TEST_WORK_SLABS=$(PYSHIM_SLABS)",
        "-DTAPID_TEST_TOKEN_BUFFERS=2",
        "-Xcompiler",
        "-fPIC",
    } <= words("SETFLAGS_pyshim")
    assert "PYSHIM_SLABS ?= 4" in makefile
    assert "  PYSHIM_SLABS := 16" in makefile
    # Check evaluated flags rather than pinning the old literal assignment.
    import subprocess
    rule = "include Makefile\nprint-profile:\n\t@printf '%s\\n' '$(WORKERS)' '$(PROFILE_FLAGS)'\n"
    output = subprocess.check_output(["make", "--no-print-directory", "-s", "-f", "-",
        "print-profile", "PROFILE=a100"], input=rule, text=True, cwd=ROOT).splitlines()
    assert int(output[0]) == 99
    assert "-DTAPID_WORKERS_PER_DEVICE=99" in output[1].split()
    assert "-DTAPID_N_WORK_SLABS=16" in output[1].split()
    assert {
        "-DTAPID_TEST_CORE_PROFILE",
        "-DTAPID_TEST_WORK_SLABS=4",
        "-DTAPID_TEST_TOKEN_BUFFERS=2",
    } <= words("SETFLAGS_profilepy")
    link_start = makefile.index("# Registered-SOP acceptance runner. Same")
    link = makefile[link_start:makefile.index("# Python pipeline scaffold", link_start)]
    assert "MODEL_WORKEROP_SRCS" in link
    assert "LINK_SET,sopdev" in link
