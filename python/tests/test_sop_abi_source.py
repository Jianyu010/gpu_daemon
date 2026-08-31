from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_active_cpp_and_gate_sources_do_not_expose_n_pingpong():
    suffixes = {".cu", ".cuh", ".cc", ".cpp", ".h", ".sh"}
    offenders = []
    for directory in ("include", "src", "examples", "tests"):
        for path in (ROOT / directory).rglob("*"):
            if path.suffix not in suffixes:
                continue
            if "n_pingpong" in path.read_text(encoding="utf-8"):
                offenders.append(str(path.relative_to(ROOT)))
    assert offenders == []


def test_sop_abi_keeps_pinned_input_and_derives_scratch_demand():
    descriptor = (ROOT / "include/buffer_types.cuh").read_text(encoding="utf-8")
    registry = (ROOT / "src/registries.cu").read_text(encoding="utf-8")
    gate = (ROOT / "tests/sop_test.cu").read_text(encoding="utf-8")

    assert "uint8_t  _reserved_scratch" in descriptor
    assert "uint8_t  n_pinned" in descriptor
    assert "uint16_t _pad" in descriptor
    assert "offsetof(SOP, n_pinned) == 3" in descriptor
    assert "offsetof(SOP, combine_rule) == 12" in descriptor
    assert "offsetof(SOP, stage) == 20" in descriptor
    assert "SopChainScratchSlabs(*s) + (uint32_t)s->n_pinned" in registry
    assert "SopChainScratchSlabs(*b.sop)" in gate
