"""Model selection must not replace dense WorkerOPs with MoE arithmetic."""
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[3]
MOE = ROOT / "models/workerop/qwen3_5_122b_moe"
DENSE = ROOT / "models/workerop/qwen3_6_27b_dense"


def make_selection(model):
    result = subprocess.run(
        ["make", "-s", "-f", "Makefile", "-f", "-", "print_model_selection",
         f"MODEL={model}", "GDN_HF_OPERANDS=1", "GDN_HF_CHUNK=1",
         "FA_HF_OPERANDS=1", "MOE_HF_FFN=1"],
        cwd=ROOT, text=True, capture_output=True, check=True,
        input="print_model_selection:\n\t@echo SOURCES=$(MODEL_WORKEROP_SRCS)\n"
              "\t@echo FLAGS=$(NVCC_FLAGS)\n",
    )
    return dict(line.split("=", 1) for line in result.stdout.splitlines()
                if line.startswith(("SOURCES=", "FLAGS=")))


def test_model_builds_select_disjoint_worker_translation_units():
    dense = make_selection("qwen3_6_27b_dense")
    moe = make_selection("qwen3_5_122b_moe")
    dense_sources, moe_sources = set(dense["SOURCES"].split()), set(moe["SOURCES"].split())
    assert dense_sources and moe_sources
    assert dense_sources.isdisjoint(moe_sources)
    assert {Path(p).stem for p in dense_sources}.isdisjoint(
        {Path(p).stem for p in moe_sources})  # Make's object paths use basenames.
    assert all("/qwen3_6_27b_dense/" in p for p in dense_sources)
    assert all("/qwen3_5_122b_moe/" in p for p in moe_sources)
    assert "TAPID_ROUTER_ACCUMULATION" not in dense["FLAGS"]
    assert "TAPID_ROUTER_ACCUMULATION" in moe["FLAGS"]


def test_dense_workers_do_not_consume_moe_precision_switches():
    for source in DENSE.glob("*.cu"):
        text = source.read_text()
        assert "qwen3_5_122b_moe" not in text, source
        assert not re.search(r"TAPID_(?:GDN_HF|FA_HF|MOE_HF|GDN_ACCUMULATION|ROUTER_ACCUMULATION)", text), source


def test_moe_mixer_registrations_have_private_ids():
    spec = (ROOT / "models/model_assembly/qwen3_5_122b_moe/model_spec.cuh").read_text()
    ids = {name: int(value) for name, value in re.findall(
        r"FuncType\s+(\w+)\s*=\s*\(FuncType\)(\d+)", spec)}
    seen = set()
    for source in MOE.glob("qwen35_*.cu"):
        text = source.read_text()
        match = re.search(r"REGISTER_WORKER_OP\(qwen35_122b_\w+,\s*qwen35_122b::op::(\w+),", text)
        assert match, source
        value = ids[match[1]]
        assert value not in seen and 186 <= value <= 196
        seen.add(value)
        assert "qwen27b::" not in text, source
        assert "qwen3_6_27b_dense/" not in text, source
    assert seen == set(range(186, 197))
    sop = (ROOT / "models/sop/qwen3_5_122b_moe/mixer_sops.cu").read_text()
    assert "using qwen27b::op::" not in sop
    for name, value in ids.items():
        if 186 <= value <= 196:
            assert f"using qwen35_122b::op::{name};" in sop
