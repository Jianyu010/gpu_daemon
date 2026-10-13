"""CPU-only full48 AFD 1A+3F topology and streamed-weight structure checks."""
from pathlib import Path
import importlib.util
import json
import torch

from models.model_assembly.qwen3_5_122b_moe import placement

ROOT = Path(__file__).resolve().parents[3]
PATH = ROOT / "python/tapid/bench/qwen35/qwen35_122b_full48_afd1a3f.py"
spec = importlib.util.spec_from_file_location("afd_full48_1a3f", PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_plan_masks_shards_and_single_origin_are_consistent():
    plan = placement.build_plan("afd-1a3f")
    p = placement.placement_for("afd-1a3f")
    assert plan.ep_group == 0b1110
    assert plan.mixer_group == 0b0001
    assert plan.inflight_quota == 1
    assert p.mixer_devices == (0,)
    assert p.expert_devices == (1, 2, 3)
    assert p.routed_expert_shards() == [(1, 0, 86), (2, 86, 171), (3, 171, 256)]
    assert len({expert for _, start, end in p.routed_expert_shards()
                for expert in range(start, end)}) == 256
    # The actual C++ FeedTargets/SelectMixerOrigin policy receives only bit 0.
    strategies = (ROOT / "include/core/shared/parallel_plan.cuh").read_text()
    host = (ROOT / "src/core/host_side/io_interface.cu").read_text()
    assert "if (p.mixer_group != 0u) return p.mixer_group;" in strategies
    assert "SelectMixerOrigin(" in host
    assert "plan.mixer_group ? feed_origin_cursor_ : 0u" in host
    # Expert-only ranks are valid admission sources after the EP host fix.
    scheduler = (ROOT / "src/core/host_side/host_scheduler.cu").read_text()
    assert "IsExpertWeightTableBound()" in scheduler


def test_stream_afd1a3f_keeps_shared_on_mixer_and_distributes_routed(tmp_path, monkeypatch):
    index = {"weight_map": {"x": "fake", module.loader.FINAL_NORM_NAME: "fake"}}
    (tmp_path / module.loader.INDEX_FILENAME).write_text(json.dumps(index))

    class FakeFile:
        def __enter__(self):
            return self
        def __exit__(self, *_):
            pass
        def get_tensor(self, name):
            return torch.ones(3072, dtype=torch.bfloat16)

    monkeypatch.setattr(module, "safe_open", lambda *a, **k: FakeFile())
    monkeypatch.setattr(module.loader, "tensor_names", lambda layer: {"x": "x"})
    monkeypatch.setattr(module.loader, "build_dense_weights",
                        lambda raw, **kwargs: [(kwargs["layers"][0], "dense")])
    def fake_experts(raw, *, device, expert_ids, include_shared, num_layers, layers):
        return [(layers[0], expert) for expert in expert_ids] + (
            [(layers[0], 256)] if include_shared else [])
    monkeypatch.setattr(module.loader, "build_expert_bindings", fake_experts)
    model, counts = module.stream_afd(tmp_path, [0, 1, 2, 3])
    assert counts == {"0": 48, "1": 4128, "2": 4080, "3": 4080}
    assert set(model.dense) == {0}
    assert len(model.dense[0]) == 49
    assert all(expert == 256 for _, expert in model.experts[0])
    assert all(expert < 86 for _, expert in model.experts[1])
    assert all(86 <= expert < 171 for _, expert in model.experts[2])
    assert all(171 <= expert < 256 for _, expert in model.experts[3])


def test_four_layer_loader_and_runner_gate_preserve_afd_placement(monkeypatch):
    import qwen35_122b_g2_multi as multi
    assert multi.GATE_GPU_COUNT["afd-1a3f"] == 4
    args = multi.parse_args(["--mode", "afd-1a3f", "--checkpoint", "/tmp/checkpoint",
                             "--reference-dir", "/tmp/reference"])
    assert args.mode == "afd-1a3f"

    calls = []
    monkeypatch.setattr(module.loader, "build_dense_weights", lambda raw: ["dense"])
    def fake_experts(raw, *, device, expert_ids, include_shared):
        calls.append((device, tuple(expert_ids), include_shared))
        return [(device, include_shared)]
    monkeypatch.setattr(module.loader, "build_expert_bindings", fake_experts)
    plan = placement.build_plan("afd-1a3f")
    model = placement.build_loaded_model_for_plan(
        {}, plan, gpu_ids=(0, 1, 2, 3), placement=placement.placement_for("afd-1a3f"))
    assert set(model.dense) == {0}
    assert set(model.experts) == {0, 1, 2, 3}
    assert ("cuda:0", (), True) in calls
    assert ("cuda:1", tuple(range(0, 86)), False) in calls
    assert ("cuda:2", tuple(range(86, 171)), False) in calls
    assert ("cuda:3", tuple(range(171, 256)), False) in calls
