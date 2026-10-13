"""CPU-only structure check for full48 AFD streaming placement."""
from pathlib import Path
import importlib.util
import json
import sys
import torch

PATH = Path(__file__).resolve().parents[3] / "python/tapid/bench/qwen35/qwen35_122b_full48_afd2a2f.py"
spec = importlib.util.spec_from_file_location("afd_full48", PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_stream_afd_places_shared_only_on_mixers_and_routed_only_on_expert_ranks(tmp_path, monkeypatch):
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
    assert counts == {"0": 48, "1": 48, "2": 6144, "3": 6144}
    assert set(model.dense) == {0, 1}
    assert len(model.dense[0]) == len(model.dense[1]) == 49
    assert all(expert == 256 for _, expert in model.experts[0])
    assert all(expert == 256 for _, expert in model.experts[1])
    assert all(expert < 128 for _, expert in model.experts[2])
    assert all(128 <= expert < 256 for _, expert in model.experts[3])
