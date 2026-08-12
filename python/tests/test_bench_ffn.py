from __future__ import annotations

from types import SimpleNamespace

from tapid.bench import abi as A
from tapid.bench.cases import ffn


class _FakePool:
    def __init__(self, size: int):
        self._size = size
        self.assignments = []

    def __setitem__(self, key, value):
        self.assignments.append((key, value))

    def numel(self) -> int:
        return self._size

    def data_ptr(self) -> int:
        return 0x1234


class _FakeSession:
    def __init__(self):
        self.gpu_ids = [3]
        self.abi = {
            A.N_LOCAL_EXPERT_PER_DEVICE: 64,
            A.EXPERT_DIM_0: 8,
            A.EXPERT_DIM_1: 8,
        }
        self.bind_args = None

    def bind_expert_pool(self, *args, **kwargs):
        self.bind_args = (args, kwargs)


def test_stage_weights_uses_physical_gpu_for_logical_device_zero(monkeypatch):
    calls = {}

    def zeros(size, *, dtype, device):
        calls["zeros"] = (size, dtype, device)
        return _FakePool(size)

    def synchronize(*, device=None):
        calls["synchronize"] = device

    fake_torch = SimpleNamespace(
        float32=object(),
        zeros=zeros,
        cuda=SimpleNamespace(synchronize=synchronize),
    )
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)

    session = _FakeSession()
    assert ffn._stage_weights(session)

    assert calls["zeros"][2] == "cuda:3"
    assert calls["synchronize"] == 3
    assert session.bind_args[0][0] == 0
