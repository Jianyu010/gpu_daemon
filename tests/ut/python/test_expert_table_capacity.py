"""CPU-only capacity and clear/rebind checks for the per-layer expert table."""
from pathlib import Path
from types import SimpleNamespace
import re

import pytest
import torch

from tapid.bench.abi import TapidError
from tapid.bench.session import (ExpertWeightBinding, MAX_LOCAL_EXPERT_SLOTS,
                                 Session)

ROOT = Path(__file__).resolve().parents[3]


class FakeCudaTensor:
    is_cuda = True
    dtype = torch.bfloat16
    device = SimpleNamespace(type="cuda", index=0)

    def __init__(self, pointer):
        self.pointer = pointer

    def is_contiguous(self):
        return True

    def data_ptr(self):
        return self.pointer


class FakeLibrary:
    def __init__(self):
        self.calls = []

    def tapid_bind_expert_weights(self, handle, logical_id, specs, count, timeout_ms):
        self.calls.append(("bind", count, specs[count - 1].layer,
                           specs[count - 1].expert_id))
        return 0

    def tapid_clear_expert_weights(self, handle, logical_id, timeout_ms):
        self.calls.append(("clear",))
        return 0


def fake_session():
    session = Session.__new__(Session)
    session._handle = object()
    session.gpu_ids = [0]
    session._lib = FakeLibrary()
    session._bound_keepalive = []
    return session


def bindings(count):
    gate, down = FakeCudaTensor(0x1000), FakeCudaTensor(0x2000)
    return [ExpertWeightBinding(i // 257, i % 257, gate, down)
            for i in range(count)]


@pytest.mark.parametrize("count", [4095, 4096, 6143, 6144, 8191, 8192])
def test_python_bind_accepts_capacity_boundaries_and_forwards_last_key(count):
    session = fake_session()
    session.bind_expert_weights(0, bindings(count))
    assert session._lib.calls == [("bind", count, (count - 1) // 257,
                                   (count - 1) % 257)]
    assert len(session._bound_keepalive) == 2 * count


def test_python_bind_rejects_one_past_capacity_before_tensor_scan():
    session = fake_session()
    with pytest.raises(TapidError, match="exceeds MAX_LOCAL_EXPERT_SLOTS 8192"):
        session.bind_expert_weights(0, [None] * 8193)
    assert session._lib.calls == []


def test_clear_then_rebind_at_new_capacity_preserves_borrowed_tensors_until_close():
    session = fake_session()
    session.bind_expert_weights(0, bindings(6144))
    session.clear_expert_weights(0)
    session.bind_expert_weights(0, bindings(8192))
    assert session._lib.calls == [
        ("bind", 6144, 6143 // 257, 6143 % 257),
        ("clear",),
        ("bind", 8192, 8191 // 257, 8191 % 257),
    ]
    assert len(session._bound_keepalive) == 2 * (6144 + 8192)


def test_cpp_and_python_capacity_match_and_device_guards_are_present():
    config = (ROOT / "include/core/shared/config.cuh").read_text()
    cpp = int(re.search(r"MAX_LOCAL_EXPERT_SLOTS = (\d+);", config).group(1))
    assert cpp == MAX_LOCAL_EXPERT_SLOTS == 8192
    substrate = (ROOT / "include/core/shared/data_substrate.cuh").read_text()
    assert "slot == EXPERT_SLOT_UNBOUND || slot >= (uint32_t)MAX_LOCAL_EXPERT_SLOTS" in substrate
    shim = (ROOT / "src/core/host_side/pyshim.cu").read_text()
    assert "n > (uint32_t)MAX_LOCAL_EXPERT_SLOTS" in shim
    assert "slot >= (uint32_t)MAX_LOCAL_EXPERT_SLOTS" in shim
    runtime = (ROOT / "src/core/host_side/tapid_runtime.cu").read_text()
    assert "slot >= (uint32_t)MAX_LOCAL_EXPERT_SLOTS" in runtime
    scheduler = (ROOT / "src/core/host_side/host_scheduler.cu").read_text()
    assert "i < (uint32_t)MAX_LOCAL_EXPERT_SLOTS" in scheduler
    agent = (ROOT / "src/core/host_side/device_agent.cu").read_text()
    assert "sizeof(ExpertWeightTable)" in agent
