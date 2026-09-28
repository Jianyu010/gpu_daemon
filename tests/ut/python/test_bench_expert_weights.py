from __future__ import annotations

import ctypes
from types import SimpleNamespace

import pytest

from tapid.bench.abi import DTYPE_BF16, DTYPE_F32, ExpertWeightSpec
from tapid.bench.session import ExpertWeightBinding, Session
from tapid.bench.abi import TapidError


class _CudaTensor:
    def __init__(self, address, *, dtype='torch.float32', device=0,
                 contiguous=True, is_cuda=True):
        self._address = address
        self.dtype = dtype
        self.device = SimpleNamespace(type='cuda' if is_cuda else 'cpu', index=device)
        self.is_cuda = is_cuda
        self._contiguous = contiguous

    def is_contiguous(self):
        return self._contiguous

    def data_ptr(self):
        return self._address


class _Lib:
    def __init__(self, result=0):
        self.result = result
        self.args = None

    def tapid_bind_expert_weights(self, *args):
        self.args = args
        return self.result


class _Abi:
    def __init__(self, lib):
        self.lib = lib

    def last_error(self):
        return 'native bind rejected'


def _session(gpu_ids=(3,), result=0):
    lib = _Lib(result)
    session = Session.__new__(Session)
    session.abi = _Abi(lib)
    session._lib = lib
    session._handle = ctypes.c_void_p(0xCAFE)
    session._launched = False
    session._bound_keepalive = []
    session.gpu_ids = list(gpu_ids)
    return session, lib


def test_expert_weight_abi_record_has_fixed_append_only_layout():
    assert ctypes.sizeof(ExpertWeightSpec) == 32
    assert ExpertWeightSpec.layer.offset == 0
    assert ExpertWeightSpec.expert_id.offset == 4
    assert ExpertWeightSpec.gate_up.offset == 8
    assert ExpertWeightSpec.down.offset == 16
    assert ExpertWeightSpec.dtype.offset == 24
    assert ExpertWeightSpec.reserved.offset == 28


def test_bind_expert_weights_packs_cuda_binding_and_keeps_both_tensors_alive():
    session, lib = _session((3,))
    gate_up = _CudaTensor(0x10000, dtype='torch.bfloat16', device=3)
    down = _CudaTensor(0x20000, dtype='torch.bfloat16', device=3)

    result = session.bind_expert_weights(
        0, [ExpertWeightBinding(7, 256, gate_up, down)], timeout_ms=2345)

    assert result is session
    handle, logical_id, specs, count, timeout_ms = lib.args
    assert handle.value == 0xCAFE
    assert logical_id == 0
    assert count == 1
    assert timeout_ms == 2345
    assert specs[0].layer == 7
    assert specs[0].expert_id == 256
    assert specs[0].gate_up == 0x10000
    assert specs[0].down == 0x20000
    assert specs[0].dtype == DTYPE_BF16
    assert specs[0].reserved == 0
    assert gate_up in session._bound_keepalive
    assert down in session._bound_keepalive


def test_bind_expert_weights_accepts_float32_storage():
    session, lib = _session((2,))
    gate_up = _CudaTensor(0x30000, device=2)
    down = _CudaTensor(0x40000, device=2)

    session.bind_expert_weights(0, [ExpertWeightBinding(0, 0, gate_up, down)])

    assert lib.args[2][0].dtype == DTYPE_F32


@pytest.mark.parametrize('bad_pair, message', [
    ((_CudaTensor(1, is_cuda=False), _CudaTensor(2, is_cuda=False)), 'CUDA'),
    ((_CudaTensor(1, contiguous=False), _CudaTensor(2)), 'contiguous'),
    ((_CudaTensor(1, dtype='torch.float16'), _CudaTensor(2, dtype='torch.float16')), 'float32 or bfloat16'),
    ((_CudaTensor(1), _CudaTensor(2, dtype='torch.bfloat16')), 'same dtype'),
    ((_CudaTensor(1, device=3), _CudaTensor(2, device=4)), 'same CUDA device'),
    ((_CudaTensor(1, device=4), _CudaTensor(2, device=4)), 'logical device'),
])
def test_bind_expert_weights_rejects_invalid_tensor_pairs_before_native_call(bad_pair, message):
    session, lib = _session((3,))

    with pytest.raises(TapidError, match=message):
        session.bind_expert_weights(0, [ExpertWeightBinding(0, 0, *bad_pair)])

    assert lib.args is None
    assert session._bound_keepalive == []


def test_bind_expert_weights_rejects_empty_or_duplicate_binding_keys():
    session, lib = _session((3,))
    a, b, c, d = (_CudaTensor(i, device=3) for i in (1, 2, 3, 4))

    with pytest.raises(TapidError, match='at least one'):
        session.bind_expert_weights(0, [])
    with pytest.raises(TapidError, match='duplicate'):
        session.bind_expert_weights(0, [
            ExpertWeightBinding(2, 5, a, b),
            ExpertWeightBinding(2, 5, c, d),
        ])

    assert lib.args is None


def test_bind_expert_weights_rejects_invalid_logical_id_before_native_call():
    session, lib = _session((3,))
    with pytest.raises(TapidError, match='logical_id'):
        session.bind_expert_weights(-1, [ExpertWeightBinding(
            0, 0, _CudaTensor(1, device=3), _CudaTensor(2, device=3))])
    assert lib.args is None


def test_bind_expert_weights_rejects_unhashable_id_as_tapid_error():
    session, lib = _session((3,))
    gate_up, down = _CudaTensor(1, device=3), _CudaTensor(2, device=3)

    with pytest.raises(TapidError, match='layer out of uint32 range'):
        session.bind_expert_weights(0, [ExpertWeightBinding([], 0, gate_up, down)])

    assert lib.args is None
