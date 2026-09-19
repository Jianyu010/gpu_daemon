"""Wire framing + struct packing for the tapid Unix Domain Socket protocol.

Byte-identical to include/core/shared/ipc_protocol.h and the buffer_types.cuh payload
structs. Native byte order ("="), localhost IPC only.
"""

from __future__ import annotations

import struct

from .types import (
    StageShape,
    FuncType,
    StageDependency,
    StageDirective,
)

MAGIC = 0x54415049  # "TAPI"
MAX_PIPELINE_STAGES = 16

# 12-byte header: magic u32, type/status u8, 3 pad bytes, payload_len u32.
HDR = struct.Struct("=IB3xI")
assert HDR.size == 12, "header must be 12 bytes"

# StageDirective: func u8, directive u8, dep u8, reserved u8, params 4× u32 = 20 bytes.
STAGE = struct.Struct("=BBBB4I")
STAGE_SIZE = STAGE.size
assert STAGE_SIZE == 20, "StageDirective must be 20 bytes to match C++ ABI"

# SetPipelinePayload is fixed-size: n_stages u32 + StageDirective[16] = 324 bytes.
SET_PIPELINE_SIZE = 4 + MAX_PIPELINE_STAGES * STAGE_SIZE
assert SET_PIPELINE_SIZE == 324


class RequestType:
    SubmitToken = 0x01
    SetPipeline = 0x02
    UpdateDirective = 0x03
    UpdateConfig = 0x04
    FetchResult = 0x05
    Ping = 0x06
    Shutdown = 0x07
    SetProgram = 0x08
    SubmitTokenTyped = 0x09


class Status:
    # A refused submit (bad runtime shape, or no execution plan installed yet —
    # the daemon has no default pipeline) is Error + a message; nothing is queued.
    Ok = 0x00
    Timeout = 0x01
    Error = 0x02
    Pong = 0x03


def pack_header(type_or_status: int, payload_len: int) -> bytes:
    return HDR.pack(MAGIC, type_or_status, payload_len)


def pack_stage(s: StageDirective) -> bytes:
    p = tuple(s.params) + (0, 0, 0, 0)  # pad/truncate to 4 u32
    return STAGE.pack(int(s.func), int(s.shape), int(s.dep),
                      dtype_code(getattr(s, "dtype", 0)),
                      p[0], p[1], p[2], p[3])


def unpack_stage(b: bytes) -> StageDirective:
    func, shape, dep, dtype, *params = STAGE.unpack(b)
    return StageDirective(FuncType(func), StageShape(shape),
                          StageDependency(dep), tuple(params), dtype)


def pack_set_pipeline(stages: list[StageDirective]) -> bytes:
    if len(stages) > MAX_PIPELINE_STAGES:
        raise ValueError(f"too many stages: {len(stages)} > {MAX_PIPELINE_STAGES}")
    body = struct.pack("=I", len(stages))
    for s in stages:
        body += pack_stage(s)
    body += b"\x00" * (STAGE_SIZE * (MAX_PIPELINE_STAGES - len(stages)))
    assert len(body) == SET_PIPELINE_SIZE
    return body


# ---------------------------------------------------------------------------
# Element dtypes (issue #71). Codes match `enum class DType` in buffer_types.cuh.
# ---------------------------------------------------------------------------
class DType:
    F32 = 0
    F16 = 1
    BF16 = 2
    F8E4M3 = 3
    F8E5M2 = 4
    I32 = 5
    U8 = 6


_DTYPE_BYTES = {DType.F32: 4, DType.F16: 2, DType.BF16: 2,
                DType.F8E4M3: 1, DType.F8E5M2: 1, DType.I32: 4, DType.U8: 1}
_DTYPE_NAMES = {"f32": DType.F32, "float32": DType.F32,
                "bf16": DType.BF16, "bfloat16": DType.BF16}


def dtype_code(dtype) -> int:
    """Accept a DType code or a name like 'bf16'."""
    if isinstance(dtype, str):
        try:
            return _DTYPE_NAMES[dtype.lower()]
        except KeyError:
            raise ValueError(f"unsupported dtype name: {dtype!r}") from None
    if dtype not in _DTYPE_BYTES:
        raise ValueError(f"unsupported dtype code: {dtype!r}")
    return dtype


def dtype_bytes(code: int) -> int:
    return _DTYPE_BYTES[code]


def f32_to_bf16_bits(f: float) -> int:
    """float32 -> bfloat16 bits, round-to-nearest-even.

    Written out rather than pulled from numpy/ml_dtypes: numpy has no native
    bfloat16, and a client that needs an extra wheel to submit a tensor is a
    client that will silently fall back to f32. Truncating instead of rounding
    here would bias every value toward zero and show up as a systematic error in
    a kernel comparison, which is exactly the bug this format exists to test for.
    """
    x = struct.unpack("=I", struct.pack("=f", f))[0]
    if (x & 0x7FFFFFFF) > 0x7F800000:          # NaN: keep it quiet, keep it NaN
        return ((x >> 16) | 0x0040) & 0xFFFF
    bias = 0x7FFF + ((x >> 16) & 1)
    return ((x + bias) >> 16) & 0xFFFF


def bf16_bits_to_f32(bits: int) -> float:
    return struct.unpack("=f", struct.pack("=I", (bits & 0xFFFF) << 16))[0]


def pack_elements(data, code: int) -> bytes:
    """Serialise a float sequence into the wire format for `code`."""
    if code == DType.F32:
        return struct.pack(f"={len(data)}f", *data)
    if code == DType.BF16:
        return struct.pack(f"={len(data)}H", *(f32_to_bf16_bits(float(v)) for v in data))
    raise ValueError(f"no packer for dtype code {code}")


def pack_submit_typed(request_id: int, rows: int, cols: int,
                      expert_hint: int, data, dtype) -> bytes:
    """SUBMIT_TOKEN_TYPED payload: explicit shape + typed element bytes."""
    code = dtype_code(dtype)
    esz = dtype_bytes(code)
    body = pack_elements(data, code)
    if len(body) != len(data) * esz:
        raise AssertionError("packed length disagrees with element_size")
    return struct.pack("=QIIIIII", request_id, rows, cols, expert_hint,
                       len(data), code, esz) + body
