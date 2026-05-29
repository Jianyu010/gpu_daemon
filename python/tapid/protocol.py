"""Wire framing + struct packing for the tapid Unix Domain Socket protocol.

Byte-identical to include/ipc_protocol.h and the buffer_types.cuh payload
structs. Native byte order ("="), localhost IPC only.
"""

from __future__ import annotations

import struct

from .types import (
    DirectiveType,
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


class Status:
    Ok = 0x00
    Timeout = 0x01
    Error = 0x02
    Pong = 0x03


def pack_header(type_or_status: int, payload_len: int) -> bytes:
    return HDR.pack(MAGIC, type_or_status, payload_len)


def pack_stage(s: StageDirective) -> bytes:
    p = tuple(s.params) + (0, 0, 0, 0)  # pad/truncate to 4 u32
    return STAGE.pack(int(s.func), int(s.directive), int(s.dep), 0,
                      p[0], p[1], p[2], p[3])


def unpack_stage(b: bytes) -> StageDirective:
    func, directive, dep, _reserved, *params = STAGE.unpack(b)
    return StageDirective(FuncType(func), DirectiveType(directive),
                          StageDependency(dep), tuple(params))


def pack_set_pipeline(stages: list[StageDirective]) -> bytes:
    if len(stages) > MAX_PIPELINE_STAGES:
        raise ValueError(f"too many stages: {len(stages)} > {MAX_PIPELINE_STAGES}")
    body = struct.pack("=I", len(stages))
    for s in stages:
        body += pack_stage(s)
    body += b"\x00" * (STAGE_SIZE * (MAX_PIPELINE_STAGES - len(stages)))
    assert len(body) == SET_PIPELINE_SIZE
    return body
