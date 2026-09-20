"""DaemonClient — pure-Python client for the tapid IPC service.

No CUDA dependency. Connects to the tapid Unix Domain Socket and submits
tokens / pipelines / config updates, then fetches GPU results.

Example:
    from tapid import DaemonClient, FuncType, StageDirective
    with DaemonClient() as rt:
        print("rtt", rt.ping(), "ms")
        # The daemon ships no default pipeline: install one (or a program)
        # before submitting, or submit() raises "no execution plan installed".
        rt.set_pipeline([StageDirective(FuncType.MatrixSum)])
        rt.submit(request_id=1, data=[1.0] * (15 * 8192),
                  rows=15, cols=8192, expert_hint=1)
        result, rows, cols = rt.fetch(request_id=1, timeout_ms=15000)
"""

from __future__ import annotations

import socket
import struct
import time
from typing import Optional

from . import protocol as P
from .types import ConfigField, StageDirective


class DaemonClient:
    def __init__(self, socket_path: str = "/tmp/tapid.sock"):
        self._path = socket_path
        self._sock: Optional[socket.socket] = None

    # ---- lifecycle ----

    def connect(self) -> "DaemonClient":
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.connect(self._path)
        return self

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None

    def __enter__(self) -> "DaemonClient":
        return self.connect()

    def __exit__(self, *_exc) -> None:
        self.close()

    # ---- public API ----

    def ping(self) -> float:
        """Round-trip latency in milliseconds."""
        t0 = time.monotonic()
        self._send(P.RequestType.Ping, b"")
        status, _ = self._recv()
        if status != P.Status.Pong:
            raise RuntimeError(f"unexpected ping status {status}")
        return (time.monotonic() - t0) * 1000.0

    def submit(self, request_id: int, data, rows: int, cols: int,
               expert_hint: int = 0) -> None:
        """Send a float array tagged with caller-chosen request_id.

        Fire-and-forget: the server acks immediately; retrieve the result later
        via fetch(request_id). Raises RuntimeError ("... no execution plan
        installed ...") if nothing has been installed yet — call set_pipeline()
        first (the daemon has no default pipeline).
        """
        floats = struct.pack(f"={len(data)}f", *data)
        hdr = struct.pack("=QIIII", request_id, rows, cols, expert_hint, len(data))
        self._send(P.RequestType.SubmitToken, hdr + floats)
        self._expect_ok()

    def submit_typed(self, request_id: int, data, rows: int, cols: int,
                     dtype="f32",
                     expert_hint: int = 0) -> None:
        """submit() with an explicit element dtype (issue #71).

        `dtype` takes a name ("f32", "bf16") or a P.DType code. BF16 halves the
        bytes on the wire; the server widens to FP32 at the boundary today,
        because the terminal arenas and the feeder are still FP32 -- activation
        dtype does not reach the device yet.

        Kept separate from submit() rather than adding a keyword: the two use
        different request types, and the untyped one is what every existing
        caller and test speaks.
        """
        self._send(P.RequestType.SubmitTokenTyped,
                   P.pack_submit_typed(request_id, rows, cols, expert_hint, data, dtype))
        self._expect_ok()

    def fetch(self, request_id: int, timeout_ms: int = 5000) -> tuple[list, int, int]:
        """Return the tightly packed payload and its runtime-active shape."""
        payload = struct.pack("=QI", request_id, timeout_ms)
        self._send(P.RequestType.FetchResult, payload)
        status, data = self._recv()
        if status == P.Status.Timeout:
            raise TimeoutError(f"request {request_id} timed out after {timeout_ms} ms")
        if status != P.Status.Ok:
            raise RuntimeError(f"fetch failed: {self._err(data)}")
        rid, rows, cols, n = struct.unpack_from("=QIII", data, 0)
        if rid != request_id or n != rows * cols:
            raise RuntimeError("fetch response has inconsistent identity or shape")
        floats = struct.unpack_from(f"={n}f", data, 20)
        return list(floats), rows, cols

    def update_config(self, field: ConfigField, value: int) -> None:
        self._send(P.RequestType.UpdateConfig, struct.pack("=II", int(field), value))
        self._expect_ok()

    def set_pipeline(self, stages: list) -> None:
        """Install the stage list the daemon runs on submitted batches.

        Required before the first submit(): the daemon starts with an empty
        pipeline and no program, and refuses submits until one is installed.
        """
        self._send(P.RequestType.SetPipeline, P.pack_set_pipeline(stages))
        self._expect_ok()

    def update_directive(self, stage_idx: int, stage: StageDirective) -> None:
        body = struct.pack("=I", stage_idx) + P.pack_stage(stage)
        self._send(P.RequestType.UpdateDirective, body)
        self._expect_ok()

    def shutdown(self) -> None:
        """Ask the service to shut down."""
        self._send(P.RequestType.Shutdown, b"")
        self._expect_ok()

    # ---- frame codec ----

    def _send(self, req_type: int, payload: bytes) -> None:
        assert self._sock is not None, "not connected"
        self._sock.sendall(P.pack_header(req_type, len(payload)) + payload)

    def _recv(self) -> tuple:
        magic, status, plen = P.HDR.unpack(self._recvexact(P.HDR.size))
        if magic != P.MAGIC:
            raise RuntimeError(f"bad magic 0x{magic:08x}")
        payload = self._recvexact(plen) if plen else b""
        return status, payload

    def _recvexact(self, n: int) -> bytes:
        assert self._sock is not None, "not connected"
        buf = bytearray()
        while len(buf) < n:
            chunk = self._sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("server closed connection")
            buf.extend(chunk)
        return bytes(buf)

    def _expect_ok(self) -> None:
        status, payload = self._recv()
        if status != P.Status.Ok:
            raise RuntimeError(f"command failed: {self._err(payload)}")

    @staticmethod
    def _err(payload: bytes) -> str:
        return payload.split(b"\x00", 1)[0].decode(errors="replace") if payload else "(no detail)"
