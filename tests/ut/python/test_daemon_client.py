"""Live client test — requires a running tapid service.

Start the service first:
    ./build/tapid start <gpu0> <gpu1> <gpu2> --socket /tmp/tapid.sock

Then:
    TAPID_SOCKET=/tmp/tapid.sock python3 tests/ut/python/test_daemon_client.py

Exits 0 on success, 1 on failure. Skips (exit 0) if no service is reachable.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "python"))

from tapid import ConfigField, DaemonClient, FuncType, StageDirective  # noqa: E402

SOCKET = os.environ.get("TAPID_SOCKET", "/tmp/tapid.sock")
# EXPERT_DIM_0 = 8192 in config.cuh; this live test uses 15 active rows.
EXPERT_DIM_0 = int(os.environ.get("TAPID_EXPERT_DIM_0", "8192"))


def main() -> int:
    try:
        client = DaemonClient(SOCKET).connect()
    except (FileNotFoundError, ConnectionError, OSError) as e:
        print(f"SKIP: no tapid service at {SOCKET} ({e})")
        return 0

    ok = True
    with client:
        rtt = client.ping()
        print(f"PASS ping: {rtt:.3f} ms")

        # Config round-trip.
        client.update_config(ConfigField.NanosleepPollDelayNs, 128)
        client.update_config(ConfigField.NanosleepPollDelayNs, 100)  # restore-ish
        print("PASS update_config round-trip")

        # The daemon ships no default pipeline and refuses submits until one is
        # installed: one MatrixSum stage (out = in + expert matrix).
        client.set_pipeline([StageDirective(FuncType.MatrixSum)])
        print("PASS set_pipeline(MatrixSum)")

        # Submit + fetch a full token batch (expert 1), matching the C++ E2E shape.
        rows = 15
        cols = EXPERT_DIM_0
        n = rows * cols
        req_id = 0x49500002
        print(f"submitting {n} floats (this is ~{n*4/1e6:.0f} MB)...")
        client.submit(request_id=req_id, data=[1.0] * n,
                      rows=rows, cols=cols, expert_hint=1)
        try:
            result, out_rows, out_cols = client.fetch(req_id, timeout_ms=15000)
            if (out_rows, out_cols) != (rows, cols):
                raise RuntimeError(
                    f"shape changed unexpectedly: {(out_rows, out_cols)}")
            print(f"PASS submit+fetch: got {len(result)} floats, first={result[0]:.3f}")
        except TimeoutError as e:
            print(f"FAIL submit+fetch: {e}")
            ok = False

    print("\nALL PASS" if ok else "\nFAILURES PRESENT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
