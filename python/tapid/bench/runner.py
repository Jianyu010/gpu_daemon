"""Runner — discover cases, run them through one Session, report.

    python -m tapid.bench --list
    python -m tapid.bench --gpus 1,2,5
    python -m tapid.bench --gpus 1,2,5 example

Or, the way you actually run it:  ./scripts/pdev.sh [case]

Exit code is 0 iff every selected case passed, so the shell wrapper can forward
it without inspecting output.
"""

from __future__ import annotations

import argparse
import importlib
import pkgutil
import sys
import time

from .abi import Abi, EXPERT_DIM_0, MAX_DEVICES, N_TOKEN_BUFFER, TapidError
from .case import Case, compare
from .pipeline import Pipeline
from .session import Session

_CASE_PACKAGE = "tapid.bench.cases"


def discover(abi: Abi) -> "list[Case]":
    """Every Case exported by a module under tapid/bench/cases/.

    A module contributes by defining build(abi) -> list[Case]. Dropping a file in
    is the whole registration step -- no table to edit, mirroring how a SOP TU
    lands in tests/qwen27b_sops/ by wildcard.
    """
    pkg = importlib.import_module(_CASE_PACKAGE)
    cases: "list[Case]" = []
    for info in pkgutil.iter_modules(pkg.__path__):
        if info.name.startswith("_"):
            continue
        mod = importlib.import_module(f"{_CASE_PACKAGE}.{info.name}")
        build = getattr(mod, "build", None)
        if build is None:
            continue
        cases.extend(build(abi))
    names = [c.name for c in cases]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        raise TapidError(f"duplicate case names across cases/: {sorted(dupes)}")
    return cases


def run_case(session: Session, case: Case, abi: Abi) -> "tuple[bool, str]":
    """Run one case in an ALREADY-SET-UP, ALREADY-LAUNCHED session.

    setup() deliberately does NOT run here — see open_session_for(), which runs it
    before LaunchAll.
    """
    try:
        pipeline = Pipeline(case.nodes, abi)
    except TapidError as e:
        return False, str(e)

    try:
        session.set_program(pipeline.payload())
    except TapidError as e:
        return False, str(e)

    # make_input fills the rows x cols PREFIX; what gets submitted is always the
    # full terminal block, zero-padded. Same as sop_gate_test, which allocates
    # `std::vector<float> in(kNElems, 0.0f)` and lets make_input write into it.
    # Getting this wrong is invisible for a case whose rows*cols happens to equal
    # the block (15x8192 does), and a short submit for every other case.
    n_block = abi[N_TOKEN_BUFFER] * abi[EXPERT_DIM_0]
    prefix = list(case.make_input(case))
    if len(prefix) > n_block:
        return False, (f"make_input produced {len(prefix)} elements, more than the "
                       f"terminal block holds ({n_block})")
    data = prefix + [0.0] * (n_block - len(prefix))

    request_id = run_case.next_id
    run_case.next_id += 1

    session.submit(request_id, data, case.expert_hint, case.n_rows_submit)
    try:
        got = session.fetch(request_id)
    except TapidError as e:
        return False, str(e)

    result = compare(case, got, list(case.expect(case, data)))
    if result.detail:
        return False, result.detail
    if not result.ok:
        return False, (f"row {result.worst_index // case.cols} "
                       f"col {result.worst_index % case.cols} "
                       f"got {result.got:f} want {result.want:f}; "
                       f"max|err| = {result.max_err:.3e} > tol {case.tol:.3e}")
    return True, f"oracle max|err| = {result.max_err:.3e} over {case.rows}x{case.cols}"


run_case.next_id = 0x7000_0000


def open_session_for(case: Case, gpus, abi: Abi, synthetic: bool):
    """Open a session, run the case's weight staging, THEN launch.

    The ordering is not stylistic. omni_entry is a PERSISTENT grid: once it is
    resident it occupies the device and never yields, so a CUDA kernel launched
    afterwards is never scheduled. `torch.zeros(..., device='cuda')` is a fill
    KERNEL, so staging weights with torch after LaunchAll hangs forever -- no
    error, no timeout from the engine, just a wedged process.

    sop_gate_test stages after launch and is fine only because its poke is a
    cudaMemcpy: a copy-engine DMA proceeds alongside a resident kernel, a kernel
    does not. Any staging that runs torch ops has to happen here, before launch,
    which is also the first of the two safe windows BindExpertPool documents.

    Consequence: one session per case. Each costs ~20s of pool allocation, which
    is the price of letting a case own its weights.
    """
    session = Session(gpus, synthetic_experts=synthetic, abi=abi)
    try:
        if case.setup is not None and case.setup(session) is False:
            session.close()
            return None
        session.launch()
        # LaunchAll returns once the kernels are submitted; the daemons need a
        # moment to reach their first poll. sop_gate_test sleeps 300ms here too.
        time.sleep(0.3)
        return session
    except Exception:
        session.close()
        raise


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tapid.bench")
    ap.add_argument("cases", nargs="*", help="case names; default all")
    ap.add_argument("--gpus", default="0",
                    help="comma-separated PHYSICAL gpu ids, e.g. 1,2,5")
    ap.add_argument("--list", action="store_true", help="show wired cases and exit")
    ap.add_argument("--registry", action="store_true",
                    help="show every registration in the .so and exit")
    ap.add_argument("--no-synthetic", action="store_true",
                    help="boot with an UNBOUND expert pool; a case must bind real weights")
    args = ap.parse_args(argv)

    abi = Abi()

    if args.registry:
        for plane, rid, name in abi.registry():
            print(f"{plane:<14} {rid:>4}  {name}")
        return 0

    all_cases = discover(abi)
    if args.list:
        for c in all_cases:
            ported = f"  [ports sop_gate_test '{c.ports_from}']" if c.ports_from else ""
            print(f"{c.name:<12} {c.blurb}{ported}")
        return 0

    selected = [c for c in all_cases if not args.cases or c.name in args.cases]
    if not selected:
        print(f"NO CASES SELECTED — run --list to see the wired names.", file=sys.stderr)
        return 2

    gpus = [int(g) for g in args.gpus.split(",") if g.strip()]
    if not gpus or len(gpus) > abi[MAX_DEVICES]:
        print(f"--gpus needs 1..{abi[MAX_DEVICES]} ids, got {gpus}", file=sys.stderr)
        return 2

    print(f"=== tapid.bench — python pipeline scaffold ===")
    print(f"    lib   {abi.path}")
    print(f"    gpus  {gpus}")

    n_pass = n_fail = 0
    t0 = time.monotonic()
    for c in selected:
        session = open_session_for(c, gpus, abi, not args.no_synthetic)
        if session is None:
            ok, detail = False, "setup failed — weights not staged, the oracle would be meaningless"
        else:
            try:
                ok, detail = run_case(session, c, abi)
            finally:
                session.close()
        print(f"  [{'PASS' if ok else 'FAIL'}] {c.name:<12} {c.blurb}")
        print(f"    {detail}")
        if ok:
            n_pass += 1
        else:
            n_fail += 1
            if c.ports_from:
                print(f"    (ported from sop_gate_test '{c.ports_from}' — "
                      f"compare with ./scripts/sdev.sh {c.ports_from})")

    print(f"\n{'ALL PASS' if n_fail == 0 else 'FAILED'}  "
          f"{n_pass} passed, {n_fail} failed  ({time.monotonic() - t0:.1f}s)")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
