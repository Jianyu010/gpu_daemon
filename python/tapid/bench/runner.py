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
import importlib.util
import pkgutil
import sys
import time
from pathlib import Path

from .abi import Abi, DTYPE_BF16, DTYPE_F32, MAX_DEVICES, TapidError
from .case import Case, compare
from .pipeline import Pipeline
from .session import Session

# The pipeline cases are test-owned content (they may -- and do -- import
# models.* for weight roles), so they cannot live as an SDK subpackage
# reachable by dotted name (tapid.bench.cases.*) without pulling model code
# into python/tapid/. Instead they are a plain directory,
# tests/st/models/pipeline_cases/ by default, that load_cases_package() loads
# under the fixed package name below via its own path -- the caller decides
# WHERE that directory is (--cases-dir on the CLI); the SDK only knows how to
# load one once it is told where to find it.
_PIPELINE_CASES_PACKAGE = "pipeline_cases"

# python/tapid/bench/runner.py -> python/tapid/bench -> python/tapid ->
# python -> <repo root>.
_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CASES_DIR = _REPO_ROOT / "tests" / "st" / "models" / "pipeline_cases"


def load_cases_package(cases_dir) -> "object":
    """Load `cases_dir` as the `pipeline_cases` package and register it in
    sys.modules, so `import pipeline_cases.fa` (or `from pipeline_cases import
    fa`) works afterward from anywhere in the process -- exactly like any
    normally-importable package, except this one's location is a runtime
    argument instead of a fixed spot on sys.path.

    Idempotent: calling this again with the SAME directory reuses the already
    -loaded package instead of re-executing its modules. Calling it with a
    DIFFERENT directory is an error -- `pipeline_cases` is one name in
    sys.modules, so two different directories cannot both hold it at once in
    the same process.
    """
    cases_dir = Path(cases_dir).resolve()
    existing = sys.modules.get(_PIPELINE_CASES_PACKAGE)
    if existing is not None:
        existing_dir = Path(existing.__file__).resolve().parent
        if existing_dir == cases_dir:
            return existing
        raise TapidError(
            f"{_PIPELINE_CASES_PACKAGE!r} is already loaded from {existing_dir}; "
            f"cannot also load it from {cases_dir} in the same process"
        )
    init_file = cases_dir / "__init__.py"
    if not init_file.is_file():
        raise TapidError(
            f"no {_PIPELINE_CASES_PACKAGE!r} package at {cases_dir} "
            f"(missing __init__.py)"
        )
    spec = importlib.util.spec_from_file_location(
        _PIPELINE_CASES_PACKAGE, init_file, submodule_search_locations=[str(cases_dir)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[_PIPELINE_CASES_PACKAGE] = module
    spec.loader.exec_module(module)
    return module


def discover(abi: Abi, cases_dir=DEFAULT_CASES_DIR) -> "list[Case]":
    """Every Case exported by a module under `cases_dir` (default
    tests/st/models/pipeline_cases/, loaded as the `pipeline_cases` package --
    see load_cases_package()).

    A module contributes by defining build(abi) -> list[Case]. Dropping a file in
    is the whole registration step -- no table to edit, mirroring how a SOP TU
    lands in models/sop/qwen3_6_27b_dense/ by wildcard.
    """
    pkg = load_cases_package(cases_dir)
    cases: "list[Case]" = []
    for info in pkgutil.iter_modules(pkg.__path__):
        if info.name.startswith("_"):
            continue
        mod = importlib.import_module(f"{_PIPELINE_CASES_PACKAGE}.{info.name}")
        build = getattr(mod, "build", None)
        if build is None:
            continue
        cases.extend(build(abi))
    names = [c.name for c in cases]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        raise TapidError(f"duplicate case names across cases/: {sorted(dupes)}")
    return cases


def run_case(session: Session, case: Case, abi: Abi,
             activation_dtype: int | None = None) -> "tuple[bool, str]":
    """Run one case in an ALREADY-SET-UP, ALREADY-LAUNCHED session.

    setup() deliberately does NOT run here — see open_session_for(), which runs it
    before LaunchAll.
    """
    try:
        storage_dtype = (case.activation_dtype if activation_dtype is None
                         else activation_dtype)
        pipeline = Pipeline(case.nodes, abi, storage_dtype)
    except TapidError as e:
        return False, str(e)

    try:
        session.set_program(pipeline.payload())
    except TapidError as e:
        return False, str(e)

    data = list(case.make_input(case))
    n_active = case.rows * case.cols
    if len(data) != n_active:
        return False, (f"make_input produced {len(data)} elements, but the active "
                       f"{case.rows}x{case.cols} rectangle holds {n_active}")

    request_id = run_case.next_id
    run_case.next_id += 1

    submitted = data
    if storage_dtype == DTYPE_BF16:
        import numpy as np

        f32 = np.asarray(data, dtype=np.float32)
        bits = f32.view(np.uint32)
        # Round-to-nearest-even before keeping the high BF16 word.
        rounded = bits + np.uint32(0x7FFF) + ((bits >> 16) & np.uint32(1))
        submitted = (rounded >> 16).astype(np.uint16)
        oracle_input = (submitted.astype(np.uint32) << 16).view(np.float32).tolist()
    elif storage_dtype == DTYPE_F32:
        oracle_input = data
    else:
        return False, f"unsupported activation dtype {storage_dtype}"

    session.submit(request_id, submitted, case.rows, case.cols,
                   case.expert_hint, dtype=storage_dtype)
    try:
        got, got_rows, got_cols = session.fetch(request_id, n_active)
    except TapidError as e:
        return False, str(e)
    if (got_rows, got_cols) != (case.rows, case.cols):
        return False, (f"result shape {got_rows}x{got_cols}, "
                       f"expected {case.rows}x{case.cols}")

    result = compare(case, got, list(case.expect(case, oracle_input)))
    effective_tol = max(case.tol, 5e-2) if storage_dtype == DTYPE_BF16 else case.tol
    if storage_dtype == DTYPE_BF16 and result.max_err <= effective_tol:
        result.ok = True
    if result.detail:
        return False, result.detail
    if not result.ok:
        return False, (f"row {result.worst_index // case.cols} "
                       f"col {result.worst_index % case.cols} "
                       f"got {result.got:f} want {result.want:f}; "
                       f"max|err| = {result.max_err:.3e} > tol {effective_tol:.3e}")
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
    ap.add_argument("--dtype", choices=("case", "f32", "bf16"), default="case",
                    help="activation storage; default uses each Case declaration")
    ap.add_argument("--cases-dir", type=Path, default=DEFAULT_CASES_DIR,
                    help="directory of pipeline-case modules, loaded as the "
                         "pipeline_cases package (default: "
                         "tests/st/models/pipeline_cases under the repo root)")
    args = ap.parse_args(argv)

    abi = Abi()

    if args.registry:
        for plane, rid, name in abi.registry():
            print(f"{plane:<14} {rid:>4}  {name}")
        return 0

    all_cases = discover(abi, args.cases_dir)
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
    dtype_override = {"case": None, "f32": DTYPE_F32,
                      "bf16": DTYPE_BF16}[args.dtype]
    print(f"    dtype {args.dtype}")

    n_pass = n_fail = 0
    t0 = time.monotonic()
    for c in selected:
        session = open_session_for(c, gpus, abi, not args.no_synthetic)
        if session is None:
            ok, detail = False, "setup failed — weights not staged, the oracle would be meaningless"
        else:
            try:
                ok, detail = run_case(session, c, abi, dtype_override)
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
