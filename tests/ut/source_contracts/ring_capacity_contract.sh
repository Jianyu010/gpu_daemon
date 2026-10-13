#!/usr/bin/env bash
set -euo pipefail

root="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel 2>/dev/null || (cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd))"

# Inspect source as data. Never import or execute the PR's Python modules.
# A compiled ABI works for both the ordinary and worker-timeline ring sizes;
# legacy branches must still have an unambiguous, matching literal mirror.
python3 -I - "$root" <<'PY'
import ast
from pathlib import Path
import re
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


def named_assignments(tree, name):
    return [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == name
                    for target in node.targets)]


def without_comments(text):
    return re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.S)


try:
    root = Path(sys.argv[1])
    cpp = without_comments((root / "include/core/shared/buffer_types.cuh").read_text())
    profile = ast.parse((root / "scripts/benchmark/prefill_core_profile.py").read_text())
    capacities = [int(value) for value in re.findall(r"\bN_TRACE\s*=\s*(\d+)\s*;", cpp)]
    require(capacities and min(capacities) > 0, "missing or invalid N_TRACE definition")
    assignments = named_assignments(profile, "ring_capacity")
    require(assignments, "profiler has no ring_capacity assignment")
    dynamic = [node for node in assignments if isinstance(node.value, ast.Attribute)
               and node.value.attr == "trace_capacity"
               and ast.unparse(node.value.value) in ("abi", "session.abi")]
    if not dynamic:
        require(len(assignments) == 1 and isinstance(assignments[0].value, ast.Constant),
                "legacy ring_capacity must be a single literal")
        mirror = assignments[0].value.value
        require(isinstance(mirror, int) and not isinstance(mirror, bool)
                and set(capacities) == {mirror},
                f"legacy mirror {mirror} does not match every N_TRACE definition {capacities}")
        print(f"ring_capacity_contract: OK (legacy mirror {mirror})")
    else:
        require(len(dynamic) == len(assignments), "profiler mixes compiled and hardcoded capacities")
        abi = ast.parse((root / "python/tapid/bench/abi.py").read_text())
        orders = [node for node in abi.body if isinstance(node, ast.Assign)
                  and any(isinstance(target, (ast.Tuple, ast.List))
                          and any(isinstance(item, ast.Name) and item.id == "N_TRACE"
                                  for item in target.elts) for target in node.targets)]
        require(len(orders) == 1, "missing unique N_TRACE ABI index declaration")
        order = orders[0]
        names = [item.id for item in order.targets[0].elts]
        require(isinstance(order.value, ast.Call) and ast.unparse(order.value.func) == "range"
                and len(order.value.args) == 1 and isinstance(order.value.args[0], ast.Constant)
                and order.value.args[0].value == len(names), "invalid ABI index count")
        trace_index = names.index("N_TRACE")
        native = without_comments((root / "src/core/host_side/pyshim.cu").read_text())
        tables = re.findall(r"\bint\s+tapid_abi_sizes\s*\([^)]*\)\s*\{\s*"
                            r"static\s+const\s+uint32_t\s+kValues\[\]\s*=\s*\{(.*?)\};",
                            native, flags=re.S)
        require(len(tables) == 1, "missing unique native ABI table")
        entries = [re.sub(r"\s+", "", entry) for entry in tables[0].split(",") if entry.strip()]
        require(len(entries) == len(names) and entries[trace_index] == "(uint32_t)N_TRACE",
                "native N_TRACE export does not match its Python ABI index")
        classes = [node for node in abi.body if isinstance(node, ast.ClassDef) and node.name == "Abi"]
        accessors = [node for cls in classes for node in cls.body
                     if isinstance(node, ast.FunctionDef) and node.name == "trace_capacity"]
        require(len(accessors) == 1, "missing unique Abi.trace_capacity accessor")
        accessor = accessors[0]
        require(any(ast.unparse(item) == "property" for item in accessor.decorator_list),
                "trace_capacity is not a property")
        values = named_assignments(accessor, "capacity")
        require(len(values) == 1 and ast.unparse(values[0].value) == "int(self.values[N_TRACE])",
                "trace capacity is not read from self.values[N_TRACE]")
        require(any(isinstance(node, ast.Return) and ast.unparse(node.value) == "capacity"
                    for node in ast.walk(accessor)), "accessor does not return compiled capacity")
        guards = {ast.unparse(node.test) for node in accessor.body if isinstance(node, ast.If)
                  and any(isinstance(child, ast.Raise) for child in node.body)}
        require("len(self.values) <= N_TRACE" in guards and "capacity <= 0" in guards,
                "accessor does not reject a stale ABI or invalid capacity")
        require(any(isinstance(node, ast.Call) and ast.unparse(node.func) == "session.read_trace"
                    and len(node.args) >= 2 and ast.unparse(node.args[1]) == "ring_capacity"
                    for node in ast.walk(profile)), "trace read is not bounded by compiled capacity")
        print(f"ring_capacity_contract: OK (compiled ABI index {trace_index}; source sizes {capacities})")
except (OSError, SyntaxError, ValueError, AttributeError, IndexError) as error:
    print(f"ring_capacity_contract: FAIL: {error}", file=sys.stderr)
    sys.exit(1)
PY
