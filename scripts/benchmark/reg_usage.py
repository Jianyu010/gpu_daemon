#!/usr/bin/env python3
"""Per-function register / stack table from `cuobjdump -res-usage` of one or more
TAPID libraries (worker-size W1, docs/results/2026-09-29-worker-size.md).

    python3 scripts/benchmark/reg_usage.py --lib cap255=build/libtapid_py.so \
        --lib cap128=/other/build/libtapid_py.so [--filter Body] [--min-reg 0]

Every function reachable by indirect call under -rdc keeps its own register
allocation, so this table is what the per-thread cap has to accommodate.
Needs `cuobjdump` and `c++filt` on PATH.
"""
import argparse
import re
import subprocess
from collections import OrderedDict

FUNC = re.compile(r"Function (\S+):")
RES = re.compile(r"REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)")


def demangle(names):
    out = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True,
                         text=True, check=True).stdout.splitlines()
    return out


def short(name):
    name = re.sub(r"_INTERNAL_[0-9a-f_]+[A-Za-z0-9_]*?_cu_[0-9a-f]+::", "", name)
    name = name.replace("(anonymous namespace)::", "")
    return name.split("(")[0]


def usage(lib):
    txt = subprocess.run(["cuobjdump", "-res-usage", lib], capture_output=True,
                         text=True, check=True).stdout
    names, res = [], []
    cur = None
    for line in txt.splitlines():
        m = FUNC.search(line)
        if m:
            cur = m.group(1)
        r = RES.search(line)
        if r and cur is not None:
            names.append(cur)
            res.append(tuple(int(x) for x in r.groups()))
            cur = None
    table = OrderedDict()
    for n, r in zip(demangle(names), res):
        table[short(n)] = r
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", action="append", required=True, help="label=path")
    ap.add_argument("--filter", default="")
    ap.add_argument("--min-reg", type=int, default=0)
    a = ap.parse_args()
    libs = [x.split("=", 1) for x in a.lib]
    tabs = [(lab, usage(p)) for lab, p in libs]
    names = [n for n in tabs[0][1] if a.filter in n]
    names = [n for n in names if tabs[0][1][n][0] >= a.min_reg]
    names.sort(key=lambda n: -tabs[0][1][n][0])
    hdr = "| function | " + " | ".join(f"{lab} REG / STACK" for lab, _ in tabs) + " |"
    print(hdr)
    print("|---|" + "---:|" * len(tabs))
    for n in names:
        cells = []
        for _, t in tabs:
            r = t.get(n)
            cells.append("—" if r is None else f"{r[0]} / {r[1]}")
        print(f"| `{n}` | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
