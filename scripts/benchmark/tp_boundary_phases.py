"""Split each SOP boundary into sub-phases from the pipeline trace (one rank's clock).

Chain per step: LastJobEnd(prev) -> ParkPublish(prev) -> Issue -> StampStart -> StampComplete
-> FirstJobStart -> LastJobEnd. Medians in microseconds, by node class.
"""
import json
import statistics as st
import sys

ISSUE, STAMP_START, STAMP_DONE, FIRST, LAST, PARK = 0, 14, 12, 15, 16, 10
KEYS = ["lastjob_to_park", "park_to_issue", "issue_to_stamp", "stamp", "stamp_to_first", "body"]


def steps_of(records, kinds):
    steps, cur = [], None
    for r in sorted(records, key=lambda r: r["clock_ns"]):
        e = r["event"]
        if e == ISSUE:
            cur = {"kind": kinds.get(str(r["node_kind"]), str(r["node_kind"])), ISSUE: r["clock_ns"]}
            steps.append(cur)
        elif cur is not None and e in (STAMP_START, STAMP_DONE, FIRST, LAST, PARK):
            cur.setdefault(e, r["clock_ns"])
    return steps


def main(path, ranks):
    d = json.load(open(path))
    kinds = d.get("node_kind_names", {})
    out = {}
    for w in d["waves"][1:]:
        for rk in ranks:
            steps = steps_of(w["trace"][rk]["records"], kinds)
            for i, s in enumerate(steps):
                o = out.setdefault(s["kind"], {k: [] for k in KEYS})
                prev = steps[i - 1] if i else None
                if prev and PARK in prev:
                    o["park_to_issue"].append(s[ISSUE] - prev[PARK])
                if LAST in s and PARK in s:
                    o["lastjob_to_park"].append(s[PARK] - s[LAST])
                if STAMP_START in s:
                    o["issue_to_stamp"].append(s[STAMP_START] - s[ISSUE])
                if STAMP_START in s and STAMP_DONE in s:
                    o["stamp"].append(s[STAMP_DONE] - s[STAMP_START])
                if STAMP_DONE in s and FIRST in s:
                    o["stamp_to_first"].append(s[FIRST] - s[STAMP_DONE])
                if FIRST in s and LAST in s:
                    o["body"].append(s[LAST] - s[FIRST])
    print("==", path, "ranks", ranks)
    print("%-22s %5s " % ("class", "n") + " ".join("%16s" % k for k in KEYS))
    tot = {k: 0.0 for k in KEYS}
    for cls, o in sorted(out.items()):
        n = len(o["body"])
        med = {k: (st.median(o[k]) / 1e3 if o[k] else float("nan")) for k in KEYS}
        print("%-22s %5d " % (cls, n) + " ".join("%16.1f" % med[k] for k in KEYS))


if __name__ == "__main__":
    main(sys.argv[1], [int(x) for x in sys.argv[2].split(",")])
