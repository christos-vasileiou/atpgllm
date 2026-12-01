"""ITC'99 and ISCAS'85 test sets: detection per circuit, kind, size bucket and difficulty for one or more models.

    python runs/itc99_eval/report.py runs/itc99_eval/A [runs/itc99_eval/G ...] [--json out.json]

Rates are over the evaluation rows (one per sampled fault, at most 12 faults per difficulty
level and circuit). "uniform" reweights each row by ``itc99_level_weight`` so the rate stands
for faults drawn uniformly from the circuit, as in the 603-row v5 set. Combinational and
sequential versions share their logic and faults and are always reported apart. ISCAS'85
circuits (purely combinational) form their own group. c17 and c432 also appear in the v5
training set (same module names and port counts), so they are listed but left out of the
ISCAS'85 totals.

"coverage" is the average coverage per netlist: for each netlist the share of its (netlist,
fault) problems detected, each problem counted once and weighted the same, then the mean over
netlists, so every netlist weighs the same however many faults it has.
"""
import collections
import json
import sys
from pathlib import Path

SEEN_IN_TRAINING = {"c17", "c432"}
LEVELS = ("easy", "medium", "hard", "very_hard", "random_never_detects")
BUCKETS = ((300, "<=300 cells (v5 size)"), (3000, "301-3k"), (15000, "3k-15k"), (10 ** 9, ">15k"))


def bucket(cells):
    return next(name for top, name in BUCKETS if cells <= top)


def load(run: Path):
    rows = [json.loads(l) for l in (run / "rows.jsonl").open()]
    out = []
    paths = sorted(run.glob("decoder*.jsonl")) + sorted(run.glob("search*.jsonl"))  # decoder: before 11-20
    for line in (l for path in paths for l in path.open()):
        d = json.loads(line)
        r = rows[d["row"]]
        a = d.get("attempts") or []
        suite = "iscas85" if r["module_name"].startswith("c") else "itc99"
        out.append({"circuit": r["module_name"], "fault": str(r["fault"]).strip(), "suite": suite, "kind": d["kind"], "difficulty": r.get("difficulty"),
                    "weight": float(r.get("itc99_level_weight") or 1.0), "rejected": bool(d.get("rejected")),
                    "w1": bool(a[:1] and a[0]), "w3": any(a[:3]), "w8": any(a[:8]), "w16": any(a[:16]),
                    "cells": len([1 for l in r["netlist"].splitlines() if "_ASAP7_75t_R " in l])})
    return out


def rate(rows, key, weighted=False):
    rows = [r for r in rows if not r["rejected"]]
    if not rows:
        return None
    if weighted:
        w = sum(r["weight"] for r in rows)
        return 100 * sum(r["weight"] * r[key] for r in rows) / w
    return 100 * sum(r[key] for r in rows) / len(rows)


def coverage(rows, key):
    """Average coverage per netlist in percent (see the module docstring)."""
    first = {}
    for r in rows:
        if not r["rejected"]:
            first.setdefault((r["circuit"], r["fault"]), r)
    per = collections.defaultdict(list)
    for (circuit, _), r in first.items():
        per[circuit].append(float(r[key]))
    if not per:
        return None
    return 100 * sum(sum(v) / len(v) for v in per.values()) / len(per)


def main():
    argv = sys.argv[1:]
    out_json = None
    if "--json" in argv:
        i = argv.index("--json")
        out_json = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    runs = {Path(a).name: load(Path(a)) for a in argv}
    report = {}
    for name, rows in runs.items():
        rep = report[name] = {"rejected": sum(r["rejected"] for r in rows), "rows": len(rows)}
        for kind in ("combinational", "sequential", "iscas85"):
            if kind == "iscas85":
                k = [r for r in rows if r["suite"] == "iscas85" and r["circuit"] not in SEEN_IN_TRAINING]
                seen = [r for r in rows if r["suite"] == "iscas85" and r["circuit"] in SEEN_IN_TRAINING]
            else:
                k = [r for r in rows if r["suite"] == "itc99" and r["kind"] == kind]
                seen = []
            if not k:
                continue
            rep[kind] = {"first": rate(k, "w1"), "within_16": rate(k, "w16"), "first_uniform": rate(k, "w1", True),
                         "coverage_first": coverage(k, "w1"), "coverage_within_16": coverage(k, "w16"),
                         "netlists": len({r["circuit"] for r in k}),
                         "by_bucket": {}, "by_level": {}, "by_circuit": {}}
            for _, b in BUCKETS:
                sub = [r for r in k if bucket(r["cells"]) == b]
                if sub:
                    rep[kind]["by_bucket"][b] = {"n": len(sub), "first": rate(sub, "w1"), "first_uniform": rate(sub, "w1", True),
                                                 "within_16": rate(sub, "w16"), "coverage_first": coverage(sub, "w1"),
                                                 "coverage_within_16": coverage(sub, "w16")}
            for lv in LEVELS:
                sub = [r for r in k if r["difficulty"] == lv]
                if sub:
                    rep[kind]["by_level"][lv] = {"n": len(sub), "first": rate(sub, "w1"), "within_16": rate(sub, "w16")}
            for c in sorted({r["circuit"] for r in k + seen}, key=lambda c: int(c.lstrip("bc"))):
                sub = [r for r in k + seen if r["circuit"] == c]
                rep[kind]["by_circuit"][c] = {"n": len(sub), "cells": sub[0]["cells"], "first": rate(sub, "w1"),
                                              "first_uniform": rate(sub, "w1", True), "within_16": rate(sub, "w16")}
    fmt = lambda v: "  -  " if v is None else f"{v:5.1f}"
    for name, rep in report.items():
        print(f"== {name}  rows {rep['rows']}  rejected {rep['rejected']}")
        for kind in ("combinational", "sequential", "iscas85"):
            if kind not in rep:
                continue
            r = rep[kind]
            label = {"combinational": "ITC'99 comb", "sequential": "ITC'99 seq", "iscas85": "ISCAS'85"}[kind]
            print(f"  {label:13s} first {fmt(r['first'])}  uniform {fmt(r['first_uniform'])}  within 16 {fmt(r['within_16'])}"
                  f"  coverage per netlist ({r['netlists']}) first {fmt(r['coverage_first'])} within 16 {fmt(r['coverage_within_16'])}")
            for b, v in r["by_bucket"].items():
                print(f"    {b:24s} n={v['n']:4d} first {fmt(v['first'])} uniform {fmt(v['first_uniform'])} within 16 {fmt(v['within_16'])}"
                      f"  coverage {fmt(v['coverage_first'])} / {fmt(v['coverage_within_16'])}")
            print("    " + "  ".join(f"{lv}: {fmt(v['first'])} (n={v['n']})" for lv, v in r["by_level"].items()))
            print("    " + "  ".join(f"{c}{'*' if c in SEEN_IN_TRAINING else ''}:{fmt(v['first_uniform'])}"
                                     for c, v in r["by_circuit"].items()))
    if out_json:
        Path(out_json).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
