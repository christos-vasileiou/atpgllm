"""Average coverage per netlist on all 34,266 held-out v5 problems (295 netlists), every model.

    PYTHONPATH=$PWD python runs/full_v5/summary.py [--json runs/full_v5/summary.json]

Per model: coverage per netlist (share of a netlist's faults detected within k attempts, then the
mean over netlists) and the plain rate over problems, for all netlists and by kind. Rejected rows
(no hint for the problem) are left out of both.
"""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("compare_search", ROOT / "scripts" / "eval" / "compare_search.py")
cd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cd)

F = ROOT / "runs" / "full_v5"
ORDER = ["A", "AAB", "A2", "A2AB", "ALOCAL", "R3S", "G30K", "GAB", "G", "G12", "G18", "SW128", "SW256", "SW64", "SW32",
         "SW256_at128", "SW256_at64", "SW256_at32", "S", "SAB"]
K = (1, 3, 8, 16)


def main():
    netlist_of = cd.netlists_by_row(str(F / "rows" / "rows.jsonl"))
    out = {}
    for m in ORDER:
        if not list((F / m).glob("decoder*.jsonl")) + list((F / m).glob("search*.jsonl")):
            continue
        rows = cd.load_search(str(F / m))
        rep = {"problems": len(rows)}
        for kind in (None, "combinational", "sequential"):
            ids = {i for i, r in rows.items() if kind is None or r.get("kind") == kind}
            name = kind or "all"
            rep[name] = {"netlists": len(set(netlist_of[i] for i in ids)), "problems": len(ids)}
            for k in K:
                rep[name][f"coverage_{k}"] = 100 * cd.netlist_coverage(rows, ids, k, netlist_of)
                rep[name][f"rate_{k}"] = 100 * sum(cd.detected_within(rows[i], k) for i in ids) / len(ids)
        out[m] = rep
    print(f"{'model':12s} {'problems':>8s} | coverage per netlist, all: k=1   k=3   k=8  k=16 | comb k=1 | seq k=1 | rate over problems k=1 k=16")
    for m, r in out.items():
        a = r["all"]
        print(f"{m:12s} {r['problems']:8d} | {a['netlists']:3d} netlists        "
              + " ".join(f"{a[f'coverage_{k}']:5.1f}" for k in K)
              + f" | {r['combinational']['coverage_1']:5.1f}    | {r['sequential']['coverage_1']:5.1f}   | {a['rate_1']:5.1f} {a['rate_16']:5.1f}")
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
