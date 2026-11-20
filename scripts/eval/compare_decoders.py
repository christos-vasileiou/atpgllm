"""Paired comparison of two graph decoder runs on the same evaluation rows.

Each run directory holds the ``decoder*.jsonl`` rows that
``hint_arms_eval.py decoder`` writes (one per evaluation row: circuit, kind
and one detection flag per attempt). Rows pair by their ``row`` index, so both
runs must use the same ``rows.jsonl``. For each attempt budget k the script
gives detection within k attempts for both runs and the arm minus base
difference, with a 95% bootstrap interval that resamples circuits.

It also gives the average coverage per netlist (``coverage_within_k``): for
each netlist, the share of its (netlist, fault) problems detected within k,
each problem counted once, then the mean over netlists. Every netlist weighs
the same however many faults it has. On the v5 set every netlist has three
faults, so the two numbers agree there.

    PYTHONPATH=$PWD python scripts/eval/compare_decoders.py --base runs/sweep_eval/G \\
        --arm runs/sweep_eval/A --rows runs/sweep_eval/G/rows.jsonl \\
        --per-problem runs/sweep_eval/reach_A_v5_problems.jsonl --attempts 1 3 8 16 --out cmp.json

``--per-problem`` (from ``reach_by_hops.py``) adds the split by the farthest
care input: within 6 hops or beyond.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import random
from typing import Callable, Dict, Iterable, List, Optional, Set


def load_decoder(directory: str) -> Dict[int, dict]:
    rows: Dict[int, dict] = {}
    for path in sorted(glob.glob(os.path.join(directory, "decoder*.jsonl"))):
        for line in open(path):
            r = json.loads(line)
            if not r.get("rejected") and "attempts" in r:
                rows[int(r["row"])] = r
    return rows


def detected_within(row: dict, k: int) -> bool:
    return any(row["attempts"][:k])


def paired(base: Dict[int, dict], arm: Dict[int, dict], keep: Set[int], k: int,
           resamples: int = 1000, seed: int = 0) -> dict:
    """Detection within ``k`` for both runs on the rows in ``keep`` and their
    difference, with a 95% interval from resampling circuits."""
    ids = sorted(i for i in keep if i in base and i in arm)
    if not ids:
        return {"n": 0}
    by_circuit: Dict[str, List[float]] = collections.defaultdict(list)
    b_hits = a_hits = 0
    for i in ids:
        b, a = detected_within(base[i], k), detected_within(arm[i], k)
        b_hits += b
        a_hits += a
        by_circuit[str(base[i]["circuit_id"])].append(float(a) - float(b))
    circuits = list(by_circuit.values())
    rng = random.Random(seed)
    draws = []
    for _ in range(resamples):
        pick = [circuits[rng.randrange(len(circuits))] for _ in circuits]
        flat = [d for c in pick for d in c]
        draws.append(sum(flat) / len(flat))
    draws.sort()
    lo, hi = draws[int(0.025 * (resamples - 1))], draws[int(0.975 * (resamples - 1))]
    n = len(ids)
    return {"n": n, "circuits": len(circuits), "base": b_hits / n, "arm": a_hits / n,
            "diff": (a_hits - b_hits) / n, "ci": [round(lo, 6), round(hi, 6)]}


def per_netlist_coverage(rows: Dict[int, dict], ids: Iterable[int], k: int) -> Dict[str, float]:
    """Share of each netlist's problems detected within ``k`` attempts. A problem
    is a (netlist, fault) pair and counts once, by its lowest row index, so every
    fault of a netlist weighs the same."""
    first: Dict[tuple, int] = {}
    for i in sorted(ids):
        first.setdefault((str(rows[i]["circuit_id"]), str(rows[i].get("fault", i)).strip()), i)
    hits: Dict[str, List[float]] = collections.defaultdict(list)
    for (circuit, _), i in first.items():
        hits[circuit].append(float(detected_within(rows[i], k)))
    return {c: sum(v) / len(v) for c, v in hits.items()}


def netlist_coverage(rows: Dict[int, dict], ids: Iterable[int], k: int) -> float:
    """Average coverage per netlist: the mean over netlists of
    :func:`per_netlist_coverage`, so every netlist weighs the same."""
    cov = per_netlist_coverage(rows, ids, k)
    return sum(cov.values()) / len(cov) if cov else 0.0


def paired_coverage(base: Dict[int, dict], arm: Dict[int, dict], keep: Set[int], k: int,
                    resamples: int = 1000, seed: int = 0) -> dict:
    """Average coverage per netlist for both runs on the rows in ``keep`` and
    their difference, with a 95% interval from resampling netlists."""
    ids = sorted(i for i in keep if i in base and i in arm)
    if not ids:
        return {"n": 0}
    b, a = per_netlist_coverage(base, ids, k), per_netlist_coverage(arm, ids, k)
    circuits = sorted(b)
    diffs = [a[c] - b[c] for c in circuits]
    rng = random.Random(seed)
    draws = sorted(sum(diffs[rng.randrange(len(diffs))] for _ in diffs) / len(diffs) for _ in range(resamples))
    lo, hi = draws[int(0.025 * (resamples - 1))], draws[int(0.975 * (resamples - 1))]
    mean = lambda v: sum(v) / len(v)
    return {"n": len(ids), "circuits": len(circuits), "base": mean([b[c] for c in circuits]),
            "arm": mean([a[c] for c in circuits]), "diff": mean(diffs), "ci": [round(lo, 6), round(hi, 6)]}


def compare(base: Dict[int, dict], arm: Dict[int, dict], attempts: Iterable[int],
            hops: Optional[Dict[int, int]] = None, resamples: int = 1000) -> Dict[str, dict]:
    shared = set(base) & set(arm)
    groups: Dict[str, Callable[[int], bool]] = {"all": lambda i: True}
    for kind in sorted({base[i].get("kind") for i in shared if base[i].get("kind")}):
        groups[f"kind:{kind}"] = lambda i, kind=kind: base[i].get("kind") == kind
    if hops is not None:
        groups["hops<=6"] = lambda i: 0 <= hops.get(i, -1) <= 6
        groups["hops>6"] = lambda i: hops.get(i, -1) > 6
    report = {}
    for name, test in groups.items():
        keep = {i for i in shared if test(i)}
        report[name] = {f"within_{k}": paired(base, arm, keep, k, resamples) for k in attempts}
        report[name].update({f"coverage_within_{k}": paired_coverage(base, arm, keep, k, resamples) for k in attempts})
    return report


def hops_by_row(rows_path: str, per_problem_path: str) -> Dict[int, int]:
    from atpgllm.multimodal.data import netlist_key

    far = {}
    for line in open(per_problem_path):
        r = json.loads(line)
        far[(r["netlist_key"], str(r["fault"]).strip())] = int(r["max_care_hops"])
    out = {}
    for index, line in enumerate(open(rows_path)):
        record = json.loads(line)
        key = (netlist_key(record), str(record["fault"]).strip())
        if key in far:
            out[index] = far[key]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--rows", help="rows.jsonl shared by both runs (needed with --per-problem)")
    ap.add_argument("--per-problem")
    ap.add_argument("--attempts", type=int, nargs="+", default=[1, 3, 8, 16])
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    hops = hops_by_row(args.rows, args.per_problem) if args.per_problem else None
    report = compare(load_decoder(args.base), load_decoder(args.arm), args.attempts, hops, args.resamples)
    json.dump({"base": args.base, "arm": args.arm, "report": report}, open(args.out, "w"), indent=1)
    for group, line in report.items():
        for prefix, label in (("within_", "rows"), ("coverage_within_", "netlists")):
            part = {k[len(prefix):]: v for k, v in line.items() if k.startswith(prefix) and v.get("n")}
            if not part:
                continue
            cells = [f"k={k} {v['base']:.3f}->{v['arm']:.3f} ({v['diff']:+.3f}, {v['ci'][0]:+.3f} to {v['ci'][1]:+.3f})"
                     for k, v in part.items()]
            v0 = next(iter(part.values()))
            size = f"n={v0['n']:4d}" if label == "rows" else f"c={v0['circuits']:4d}"
            print(f"{group:10s} {label:8s} {size}  " + "  ".join(cells))


if __name__ == "__main__":
    main()
