"""Paired comparison of two scripted search runs on the same evaluation rows.

The scripted search was called the decoder before 2026-11-20 (this script was
``compare_decoders.py``). Each run directory holds the ``search*.jsonl`` rows
that ``hint_arms_eval.py search`` writes, or the ``decoder*.jsonl`` of runs
from before the rename (one per evaluation row: circuit, kind
and one detection flag per attempt). Rows pair by their ``row`` index, so both
runs must use the same ``rows.jsonl``. For each attempt budget k the script
gives detection within k attempts for both runs and the arm minus base
difference, with a 95% bootstrap interval that resamples circuits.

It also gives the average coverage per netlist (``coverage_within_k``): for
each netlist, the share of its (netlist, fault) problems detected within k,
each problem counted once, then the mean over netlists. Every netlist weighs
the same however many faults it has. Netlists come from ``--rows``
(``netlist_key``); without it the circuit group stands in for the netlist.

    PYTHONPATH=$PWD python scripts/eval/compare_search.py --base runs/sweep_eval/G \\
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


def load_search(directory: str) -> Dict[int, dict]:
    """Scripted search rows of a run, from ``search*.jsonl`` and the
    ``decoder*.jsonl`` files written before the rename."""
    rows: Dict[int, dict] = {}
    paths = glob.glob(os.path.join(directory, "decoder*.jsonl")) + glob.glob(os.path.join(directory, "search*.jsonl"))
    for path in sorted(paths):
        for line in open(path):
            r = json.loads(line)
            if not r.get("rejected") and "attempts" in r:
                rows[int(r["row"])] = r
    return rows


load_decoder = load_search  # the name before 2026-11-20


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


def _netlist(rows: Dict[int, dict], i: int, netlist_of: Optional[Dict[int, str]]) -> str:
    """The netlist of row ``i``: from ``netlist_of`` (row index to netlist key,
    built from ``rows.jsonl``) when given, else the row's circuit group."""
    if netlist_of is not None and i in netlist_of:
        return netlist_of[i]
    return str(rows[i].get("netlist_key", rows[i]["circuit_id"]))


def per_netlist_coverage(rows: Dict[int, dict], ids: Iterable[int], k: int,
                         netlist_of: Optional[Dict[int, str]] = None) -> Dict[str, float]:
    """Share of each netlist's problems detected within ``k`` attempts. A problem
    is a (netlist, fault) pair and counts once, by its lowest row index, so every
    fault of a netlist weighs the same."""
    first: Dict[tuple, int] = {}
    for i in sorted(ids):
        first.setdefault((_netlist(rows, i, netlist_of), str(rows[i].get("fault", i)).strip()), i)
    hits: Dict[str, List[float]] = collections.defaultdict(list)
    for (netlist, _), i in first.items():
        hits[netlist].append(float(detected_within(rows[i], k)))
    return {n: sum(v) / len(v) for n, v in hits.items()}


def netlist_coverage(rows: Dict[int, dict], ids: Iterable[int], k: int,
                     netlist_of: Optional[Dict[int, str]] = None) -> float:
    """Average coverage per netlist: the mean over netlists of
    :func:`per_netlist_coverage`, so every netlist weighs the same."""
    cov = per_netlist_coverage(rows, ids, k, netlist_of)
    return sum(cov.values()) / len(cov) if cov else 0.0


def paired_coverage(base: Dict[int, dict], arm: Dict[int, dict], keep: Set[int], k: int,
                    resamples: int = 1000, seed: int = 0,
                    netlist_of: Optional[Dict[int, str]] = None) -> dict:
    """Average coverage per netlist for both runs on the rows in ``keep`` and
    their difference. The 95% interval resamples circuit groups (near duplicate
    netlists share one), and each draw averages the netlists it picked."""
    ids = sorted(i for i in keep if i in base and i in arm)
    if not ids:
        return {"n": 0}
    b = per_netlist_coverage(base, ids, k, netlist_of)
    a = per_netlist_coverage(arm, ids, k, netlist_of)
    group_of = {_netlist(base, i, netlist_of): str(base[i]["circuit_id"]) for i in ids}
    groups: Dict[str, List[float]] = collections.defaultdict(list)
    for n in sorted(b):
        groups[group_of[n]].append(a[n] - b[n])
    clusters = list(groups.values())
    rng = random.Random(seed)
    draws = []
    for _ in range(resamples):
        flat = [d for _ in clusters for d in clusters[rng.randrange(len(clusters))]]
        draws.append(sum(flat) / len(flat))
    draws.sort()
    lo, hi = draws[int(0.025 * (resamples - 1))], draws[int(0.975 * (resamples - 1))]
    mean = lambda v: sum(v) / len(v)
    return {"n": len(ids), "netlists": len(b), "circuits": len(clusters), "base": mean(list(b.values())),
            "arm": mean(list(a.values())), "diff": mean([a[n] - b[n] for n in b]), "ci": [round(lo, 6), round(hi, 6)]}


def compare(base: Dict[int, dict], arm: Dict[int, dict], attempts: Iterable[int],
            hops: Optional[Dict[int, int]] = None, resamples: int = 1000,
            netlist_of: Optional[Dict[int, str]] = None) -> Dict[str, dict]:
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
        report[name].update({f"coverage_within_{k}": paired_coverage(base, arm, keep, k, resamples, netlist_of=netlist_of)
                             for k in attempts})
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


def netlists_by_row(rows_path: str) -> Dict[int, str]:
    """Row index to netlist key, from the ``rows.jsonl`` both runs share."""
    from atpgllm.multimodal.data import netlist_key

    return {index: netlist_key(json.loads(line)) for index, line in enumerate(open(rows_path))}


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
    netlist_of = netlists_by_row(args.rows) if args.rows else None
    report = compare(load_search(args.base), load_search(args.arm), args.attempts, hops, args.resamples, netlist_of)
    json.dump({"base": args.base, "arm": args.arm, "report": report}, open(args.out, "w"), indent=1)
    for group, line in report.items():
        for prefix, label in (("within_", "rows"), ("coverage_within_", "netlists")):
            part = {k[len(prefix):]: v for k, v in line.items() if k.startswith(prefix) and v.get("n")}
            if not part:
                continue
            cells = [f"k={k} {v['base']:.3f}->{v['arm']:.3f} ({v['diff']:+.3f}, {v['ci'][0]:+.3f} to {v['ci'][1]:+.3f})"
                     for k, v in part.items()]
            v0 = next(iter(part.values()))
            size = f"n={v0['n']:4d}" if label == "rows" else f"nl={v0['netlists']:3d}"
            print(f"{group:10s} {label:8s} {size}  " + "  ".join(cells))


if __name__ == "__main__":
    main()
