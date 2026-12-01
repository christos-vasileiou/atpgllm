"""Phase 0.2: Build canonical coverage-ordered test-program graph dataset (``gen_programs_v1``).

Reads ``dataset-test-program-v1`` (``circuits/*.json`` + netlists from ``{split}/*.parquet``),
parses each circuit's reference (and compact) test program, simulates every static vector
and T0->T1 transition pair with our exact 3-valued fast stuck-at + transition fault
simulator, and sorts entries in **greedy marginal fault-drop order**:

- Entry 1 covers the most faults (stuck-at + transition).
- Entry 2 covers the most *remaining* faults, ..., until coverage saturates.

For every step ``k``, stores:
- ``entry_k``: ``{"type": "sa" | "tf", "v0": {port: 0|1|'x'}, "v1": {port: 0|1|'x'} | None}``
- ``uncovered_before_k``: ``{"sa0": [...], "sa1": [...], "t01": [...], "t10": [...]}`` (graph node indices)
- ``cov_before_k``: ``{"sa": float, "tf": float}``
- Circuit-level ``ref_sa_cov``, ``ref_tf_cov``, ``ref_cycles``, ``L_compact``,
  ``random_mean_sa``, ``random_mean_tf``.

Usage::

    PYTHONPATH=$PWD DATA_PREPROCESSING_ROOT=../data_preprocessing_seq-v5 \\
        python -m atpgllm.graph.scripts.build_program_graph_dataset \\
        --data ../data/freeset/dataset-test-program-v1 \\
        --out ../data/freeset/gen_programs_v1 \\
        --splits validation test train --workers 16
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import pyarrow.parquet as pq

from atpgllm.graph.gen_dataset import fast_detect_pair_sa_tf, node_to_net_map
from atpgllm.graph.netlist_parser import GraphRejected, parse_netlist
from atpgllm.training._paths import DEFAULT_SIM_CONFIG


def _bit_str_to_dict(bits: str, inputs: Sequence[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for net, ch in zip(inputs, bits):
        if ch == "0":
            out[net] = 0
        elif ch == "1":
            out[net] = 1
        else:
            out[net] = "x"
    return out


def parse_reference_entries(program_obj: Mapping[str, Any], inputs: Sequence[str]) -> List[Dict[str, Any]]:
    """Extract raw ``{"type": "sa"|"tf", "v0": dict, "v1": dict|None}`` entries from circuit JSON."""
    entries: List[Dict[str, Any]] = []
    sa = program_obj.get("stuck-at") or {}
    for _, vec in sorted(sa.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else str(kv[0])):
        in_bits = vec[0] if isinstance(vec, (list, tuple)) else vec.get("in", "")
        entries.append({"type": "sa", "v0": _bit_str_to_dict(in_bits, inputs), "v1": None})
    tf = program_obj.get("transition") or {}
    for _, pair in sorted(tf.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else str(kv[0])):
        t0 = pair["T0"][0] if isinstance(pair["T0"], (list, tuple)) else pair["T0"]
        t1 = pair["T1"][0] if isinstance(pair["T1"], (list, tuple)) else pair["T1"]
        entries.append({
            "type": "tf",
            "v0": _bit_str_to_dict(t0, inputs),
            "v1": _bit_str_to_dict(t1, inputs),
        })
    return entries


def greedy_canonical_order(
    entries: Sequence[Dict[str, Any]],
    detections: Sequence[Dict[str, Set[str]]],
    universe_nets: Sequence[str],
    net_to_node: Mapping[str, int],
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """Sort ``entries`` in greedy marginal fault-drop order and record ``uncovered_before_k``.

    At each step chooses the remaining entry covering the largest number of
    currently uncovered `(sa0, sa1, t01, t10)` faults (tie-breaking by original index).
    """
    all_nets = set(universe_nets)
    uncovered_sa0 = set(all_nets)
    uncovered_sa1 = set(all_nets)
    uncovered_t01 = set(all_nets)
    uncovered_t10 = set(all_nets)

    total_sa = max(1, 2 * len(all_nets))
    total_tf = max(1, 2 * len(all_nets))

    remaining = list(range(len(entries)))
    ordered_steps: List[Dict[str, Any]] = []

    while remaining:
        best_pos = 0
        best_gain = -1
        for pos, idx in enumerate(remaining):
            d = detections[idx]
            gain = (
                len(d["sa0"] & uncovered_sa0)
                + len(d["sa1"] & uncovered_sa1)
                + len(d["t01"] & uncovered_t01)
                + len(d["t10"] & uncovered_t10)
            )
            if gain > best_gain:
                best_gain = gain
                best_pos = pos
        if best_gain <= 0 and ordered_steps:
            # Drop completely redundant trailing entries from canonical sequence
            break

        chosen = remaining.pop(best_pos)
        d = detections[chosen]

        cov_sa_before = 1.0 - (len(uncovered_sa0) + len(uncovered_sa1)) / total_sa
        cov_tf_before = 1.0 - (len(uncovered_t01) + len(uncovered_t10)) / total_tf

        uncovered_nodes = {
            "sa0": sorted({net_to_node[n] for n in uncovered_sa0 if n in net_to_node}),
            "sa1": sorted({net_to_node[n] for n in uncovered_sa1 if n in net_to_node}),
            "t01": sorted({net_to_node[n] for n in uncovered_t01 if n in net_to_node}),
            "t10": sorted({net_to_node[n] for n in uncovered_t10 if n in net_to_node}),
        }

        uncovered_sa0 -= d["sa0"]
        uncovered_sa1 -= d["sa1"]
        uncovered_t01 -= d["t01"]
        uncovered_t10 -= d["t10"]

        cov_sa_after = 1.0 - (len(uncovered_sa0) + len(uncovered_sa1)) / total_sa
        cov_tf_after = 1.0 - (len(uncovered_t01) + len(uncovered_t10)) / total_tf

        ordered_steps.append({
            "step": len(ordered_steps),
            "entry": entries[chosen],
            "marginal_gain": int(best_gain),
            "uncovered_before": uncovered_nodes,
            "cov_before": {"sa": round(cov_sa_before, 4), "tf": round(cov_tf_before, 4)},
            "cov_after": {"sa": round(cov_sa_after, 4), "tf": round(cov_tf_after, 4)},
        })

    final_cov = {
        "fast_sa_cov": 1.0 - (len(uncovered_sa0) + len(uncovered_sa1)) / total_sa,
        "fast_tf_cov": 1.0 - (len(uncovered_t01) + len(uncovered_t10)) / total_tf,
    }
    return ordered_steps, final_cov


_WORKER_GATE_FUNCS: Optional[Dict[str, Any]] = None


def _init_worker(gate_funcs: Dict[str, Any]) -> None:
    global _WORKER_GATE_FUNCS
    _WORKER_GATE_FUNCS = gate_funcs
    os.environ.setdefault("FAULT_SIM_BACKEND", "fast")


def _process_one_circuit(payload: Tuple[str, str, dict]) -> Optional[Dict[str, Any]]:
    doc_id, netlist, cdata = payload
    assert _WORKER_GATE_FUNCS is not None
    os.environ.setdefault("FAULT_SIM_BACKEND", "fast")
    from atpgllm.training.tools import simulation_model

    inputs = list(cdata["inputs"])
    outputs = list(cdata["outputs"])
    try:
        parsed = parse_netlist(netlist, _WORKER_GATE_FUNCS)
        compiled = simulation_model(netlist)
    except (GraphRejected, ValueError, KeyError):
        return None

    _, net_to_node = node_to_net_map(parsed)
    candidate_nets = sorted(parsed.net_drivers.keys())

    # Prefer the compact program when available and non-empty, else reference
    program_obj = cdata.get("compact") or cdata.get("reference") or {}
    entries = parse_reference_entries(program_obj, inputs)
    if not entries:
        program_obj = cdata.get("reference") or {}
        entries = parse_reference_entries(program_obj, inputs)
    if not entries:
        return None

    detections = [
        fast_detect_pair_sa_tf(compiled, candidate_nets, outputs, e["v0"], e["v1"])
        for e in entries
    ]
    ordered_steps, fast_cov = greedy_canonical_order(entries, detections, candidate_nets, net_to_node)
    if not ordered_steps:
        return None

    nid = hashlib.sha256(netlist.encode("utf-8")).hexdigest()[:16]
    ref_sum = cdata.get("reference_summary") or {}
    cmp_sum = cdata.get("compact_summary") or {}
    return {
        "doc_id": doc_id,
        "netlist_key": nid,
        "circuit_id": cdata.get("circuit_id"),
        "module_name": cdata.get("module_name"),
        "source_module_name": cdata.get("source_module_name"),
        "split": cdata.get("split"),
        "netlist": netlist,
        "scan_chain": "",
        "inputs": inputs,
        "outputs": outputs,
        "num_nodes": len(parsed.gates),
        "candidate_nets": len(candidate_nets),
        "ref_sa_cov": float(ref_sum.get("c_sa", 1.0)),
        "ref_tf_cov": float(ref_sum.get("c_tf", 1.0)),
        "ref_cycles": int(cdata.get("L_ref", ref_sum.get("cycles", 0))),
        "L_compact": int(cdata.get("L_compact", cmp_sum.get("cycles", 0))),
        "fast_sa_cov": round(fast_cov["fast_sa_cov"], 4),
        "fast_tf_cov": round(fast_cov["fast_tf_cov"], 4),
        "random_mean_sa": cdata.get("random_mean_sa") or {},
        "random_mean_tf": cdata.get("random_mean_tf") or {},
        "entries": ordered_steps,
    }


def collect_netlists_for_split(data_dir: Path, split: str) -> Dict[str, str]:
    """Read unique ``doc_id -> netlist`` text from ``data_dir/<split>/*.parquet``."""
    netlists: Dict[str, str] = {}
    for shard in sorted((data_dir / split).glob("*.parquet")):
        pf = pq.ParquetFile(shard)
        for rg in range(pf.num_row_groups):
            table = pf.read_row_group(rg, columns=["doc_id", "netlist"])
            for doc_id, netlist in zip(table["doc_id"].to_pylist(), table["netlist"].to_pylist()):
                if doc_id not in netlists and netlist:
                    netlists[doc_id] = netlist
    return netlists


def build_split(
    data_dir: Path,
    split: str,
    out_dir: Path,
    gate_funcs: Dict[str, Any],
    *,
    workers: int = 8,
    limit: int = 0,
) -> Tuple[Dict[str, Any], set[str]]:
    netlists = collect_netlists_for_split(data_dir, split)
    payloads: List[Tuple[str, str, dict]] = []
    for doc_id in sorted(netlists.keys()):
        cpath = data_dir / "circuits" / f"{doc_id}.json"
        if not cpath.is_file():
            continue
        cdata = json.loads(cpath.read_text(encoding="utf-8"))
        payloads.append((doc_id, netlists[doc_id], cdata))
        if limit and len(payloads) >= limit:
            break

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"programs_{split}.jsonl"

    kept = 0
    rejected = 0
    total_steps = 0
    keys: set[str] = set()
    sa_covs: List[float] = []
    tf_covs: List[float] = []

    with out_path.open("w", encoding="utf-8") as fh:
        if workers <= 1:
            _init_worker(gate_funcs)
            iterator = (_process_one_circuit(p) for p in payloads)
            for rec in iterator:
                if rec is None:
                    rejected += 1
                    continue
                fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
                kept += 1
                total_steps += len(rec["entries"])
                keys.add(rec["netlist_key"])
                sa_covs.append(rec["fast_sa_cov"])
                tf_covs.append(rec["fast_tf_cov"])
        else:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(gate_funcs,)) as pool:
                for rec in pool.map(_process_one_circuit, payloads, chunksize=4):
                    if rec is None:
                        rejected += 1
                        continue
                    fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
                    kept += 1
                    total_steps += len(rec["entries"])
                    keys.add(rec["netlist_key"])
                    sa_covs.append(rec["fast_sa_cov"])
                    tf_covs.append(rec["fast_tf_cov"])

    stats = {
        "circuits": kept,
        "rejected": rejected,
        "total_entries": total_steps,
        "mean_entries": round(total_steps / max(1, kept), 2),
        "mean_fast_sa_cov": round(sum(sa_covs) / max(1, len(sa_covs)), 4),
        "mean_fast_tf_cov": round(sum(tf_covs) / max(1, len(tf_covs)), 4),
    }
    return stats, keys


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--splits", nargs="+", default=["validation", "test", "train"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    gate_funcs = json.loads(Path(DEFAULT_SIM_CONFIG).read_text(encoding="utf-8"))["gate_funcs"]
    summary: Dict[str, Any] = {}
    split_keys: Dict[str, set[str]] = {}
    for split in args.splits:
        t0 = time.time()
        stats, keys = build_split(args.data, split, args.out, gate_funcs, workers=args.workers, limit=args.limit)
        stats["seconds"] = round(time.time() - t0, 1)
        summary[split] = stats
        split_keys[split] = keys
        print(split, stats, flush=True)

    names = sorted(split_keys.keys())
    overlaps = {
        f"{names[i]}_vs_{names[j]}": len(split_keys[names[i]] & split_keys[names[j]])
        for i in range(len(names))
        for j in range(i + 1, len(names))
    }
    summary["netlist_hash_overlaps"] = overlaps
    print("netlist_hash_overlaps:", overlaps, flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
