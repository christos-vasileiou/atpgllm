"""Phase 0.1: Build individual-pattern generative label tables (``gen_labels_v5``).

Extends ``build_retest_labels.py`` so every ``(netlist_key, fault)`` problem keeps:
- All legacy ``retest_labels`` fields (``care_freq``, ``one_freq``, ``path_freq``,
  ``obs_freq``, ``fact_text``, ``example_input_vector``, ``example_expected_output``)
  so Model A and all generative models read the exact same files.
- ``pattern_list``: up to ``--max-patterns`` (default 16) deduplicated minimal-care
  input vectors ``{"care": {port: 0|1}, "obs": [...], "path": [...]}``.
- ``mode_disagreement``: number of input bits that take ``0`` in at least one valid
  detecting pattern and ``1`` in at least one other valid detecting pattern (defines
  the multi-mode diagnostic slice, ``mode_disagreement >= 2``).
- Cross-split leakage check verifying zero netlist hash overlap across splits.

Usage::

    PYTHONPATH=$PWD DATA_PREPROCESSING_ROOT=../data_preprocessing_seq-v5 \\
        python -m atpgllm.graph.scripts.build_gen_labels \\
        --data ../data/freeset/v5_rows/data \\
        --out ../data/freeset/gen_labels_v5 \\
        --splits validation test train
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import time
from collections import OrderedDict, defaultdict
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import pyarrow.parquet as pq

from atpgllm.graph.retest_labels import ProblemTargets, _mapping, _names, fact_text

COLUMNS = [
    "circuit_id",
    "netlist_id",
    "module_name",
    "fault",
    "difficulty",
    "netlist",
    "input_vector",
    "expected_output",
    "fault_propagation_gates",
    "fault_propagation_nets",
]
V5_COLUMNS = ["scan_chain", "circuit_kind"]


def _netlist(value: Any) -> str:
    if isinstance(value, dict):
        return value.get("netlist") or ""
    return value or ""


def extract_minimal_care(vector: Mapping[str, Any]) -> Dict[str, int]:
    """Return ``{port: 0 | 1}`` keeping only specified care bits."""
    out: Dict[str, int] = {}
    for net, bit in vector.items():
        s = str(bit).strip().lower()
        if s == "0":
            out[net] = 0
        elif s == "1":
            out[net] = 1
    return out


def compute_mode_disagreement(pattern_list: Sequence[Mapping[str, Any]]) -> int:
    """Count inputs that take ``0`` in one valid pattern and ``1`` in another."""
    seen_zero: set[str] = set()
    seen_one: set[str] = set()
    for entry in pattern_list:
        care = entry["care"] if isinstance(entry, dict) and "care" in entry else entry
        for net, val in care.items():
            if val == 0:
                seen_zero.add(net)
            elif val == 1:
                seen_one.add(net)
    return len(seen_zero & seen_one)


class _ProblemAccumulator:
    """Streaming accumulator per ``(netlist_key, fault)`` so 6M+ rows fit easily in RAM."""

    __slots__ = (
        "netlist_key",
        "netlist_id",
        "circuit_id",
        "fault",
        "difficulty",
        "inputs",
        "outputs",
        "output_set",
        "patterns",
        "care_cnt",
        "one_cnt",
        "path_cnt",
        "obs_cnt",
        "seen_keys",
        "pattern_list",
        "seen_zero",
        "seen_one",
        "example_input_vector",
        "example_expected_output",
    )

    def __init__(self, nid: str, fault: str, row: dict) -> None:
        self.netlist_key = nid
        self.netlist_id = row.get("netlist_id")
        self.circuit_id = row.get("circuit_id")
        self.fault = fault
        self.difficulty = row.get("difficulty")
        self.inputs: List[str] = []
        self.outputs: List[str] = []
        self.output_set: set[str] = set()
        self.patterns = 0
        self.care_cnt: Dict[str, int] = defaultdict(int)
        self.one_cnt: Dict[str, int] = defaultdict(int)
        self.path_cnt: Dict[str, int] = defaultdict(int)
        self.obs_cnt: Dict[str, int] = defaultdict(int)
        self.seen_keys: set[tuple] = set()
        self.pattern_list: List[Dict[str, Any]] = []
        self.seen_zero: set[str] = set()
        self.seen_one: set[str] = set()
        self.example_input_vector = row["input_vector"]
        self.example_expected_output = row["expected_output"]

    def add(self, row: dict, max_patterns: int) -> None:
        vector = _mapping(row.get("input_vector"))
        if not vector:
            return
        expected = _mapping(row.get("expected_output"))
        if not self.inputs:
            self.inputs = list(vector)
            self.outputs = list(expected)
            self.output_set = set(self.outputs)
        elif list(vector) != self.inputs:
            return

        self.patterns += 1
        care = extract_minimal_care(vector)
        for net, val in care.items():
            self.care_cnt[net] += 1
            if val == 1:
                self.one_cnt[net] += 1
                self.seen_one.add(net)
            else:
                self.seen_zero.add(net)

        path_gates = sorted(set(_names(row.get("fault_propagation_gates"))))
        for gate in path_gates:
            self.path_cnt[gate] += 1

        obs_nets = sorted(n for n in set(_names(row.get("fault_propagation_nets"))) if n in self.output_set)
        for net in obs_nets:
            self.obs_cnt[net] += 1

        if len(self.pattern_list) < max_patterns:
            dedup_key = tuple(sorted(care.items()))
            if dedup_key not in self.seen_keys:
                self.seen_keys.add(dedup_key)
                self.pattern_list.append({
                    "care": care,
                    "obs": obs_nets,
                    "path": path_gates,
                })

    def to_record(self) -> Dict[str, Any]:
        p = self.patterns
        care_freq = {n: self.care_cnt[n] / p for n in self.inputs}
        one_freq = {n: (self.one_cnt[n] / self.care_cnt[n]) if self.care_cnt[n] else 0.5 for n in self.inputs}
        path_freq = {g: c / p for g, c in self.path_cnt.items()}
        obs_freq = {n: self.obs_cnt[n] / p for n in self.outputs}
        t = ProblemTargets(
            fault=self.fault,
            inputs=self.inputs,
            outputs=self.outputs,
            patterns=p,
            care_freq=care_freq,
            one_freq=one_freq,
            path_freq=path_freq,
            obs_freq=obs_freq,
        )
        mode_disagreement = len(self.seen_zero & self.seen_one)
        return {
            "netlist_key": self.netlist_key,
            "netlist_id": self.netlist_id,
            "circuit_id": self.circuit_id,
            "fault": self.fault,
            "difficulty": self.difficulty,
            "patterns": p,
            "unique_patterns": len(self.pattern_list),
            "mode_disagreement": mode_disagreement,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "care_freq": care_freq,
            "one_freq": one_freq,
            "path_freq": path_freq,
            "obs_freq": obs_freq,
            "pattern_list": self.pattern_list,
            "fact_text": fact_text(t, difficulty=self.difficulty),
            "example_input_vector": self.example_input_vector,
            "example_expected_output": self.example_expected_output,
        }


def find_split_shards(data_dir: str, split: str) -> List[str]:
    candidates = [
        glob.glob(os.path.join(data_dir, f"{split}-*.parquet")),
        glob.glob(os.path.join(data_dir, "data", f"{split}-*.parquet")),
        glob.glob(os.path.join(data_dir, split, "*.parquet")),
    ]
    for found in candidates:
        if found:
            return sorted(found)
    raise FileNotFoundError(f"no {split} parquet shards found under {data_dir}")


def build_split(
    data_dir: str,
    split: str,
    out_dir: str,
    *,
    max_patterns: int = 16,
    max_shards: int = 0,
) -> Tuple[Dict[str, Any], set[str]]:
    shards = find_split_shards(data_dir, split)
    if max_shards > 0:
        shards = shards[:max_shards]

    accum: "OrderedDict[Tuple[str, str], _ProblemAccumulator]" = OrderedDict()
    circuits: Dict[str, dict] = {}
    rows_seen = 0

    for shard_idx, shard in enumerate(shards):
        pf = pq.ParquetFile(shard)
        cols = COLUMNS + [c for c in V5_COLUMNS if c in pf.schema_arrow.names]
        for rg in range(pf.num_row_groups):
            for row in pf.read_row_group(rg, columns=cols).to_pylist():
                rows_seen += 1
                text = _netlist(row.get("netlist"))
                nid = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
                if nid not in circuits:
                    circuits[nid] = {
                        "netlist_key": nid,
                        "circuit_id": row.get("circuit_id"),
                        "netlist_id": row.get("netlist_id"),
                        "module_name": row.get("module_name"),
                        "netlist": text,
                        "scan_chain": row.get("scan_chain") or "",
                        "circuit_kind": row.get("circuit_kind") or "combinational",
                    }
                fault = str(row["fault"]).strip()
                key = (nid, fault)
                entry = accum.get(key)
                if entry is None:
                    entry = accum[key] = _ProblemAccumulator(nid, fault, row)
                entry.add(row, max_patterns=max_patterns)
        if (shard_idx + 1) % 10 == 0 or (shard_idx + 1) == len(shards):
            print(
                f"[{split}] shard {shard_idx + 1}/{len(shards)}: "
                f"rows={rows_seen:,} problems={len(accum):,} circuits={len(circuits)}",
                flush=True,
            )

    os.makedirs(out_dir, exist_ok=True)
    written = 0
    multi_mode = 0
    multi_pattern = 0
    with open(os.path.join(out_dir, f"problems_{split}.jsonl"), "w", encoding="utf-8") as fh:
        for entry in accum.values():
            if entry.patterns <= 0:
                continue
            rec = entry.to_record()
            if rec["unique_patterns"] >= 2:
                multi_pattern += 1
            if rec["unique_patterns"] >= 2 and rec["mode_disagreement"] >= 2:
                multi_mode += 1
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
            written += 1

    with open(os.path.join(out_dir, f"circuits_{split}.jsonl"), "w", encoding="utf-8") as fh:
        for c in circuits.values():
            fh.write(json.dumps(c, separators=(",", ":")) + "\n")

    stats = {
        "rows": rows_seen,
        "problems": written,
        "multi_pattern_problems": multi_pattern,
        "multi_mode_problems": multi_mode,
        "circuits": len(circuits),
        "scan_circuits": sum(c["circuit_kind"] == "sequential" for c in circuits.values()),
    }
    return stats, set(circuits.keys())


def check_split_leakage(split_keys: Mapping[str, set[str]]) -> Dict[str, int]:
    names = sorted(split_keys.keys())
    overlaps: Dict[str, int] = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            overlaps[f"{a}_vs_{b}"] = len(split_keys[a] & split_keys[b])
    return overlaps


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["validation", "test", "train"])
    ap.add_argument("--max-patterns", type=int, default=16)
    ap.add_argument("--max-shards", type=int, default=0)
    args = ap.parse_args()

    summary: Dict[str, Any] = {}
    split_keys: Dict[str, set[str]] = {}
    for split in args.splits:
        start = time.time()
        stats, keys = build_split(
            args.data,
            split,
            args.out,
            max_patterns=args.max_patterns,
            max_shards=args.max_shards,
        )
        stats["seconds"] = round(time.time() - start, 1)
        summary[split] = stats
        split_keys[split] = keys
        print(split, stats, flush=True)

    overlaps = check_split_leakage(split_keys)
    summary["netlist_hash_overlaps"] = overlaps
    print("netlist_hash_overlaps:", overlaps, flush=True)
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    if any(v > 0 for v in overlaps.values()):
        raise RuntimeError(f"Detected cross-split netlist hash overlap: {overlaps}")


if __name__ == "__main__":
    main()
