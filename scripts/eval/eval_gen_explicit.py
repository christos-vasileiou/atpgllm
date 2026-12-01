"""Unified Explicit Evaluator for Generative Graph ATPG (Phase 0.3 / Track 1).

Evaluates any explicit model on the frozen v5 validation split (34,250 faults across
295 held-out netlists), the untouched v5 test split, or mapped ITC'99:
- ``baseline``: legacy discriminative ``RetestGraphModel`` (e.g., Model A) + 16-attempt
  uncertainty-ranked scripted search (must reproduce 77.0% / 93.4% bit-for-bit).
- ``diffusion``: Design E1 / E1-Prop (K-step iterative unmasking).
- ``ar``: Design E2 (Autoregressive Pointer-Value decoder, greedy + beam/nucleus).
- ``cvae``: Design E3 (Continuous or Discrete 16-mode CVAE Q-Former).

Logs: ``rate_1``, ``rate_3``, ``rate_8``, ``rate_16``, ``coverage_16`` (incidental
multi-fault coverage), ``multi_mode_rate_1``, ``multi_mode_rate_16``,
``unique_vectors_per_16``, ``avg_care_bits``, ``ms_per_fault``, broken down by
``all``, ``combinational``, and ``sequential``.

Usage::

    PYTHONPATH=$PWD DATA_PREPROCESSING_ROOT=../data_preprocessing_seq-v5 \\
        python scripts/eval/eval_gen_explicit.py \\
        --arch baseline \\
        --checkpoint ../libatpgllm_sweep-encoder/runs/sweep_encoder/A/best.pt \\
        --labels ../data/freeset/gen_labels_v5 --split validation \\
        --out runs/gen_eval/baseline_A --device cuda
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
from torch_geometric.data import Batch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "eval"))

from atpgllm.graph.gate_features import GateAttributeVocab
from atpgllm.graph.gen_dataset import GenProblemGraphs, load_gen_split
from atpgllm.training._paths import DEFAULT_SIM_CONFIG


def _simulate_fast(sim_model: Any, vector: Mapping[str, Any], fault: str, outputs: Sequence[str]) -> bool:
    """Bit-for-bit equivalent to ``r6._simulate`` with fast simulator backend."""
    from atpgllm.training.tool_feedback import read_snapshot
    from atpgllm.training.tools import run_fault_simulation

    expected = {name: "x" for name in outputs}
    snap = run_fault_simulation(dict(vector), expected, fault, model=sim_model)
    if "error" in snap.columns:
        return False
    return bool(read_snapshot(snap[["Good Machine", "Bad Machine"]].to_json(), fault, outputs).detected)


def _vector_key(vec: Mapping[str, Any], inputs: Sequence[str]) -> Tuple[Any, ...]:
    return tuple(str(vec.get(n, "x")).lower() for n in inputs)


def _care_count(vec: Mapping[str, Any]) -> int:
    return sum(str(v).strip() in ("0", "1") for v in vec.values())


def _baseline_generate_16(model: Any, graph: Any, inputs: List[str], device: torch.device, attempts: int) -> List[Dict[str, Any]]:
    from atpgllm.graph.scripts import retest_hints as rh
    from scripts.eval.hint_arms_eval import scripted_search_patterns

    _, rich = rh.decode(model, graph, device)
    return scripted_search_patterns(rich, inputs, attempts)


def load_explicit_model(arch: str, checkpoint: str, device: torch.device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    vocab = GateAttributeVocab.from_dict(state["vocab"])
    a = state["args"]

    if arch == "baseline":
        from atpgllm.graph.scripts.train_retest import build_model_from_args

        model = build_model_from_args(vocab, a)
        missing, _ = model.load_state_dict(state["model"], strict=False)
        if any(not k.startswith("text_proj") for k in missing):
            raise RuntimeError(f"checkpoint missing weights: {missing}")
        return model.to(device).eval(), vocab, a

    if arch == "diffusion":
        from atpgllm.graph.gen_diffusion import build_diffusion_from_args

        model = build_diffusion_from_args(vocab, a)
        model.load_state_dict(state["model"], strict=True)
        return model.to(device).eval(), vocab, a

    if arch == "ar":
        from atpgllm.graph.gen_ar import build_ar_from_args

        model = build_ar_from_args(vocab, a)
        model.load_state_dict(state["model"], strict=True)
        return model.to(device).eval(), vocab, a

    if arch == "cvae":
        from atpgllm.graph.gen_cvae import build_cvae_from_args

        model = build_cvae_from_args(vocab, a)
        model.load_state_dict(state["model"], strict=True)
        return model.to(device).eval(), vocab, a

    raise ValueError(f"Unknown arch {arch!r}")


def summarize_results(rows: List[dict]) -> Dict[str, Any]:
    """Compute exact summary matching ``runs/full_v5/summary.json`` plus generative metrics."""
    def _agg(subset: List[dict]) -> Dict[str, Any]:
        if not subset:
            return {"netlists": 0, "problems": 0}
        n = len(subset)
        netlists = len({r["netlist_key"] for r in subset})
        out: Dict[str, Any] = {"netlists": netlists, "problems": n}
        for k in (1, 3, 8, 16):
            hits = sum(any(r["attempts"][:k]) for r in subset)
            out[f"rate_{k}"] = 100.0 * hits / n
        # Incidental multi-fault coverage (per circuit, averaged over circuits)
        by_circuit: Dict[str, List[dict]] = collections.defaultdict(list)
        for r in subset:
            by_circuit[r["netlist_key"]].append(r)
        for k in (1, 3, 8, 16):
            covs = [
                100.0 * sum(any(r["attempts"][:k]) for r in grp) / len(grp)
                for grp in by_circuit.values()
            ]
            out[f"coverage_{k}"] = sum(covs) / len(covs)
        mm = [r for r in subset if r.get("is_multi_mode")]
        out["multi_mode_problems"] = len(mm)
        if mm:
            out["multi_mode_rate_1"] = 100.0 * sum(any(r["attempts"][:1]) for r in mm) / len(mm)
            out["multi_mode_rate_16"] = 100.0 * sum(any(r["attempts"][:16]) for r in mm) / len(mm)
        else:
            out["multi_mode_rate_1"] = None
            out["multi_mode_rate_16"] = None
        out["unique_vectors_per_16"] = sum(r["unique_vectors"] for r in subset) / n
        out["avg_care_bits"] = sum(r["avg_care_bits"] for r in subset) / n
        out["ms_per_fault_infer"] = sum(r["infer_ms"] for r in subset) / n
        out["ms_per_fault_total"] = sum(r["total_ms"] for r in subset) / n
        return out

    summary: Dict[str, Any] = {
        "problems": len(rows),
        "all": _agg(rows),
        "combinational": _agg([r for r in rows if r["kind"] == "combinational"]),
        "sequential": _agg([r for r in rows if r["kind"] == "sequential"]),
    }
    if any("cells" in r for r in rows):
        buckets = (
            (300, "<=300"),
            (3000, "301-3k"),
            (15000, "3k-15k"),
            (10**9, ">15k"),
        )
        by_b: Dict[str, Any] = {}
        prev = -1
        for top, label in buckets:
            sub = [r for r in rows if prev < int(r.get("cells", 0)) <= top]
            prev = top
            if sub:
                by_b[label] = _agg(sub)
        summary["by_size_bucket"] = by_b
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arch", required=True, choices=("baseline", "diffusion", "ar", "cvae"))
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--attempts", type=int, default=16)
    ap.add_argument("--diff-steps", type=int, default=4, help="K unmasking steps for E1 diffusion.")
    ap.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature for attempts 2..16.")
    ap.add_argument("--ar-decode", choices=("sample", "beam"), default="sample")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--merge", action="store_true", help="Merge eval.s*.jsonl shards in --out into summary.json.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.merge:
        rows = []
        for path in sorted(list(args.out.glob("eval.jsonl")) + list(args.out.glob("eval.s*.jsonl"))):
            for line in path.open(encoding="utf-8"):
                rows.append(json.loads(line))
        summary = summarize_results(rows)
        summary["arch"] = args.arch
        summary["checkpoint"] = args.checkpoint
        summary["split"] = args.split
        (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=1), flush=True)
        return

    os.environ.setdefault("FAULT_SIM_BACKEND", "fast")
    from atpgllm.training.tools import simulation_model

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model, vocab, ckpt_args = load_explicit_model(args.arch, args.checkpoint, device)
    gate_funcs = json.loads(Path(DEFAULT_SIM_CONFIG).read_text(encoding="utf-8"))["gate_funcs"]

    problems, circuits = load_gen_split(
        args.labels,
        args.split,
        limit=args.limit,
        seed=(args.seed if args.limit > 0 else None),
    )
    use_prop = bool(ckpt_args.get("prop_cond", False)) if isinstance(ckpt_args, dict) else False
    builder = GenProblemGraphs(
        circuits,
        gate_funcs,
        vocab,
        use_prop=use_prop,
        compute_hops=(args.arch == "ar"),
        compute_sp=False,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    out_file = args.out / (f"eval.s{args.shard}.jsonl" if args.shards > 1 else "eval.jsonl")
    done_idx: set[int] = set()
    if out_file.exists():
        for line in out_file.open(encoding="utf-8"):
            done_idx.add(json.loads(line)["index"])

    sims: Dict[str, Any] = {}
    t_start = time.time()
    processed = 0

    with out_file.open("a", encoding="utf-8") as fh:
        for idx, prob in enumerate(problems):
            if idx % args.shards != args.shard or idx in done_idx:
                continue
            t0 = time.perf_counter()
            graph = builder.build(prob, pattern_index=0)
            if graph is None:
                continue
            key = prob["netlist_key"]
            if key not in sims:
                sims[key] = simulation_model(circuits[key]["netlist"])
            sim_model = sims[key]
            inputs = list(prob["inputs"])
            outputs = list(prob["outputs"])

            t_inf0 = time.perf_counter()
            with torch.no_grad():
                if args.arch == "baseline":
                    vectors = _baseline_generate_16(model, graph, inputs, device, args.attempts)
                elif args.arch == "diffusion":
                    parsed = builder.base_graph(key)[0] if use_prop else None
                    vectors = model.sample_vectors(
                        graph,
                        inputs,
                        num_samples=args.attempts,
                        steps=args.diff_steps,
                        temperature=args.temperature,
                        device=device,
                        compiled=sim_model if use_prop else None,
                        parsed=parsed,
                    )
                elif args.arch == "ar":
                    vectors = model.sample_vectors(
                        graph,
                        inputs,
                        num_samples=args.attempts,
                        mode=args.ar_decode,
                        temperature=args.temperature,
                        device=device,
                    )
                elif args.arch == "cvae":
                    vectors = model.sample_vectors(
                        graph,
                        inputs,
                        num_samples=args.attempts,
                        temperature=args.temperature,
                        device=device,
                    )
            infer_ms = (time.perf_counter() - t_inf0) * 1000.0

            attempts_hit: List[bool] = []
            for vec in vectors[: args.attempts]:
                attempts_hit.append(_simulate_fast(sim_model, vec, prob["fault"], outputs))
            total_ms = (time.perf_counter() - t0) * 1000.0

            uniq = len({_vector_key(v, inputs) for v in vectors[: args.attempts]})
            care_avg = sum(_care_count(v) for v in vectors[: args.attempts]) / max(1, len(vectors[: args.attempts]))
            kind = circuits[key].get("circuit_kind") or ("sequential" if circuits[key].get("scan_chain") else "combinational")
            is_mm = bool(prob.get("unique_patterns", 1) >= 2 and prob.get("mode_disagreement", 0) >= 2)

            row = {
                "index": idx,
                "netlist_key": key,
                "fault": prob["fault"],
                "kind": kind,
                "cells": int(graph.gate_node_mask.sum().item()),
                "difficulty": prob.get("difficulty"),
                "is_multi_mode": is_mm,
                "attempts": attempts_hit,
                "unique_vectors": uniq,
                "avg_care_bits": round(care_avg, 2),
                "infer_ms": round(infer_ms, 3),
                "total_ms": round(total_ms, 3),
            }
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")
            processed += 1
            if processed % 100 == 0:
                fh.flush()
                if processed % 500 == 0:
                    print(
                        f"[eval {args.arch} s{args.shard}] {processed} done in {time.time() - t_start:.1f}s",
                        flush=True,
                    )

    if args.shards == 1:
        rows = [json.loads(line) for line in out_file.open(encoding="utf-8")]
        summary = summarize_results(rows)
        summary["arch"] = args.arch
        summary["checkpoint"] = args.checkpoint
        summary["split"] = args.split
        summary["rejected"] = builder.rejected
        (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
