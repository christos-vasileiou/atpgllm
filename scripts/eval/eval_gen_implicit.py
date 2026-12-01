"""Unified Implicit Program Evaluator (Phase 0.3 / Track 2).

Evaluates whole test-program generators on ``gen_programs_v1`` (178 validation netlists
or 267 test netlists):
- ``random``: equal-length random transition-pair baseline (``L = L_ref``).
- ``explicit_loop_A``: fault-by-fault explicit Model A with live fault dropping +
  pairing into transition pairs.
- ``hybrid``: Design I1 (simulator-state hybrid program generator).
- ``neural_mem``: Design I2 (pure neural coverage-memory generator, zero fault list!).

Supports both fast exact 3-valued digital grading (instant) AND optional Synopsys
TetraMAX grading (``--use-tetramax``) via ``libatpgllm_test-program/atpgllm/program/task.py``
to compute official ``c_sa``, ``c_tf``, ``cycles_ratio``, and ``excess_over_random``.

Usage::

    PYTHONPATH=$PWD:../libatpgllm_test-program \\
        DATA_PREPROCESSING_ROOT=../data_preprocessing_test-program \\
        python scripts/eval/eval_gen_implicit.py \\
        --method random \\
        --programs ../data/freeset/gen_programs_v1 --split validation \\
        --out runs/prog_eval/random
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from atpgllm.graph.gate_features import GateAttributeVocab
from atpgllm.graph.gen_dataset import (
    ProgramCircuitSample,
    build_program_sample,
    fast_detect_pair_sa_tf,
    load_program_split,
)
from atpgllm.training._paths import DEFAULT_SIM_CONFIG


def _dict_to_bitstr(vec: Mapping[str, Any], inputs: Sequence[str]) -> str:
    chars = []
    for name in inputs:
        v = str(vec.get(name, "x")).strip().lower()
        chars.append(v if v in ("0", "1") else "x")
    return "".join(chars)


def entries_to_program_json(
    entries: Sequence[Dict[str, Any]],
    inputs: Sequence[str],
    outputs: Sequence[str],
) -> Dict[str, Any]:
    """Convert generated program entries to the official ``program_format`` JSON dict."""
    sa: Dict[str, Any] = {}
    tf: Dict[str, Any] = {}
    out_x = "x" * len(outputs)
    for entry in entries:
        v0 = _dict_to_bitstr(entry["v0"], inputs)
        if entry.get("type") == "tf" and entry.get("v1") is not None:
            v1 = _dict_to_bitstr(entry["v1"], inputs)
            tf[str(len(tf))] = {"T0": [v0, out_x], "T1": [v1, out_x]}
        else:
            sa[str(len(sa))] = [v0, out_x]
    return {"stuck-at": sa, "transition": tf}


def program_cycles(entries: Sequence[Dict[str, Any]]) -> int:
    return sum(2 if (e.get("type") == "tf" and e.get("v1") is not None) else 1 for e in entries)


def grade_program_fast(
    compiled: Any,
    sample: ProgramCircuitSample,
    entries: Sequence[Dict[str, Any]],
) -> Dict[str, float]:
    """Fast exact 3-valued stuck-at + transition fault coverage over all circuit nets."""
    cand_nets = sorted(sample.parsed.net_drivers.keys())
    all_nets = set(cand_nets)
    sa0_hit, sa1_hit, t01_hit, t10_hit = set(), set(), set(), set()
    redundant = 0

    for entry in entries:
        det = fast_detect_pair_sa_tf(compiled, cand_nets, sample.outputs, entry["v0"], entry.get("v1"))
        before = len(sa0_hit) + len(sa1_hit) + len(t01_hit) + len(t10_hit)
        sa0_hit |= det["sa0"]
        sa1_hit |= det["sa1"]
        t01_hit |= det["t01"]
        t10_hit |= det["t10"]
        after = len(sa0_hit) + len(sa1_hit) + len(t01_hit) + len(t10_hit)
        if after == before:
            redundant += 2 if entry.get("type") == "tf" else 1

    denom = max(1, 2 * len(all_nets))
    c_sa = (len(sa0_hit) + len(sa1_hit)) / denom
    c_tf = (len(t01_hit) + len(t10_hit)) / denom
    cycles = program_cycles(entries)
    return {
        "fast_c_sa": c_sa,
        "fast_c_tf": c_tf,
        "fast_combined": 0.5 * (c_sa + c_tf),
        "cycles": cycles,
        "redundant_cycles": redundant,
    }


def grade_program_tetramax(
    sample: ProgramCircuitSample,
    entries: Sequence[Dict[str, Any]],
    dataset_dir: Path,
) -> Dict[str, float]:
    """Official Synopsys TetraMAX program grading matching ``evaluate_program.py``."""
    dp_tp = str(ROOT.parent / "data_preprocessing_test-program")
    if dp_tp not in sys.path:
        sys.path.insert(0, dp_tp)
    import program_format as pf
    import program_sim as ps

    cpath = Path(dataset_dir) / "circuits" / f"{sample.doc_id}.json"
    cdata = json.loads(cpath.read_text(encoding="utf-8"))
    ports = pf.Ports(tuple(sample.inputs), tuple(sample.outputs))
    prog_obj = entries_to_program_json(entries, sample.inputs, sample.outputs)
    program = pf.parse_program(prog_obj, ports)
    res = ps.simulate_program(sample.netlist, program, ports=ports)

    def _rand_mean(key: str, length: int) -> float:
        miss_map = {
            int(L): dict(zip(cdata[f"faults_{key}"], vals))
            for L, vals in (cdata.get(f"miss_{key}") or {}).items()
        }
        if not miss_map:
            return 0.0
        miss = ps.interpolate_miss(miss_map, max(2, length))
        return 1.0 - sum(miss.values()) / max(1, len(miss))

    rand_sa = _rand_mean("sa", max(2, program.cycles))
    rand_tf = _rand_mean("tf", max(2, program.cycles))
    return {
        "c_sa": float(res.c_sa),
        "c_tf": float(res.c_tf),
        "combined": 0.5 * (float(res.c_sa) + float(res.c_tf)),
        "cycles": int(program.cycles),
        "redundant_cycles": int(res.redundant_cycles()),
        "random_sa_at_L": float(rand_sa),
        "random_tf_at_L": float(rand_tf),
        "excess_over_random": 0.5 * ((float(res.c_sa) - rand_sa) + (float(res.c_tf) - rand_tf)),
    }


def generate_random_program(sample: ProgramCircuitSample, rng: random.Random) -> List[Dict[str, Any]]:
    pairs = max(1, sample.ref_cycles // 2)
    entries = []
    for _ in range(pairs):
        v0 = {n: rng.randint(0, 1) for n in sample.inputs}
        v1 = {n: rng.randint(0, 1) for n in sample.inputs}
        entries.append({"type": "tf", "v0": v0, "v1": v1})
    return entries


def generate_explicit_loop_A(
    model: Any,
    sample: ProgramCircuitSample,
    compiled: Any,
    gate_funcs: Dict[str, Any],
    device: torch.device,
    rng: random.Random,
    max_pairs: int = 0,
) -> List[Dict[str, Any]]:
    """Baseline: fault-by-fault Model A with live fault dropping, packed into T0->T1 pairs."""
    from atpgllm.graph.fault_context import attach_atpg_context
    from atpgllm.graph.scripts import retest_hints as rh

    cand_nets = sorted(sample.parsed.net_drivers.keys())
    uncovered: List[Tuple[int, str]] = [(sa, net) for net in cand_nets for sa in (0, 1)]
    uncovered_set = set(uncovered)
    budget = max_pairs if max_pairs > 0 else max(1, sample.ref_cycles // 2)

    vectors: List[Dict[str, Any]] = []
    tried = 0
    max_tries = max(2 * budget + 8, 24)
    for sa, net in uncovered:
        if len(vectors) >= 2 * budget or tried >= max_tries:
            break
        if (sa, net) not in uncovered_set:
            continue
        tried += 1
        g = sample.graph.clone()
        record = {
            "netlist": sample.netlist,
            "fault": f"sa{sa} {net}",
            "input_vector": {n: "x" for n in sample.inputs},
        }
        try:
            attach_atpg_context(g, sample.parsed, gate_funcs, record)
        except Exception:
            continue
        hint, _ = rh.decode(model, g, device)
        # Fill don't-cares randomly so pairs also excite transition faults
        vec = {n: (hint[n] if n in hint else rng.randint(0, 1)) for n in sample.inputs}
        det = fast_detect_pair_sa_tf(compiled, cand_nets, sample.outputs, vec, None)
        newly = {(0, n) for n in det["sa0"]} | {(1, n) for n in det["sa1"]}
        if newly & uncovered_set:
            uncovered_set -= newly
            vectors.append(vec)

    # Pad to even count for T0->T1 transition pairs
    while len(vectors) < 2:
        vectors.append({n: rng.randint(0, 1) for n in sample.inputs})
    if len(vectors) % 2 == 1:
        vectors.append({n: rng.randint(0, 1) for n in sample.inputs})

    entries = [
        {"type": "tf", "v0": vectors[i], "v1": vectors[i + 1]}
        for i in range(0, len(vectors), 2)
    ]
    return entries


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--method", required=True, choices=("random", "explicit_loop_A", "hybrid", "neural_mem"))
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--programs", required=True)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--dataset-v1", default="../data/freeset/dataset-test-program-v1", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--use-tetramax", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0, help="Override max entries per circuit (0 = 1.5*L_ref/2).")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.environ.setdefault("FAULT_SIM_BACKEND", "fast")
    from atpgllm.training.tools import simulation_model

    device = torch.device(args.device)
    gate_funcs = json.loads(Path(DEFAULT_SIM_CONFIG).read_text(encoding="utf-8"))["gate_funcs"]
    rows = load_program_split(args.programs, args.split, limit=args.limit)

    model = None
    vocab = GateAttributeVocab(gate_funcs, state_cells=True)
    if args.method == "explicit_loop_A":
        from atpgllm.graph.scripts import retest_hints as rh

        model, vocab = rh.load_graph_model(args.checkpoint, device)
    elif args.method == "hybrid":
        from atpgllm.graph.prog_hybrid import load_hybrid_checkpoint

        model, vocab = load_hybrid_checkpoint(args.checkpoint, device)
    elif args.method == "neural_mem":
        from atpgllm.graph.prog_neural_mem import load_neural_mem_checkpoint

        model, vocab = load_neural_mem_checkpoint(args.checkpoint, device)

    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    results: List[dict] = []

    with (args.out / "programs.jsonl").open("w", encoding="utf-8") as fh:
        for i, row in enumerate(rows):
            sample = build_program_sample(row, gate_funcs, vocab)
            if sample is None:
                continue
            compiled = simulation_model(sample.netlist)
            t0 = time.perf_counter()
            max_entries = args.max_steps if args.max_steps > 0 else max(4, int(1.5 * max(2, sample.ref_cycles // 2)))

            if args.method == "random":
                entries = generate_random_program(sample, rng)
            elif args.method == "explicit_loop_A":
                entries = generate_explicit_loop_A(model, sample, compiled, gate_funcs, device, rng)
            elif args.method == "hybrid":
                entries = model.generate_program(sample, compiled, max_steps=max_entries, device=device)
            elif args.method == "neural_mem":
                entries = model.generate_program(sample, compiled, max_steps=max_entries, device=device)
            sec = time.perf_counter() - t0

            fast = grade_program_fast(compiled, sample, entries)
            rec: Dict[str, Any] = {
                "doc_id": sample.doc_id,
                "ref_cycles": sample.ref_cycles,
                "L_compact": sample.L_compact,
                "ref_sa_cov": sample.ref_sa_cov,
                "ref_tf_cov": sample.ref_tf_cov,
                "sec": round(sec, 4),
                **fast,
                "cycles_ratio": fast["cycles"] / max(1, sample.ref_cycles),
            }
            if args.use_tetramax:
                try:
                    tmax = grade_program_tetramax(sample, entries, args.dataset_v1)
                    rec.update(tmax)
                    rec["cycles_ratio"] = tmax["cycles"] / max(1, sample.ref_cycles)
                except Exception as exc:
                    rec["tetramax_error"] = str(exc)
            results.append(rec)
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
            if (i + 1) % 25 == 0 or (i + 1) == len(rows):
                fh.flush()
                print(f"[eval_implicit {args.method}] {i + 1}/{len(rows)} circuits", flush=True)

    n = max(1, len(results))
    summary: Dict[str, Any] = {
        "method": args.method,
        "split": args.split,
        "circuits": len(results),
        "mean_fast_c_sa": sum(r["fast_c_sa"] for r in results) / n,
        "mean_fast_c_tf": sum(r["fast_c_tf"] for r in results) / n,
        "mean_fast_combined": sum(r["fast_combined"] for r in results) / n,
        "mean_cycles": sum(r["cycles"] for r in results) / n,
        "mean_cycles_ratio": sum(r["cycles_ratio"] for r in results) / n,
        "sec_per_circuit": sum(r["sec"] for r in results) / n,
    }
    tmax_rows = [r for r in results if "c_sa" in r]
    if tmax_rows:
        m = len(tmax_rows)
        summary["tetramax_circuits"] = m
        summary["mean_c_sa"] = sum(r["c_sa"] for r in tmax_rows) / m
        summary["mean_c_tf"] = sum(r["c_tf"] for r in tmax_rows) / m
        summary["mean_combined_cov"] = sum(r["combined"] for r in tmax_rows) / m
        summary["mean_excess_over_random"] = sum(r["excess_over_random"] for r in tmax_rows) / m

    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
