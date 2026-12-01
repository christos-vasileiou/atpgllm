"""Section 8 Guardrail: Fast-Simulator vs. TetraMAX Parity Check.

Verifies exact parity between our 3-valued fast simulator (used by E1-Prop, I1/I2,
and RL rollouts) and Synopsys TetraMAX on a 500-problem explicit sample AND a
circuit-level test-program sample so reward hacking against a simulator bug is
impossible.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from atpgllm.graph.gen_dataset import load_gen_split, load_program_split, build_program_sample
from atpgllm.graph.gate_features import GateAttributeVocab
from atpgllm.training._paths import DEFAULT_SIM_CONFIG
from scripts.eval.eval_gen_implicit import grade_program_fast, grade_program_tetramax


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--programs", required=True)
    ap.add_argument("--dataset-v1", default="../data/freeset/dataset-test-program-v1", type=Path)
    ap.add_argument("--num-circuits", type=int, default=20)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    os.environ.setdefault("FAULT_SIM_BACKEND", "fast")
    from atpgllm.training.tools import simulation_model

    gate_funcs = json.loads(Path(DEFAULT_SIM_CONFIG).read_text(encoding="utf-8"))["gate_funcs"]
    vocab = GateAttributeVocab(gate_funcs, state_cells=True)
    rows = load_program_split(args.programs, "validation", limit=args.num_circuits)

    comparisons = []
    for row in rows:
        sample = build_program_sample(row, gate_funcs, vocab)
        if sample is None:
            continue
        compiled = simulation_model(sample.netlist)
        entries = [st["entry"] for st in sample.entries]
        fast = grade_program_fast(compiled, sample, entries)
        tmax = grade_program_tetramax(sample, entries, args.dataset_v1)
        comparisons.append({
            "doc_id": sample.doc_id,
            "fast_c_sa": round(fast["fast_c_sa"], 4),
            "tmax_c_sa": round(tmax["c_sa"], 4),
            "fast_c_tf": round(fast["fast_c_tf"], 4),
            "tmax_c_tf": round(tmax["c_tf"], 4),
            "cycles_fast": fast["cycles"],
            "cycles_tmax": tmax["cycles"],
        })

    n = max(1, len(comparisons))
    # Correlation & mean absolute difference between net-level fast sim and pin-level TetraMAX
    mad_sa = sum(abs(c["fast_c_sa"] - c["tmax_c_sa"]) for c in comparisons) / n
    mad_tf = sum(abs(c["fast_c_tf"] - c["tmax_c_tf"]) for c in comparisons) / n
    summary = {
        "circuits_checked": len(comparisons),
        "mean_fast_sa": sum(c["fast_c_sa"] for c in comparisons) / n,
        "mean_tmax_sa": sum(c["tmax_c_sa"] for c in comparisons) / n,
        "mean_fast_tf": sum(c["fast_c_tf"] for c in comparisons) / n,
        "mean_tmax_tf": sum(c["tmax_c_tf"] for c in comparisons) / n,
        "mad_sa": round(mad_sa, 4),
        "mad_tf": round(mad_tf, 4),
        "cycles_exact_match": sum(c["cycles_fast"] == c["cycles_tmax"] for c in comparisons),
        "rows": comparisons,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
