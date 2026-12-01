"""Design I3: Export Graph-Guided LLM Program Sketches for ``libatpgllm_test-program``.

Runs the trained Track 2 graph program generator (I1 or I2) on every circuit of a split
and writes:
1. ``sketches_<split>.jsonl``: ``{doc_id, sketch, top_entries, fast_sketch_sa, fast_sketch_tf}``
2. ``enriched_prompts_<split>.jsonl``: ``test-program`` direct prompt records with the
   graph sketch injected via ``prog_sketch.inject_graph_sketch`` — ready to feed directly
   into ``libatpgllm_test-program/scripts/program/run_schedule.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from atpgllm.graph.gen_dataset import build_program_sample, load_program_split
from atpgllm.graph.prog_hybrid import load_hybrid_checkpoint
from atpgllm.graph.prog_neural_mem import load_neural_mem_checkpoint
from atpgllm.graph.prog_rl import score_rolled_program
from atpgllm.graph.prog_sketch import build_program_sketch, inject_graph_sketch
from atpgllm.training._paths import DEFAULT_SIM_CONFIG


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arch", choices=("hybrid", "neural_mem"), default="hybrid")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--programs", required=True)
    ap.add_argument("--dataset-v1", default="../data/freeset/dataset-test-program-v1", type=Path)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    os.environ.setdefault("FAULT_SIM_BACKEND", "fast")
    from atpgllm.training.tools import simulation_model

    device = torch.device(args.device)
    gate_funcs = json.loads(Path(DEFAULT_SIM_CONFIG).read_text(encoding="utf-8"))["gate_funcs"]
    if args.arch == "hybrid":
        model, vocab = load_hybrid_checkpoint(args.checkpoint, device)
    else:
        model, vocab = load_neural_mem_checkpoint(args.checkpoint, device)

    rows = load_program_split(args.programs, args.split)
    args.out.mkdir(parents=True, exist_ok=True)
    sketches: dict[str, dict] = {}

    sa_top, tf_top = [], []
    with (args.out / f"sketches_{args.split}.jsonl").open("w", encoding="utf-8") as fh:
        for row in rows:
            sample = build_program_sample(row, gate_funcs, vocab)
            if sample is None:
                continue
            comp = simulation_model(sample.netlist)
            entries = model.generate_program(sample, comp, max_steps=max(args.top_k, 8), device=device)
            sketch = build_program_sketch(sample, entries, comp, top_k=args.top_k)
            sc = score_rolled_program(comp, sample, entries[: args.top_k])
            sa_top.append(sc["sa"])
            tf_top.append(sc["tf"])
            rec = {
                "doc_id": sample.doc_id,
                "sketch": sketch,
                "top_entries": entries[: args.top_k],
                "fast_top_k_sa": round(sc["sa"], 4),
                "fast_top_k_tf": round(sc["tf"], 4),
            }
            sketches[sample.doc_id] = rec
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")

    # Enrich direct prompt records from dataset-test-program-v1
    enriched_count = 0
    seen_docs = set()
    with (args.out / f"enriched_prompts_{args.split}.jsonl").open("w", encoding="utf-8") as fh:
        for shard in sorted((args.dataset_v1 / args.split).glob("*.parquet")):
            for rec in pq.read_table(shard).to_pylist():
                if rec.get("row_kind") != "direct":
                    continue
                doc_id = rec["doc_id"]
                if doc_id in seen_docs or doc_id not in sketches:
                    continue
                seen_docs.add(doc_id)
                enriched = inject_graph_sketch(rec, sketches[doc_id]["sketch"])
                fh.write(json.dumps({"doc_id": doc_id, "user_content": enriched["user_content"], "graph_sketch": enriched["graph_sketch"]}, separators=(",", ":")) + "\n")
                enriched_count += 1

    n = max(1, len(sa_top))
    summary = {
        "arch": args.arch,
        "split": args.split,
        "top_k": args.top_k,
        "circuits": len(sketches),
        "enriched_prompts": enriched_count,
        "mean_top_k_fast_sa": round(sum(sa_top) / n, 4),
        "mean_top_k_fast_tf": round(sum(tf_top) / n, 4),
        "mean_top_k_fast_combined": round(0.5 * (sum(sa_top) + sum(tf_top)) / n, 4),
    }
    (args.out / f"summary_{args.split}.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
