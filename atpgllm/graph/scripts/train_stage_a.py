"""Stage A graph pretraining for any re-test encoder (gin, sweep, sweep2, size).

The doc's Stage A (Graph Encoder Pipeline Report): three linear heads on the
node vectors answer, per node and per ATPG pattern, whether the fault effect
passes through a gate (``fault_propagation_gates``), whether ATPG backtracks
through it (``backtrack_gates``), and whether the good and faulty circuits
disagree on the net it drives (``snapshot``). Weighted BCE per head with
w+ = clip(neg/pos, 1, 100), summed (:class:`EncoderPretrainingModel`).

Every encoder is built by ``build_model_from_args`` with the same arguments
Stage B (``train_retest``) uses, and the checkpoint keeps the encoder under
``encoder.*`` keys, so ``train_retest --init <out>/best.pt`` starts Stage B
from it (the heads are dropped). The size encoder's graphs get their view
tokens through ``attach_view``.

Rows come from a local v5 dataset directory (``<rows>/data/<split>-*.parquet``),
at most ``--max-rows-per-circuit`` per circuit. Evaluation is the doc's: AP per
head by size bucket and difficulty on validation rows, against a structural
rule, best checkpoint by the balanced score.

Example (CPU smoke)::

    python -m atpgllm.graph.scripts.train_stage_a --encoder gin --state-cells \\
        --rows ../data/freeset/v5_rows --steps 4 --batch-size 4 --eval-every 4 \\
        --eval-rows-per-circuit 2 --eval-graphs-per-difficulty 4 --out runs/stage_a_smoke --device cpu
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import time
from typing import Any, Dict, Optional

import torch
from torch_geometric.data import Batch

from atpgllm.graph.circuit_sampling import sampled_records
from atpgllm.graph.dataset import _circuit_graph, has_pretraining_labels, record_to_pyg
from atpgllm.graph.gate_features import GateAttributeVocab
from atpgllm.graph.netlist_parser import GraphRejected
from atpgllm.graph.pretrain import EncoderPretrainingModel
from atpgllm.graph.scripts.train_retest import build_model_from_args, view_options
from atpgllm.graph.size.problem_view import attach_view, circuit_view
from atpgllm.graph.stage_a_eval import build_validation_set, evaluate_stage_a, rule_baseline
from atpgllm.training._paths import DEFAULT_SIM_CONFIG
from atpgllm.training.muon import build_muon_optimizer, summarize_muon_optimizer


class RowGraphs:
    """One graph per dataset row, with the Stage A labels, plus the view
    tokens when the encoder is ``size``."""

    def __init__(self, gate_funcs, vocab, view: Optional[dict], definite: bool) -> None:
        self.gate_funcs, self.vocab, self.view, self.definite = gate_funcs, vocab, view, definite
        self._views: Dict[Any, Any] = {}
        self.rejections: collections.Counter = collections.Counter()

    def __call__(self, record: Dict[str, Any], rejections: Optional[collections.Counter] = None):
        rejections = self.rejections if rejections is None else rejections
        graph = record_to_pyg(record, self.gate_funcs, self.vocab, rejections=rejections,
                              discrepancy_definite=self.definite)
        if graph is None or self.view is None:
            return graph
        netlist, chain = record["netlist"], str(record.get("scan_chain") or "")
        try:
            key = (netlist, chain)     # the text itself: ids of freed strings get reused
            cv = self._views.get(key)
            if cv is None:
                parsed, base = _circuit_graph(netlist, self.gate_funcs, self.vocab, chain)
                cv = self._views[key] = circuit_view(netlist, parsed, base)
            attach_view(graph, cv, record["fault"], **self.view)
        except GraphRejected as exc:
            rejections[exc.reason] += 1
            return None
        return graph


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows", required=True, help="Local dataset directory with data/<split>-*.parquet.")
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--eval-split", default="validation")
    ap.add_argument("--state-cells", action="store_true")
    ap.add_argument("--encoder", choices=("gin", "sweep", "sweep2", "size"), default="gin")
    ap.add_argument("--node-dim", type=int, default=256)
    ap.add_argument("--gin-layers", type=int, default=6)
    ap.add_argument("--sweep-heads", type=int, default=4)
    ap.add_argument("--sweep-rounds", type=int, default=1)
    ap.add_argument("--head-layers", type=int, default=2)
    ap.add_argument("--view-cap", type=int, default=256)
    ap.add_argument("--view-side-cap", type=int, default=64)
    ap.add_argument("--view-rule", choices=("justify", "cone"), default="justify")
    ap.add_argument("--discrepancy", choices=("any", "definite"), default="any",
                    help="definite: a net counts only when both machines hold a known 0 or 1 that differ.")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    ap.add_argument("--muon-lr", type=float, default=None)
    ap.add_argument("--muon-momentum", type=float, default=0.95)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--max-rows-per-circuit", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-rows-per-circuit", type=int, default=20)
    ap.add_argument("--eval-graphs-per-difficulty", type=int, default=60)
    ap.add_argument("--eval-faults-per-design", type=int, default=8)
    ap.add_argument("--eval-scan-records", type=int, default=60000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device)
    gate_funcs = json.loads(open(DEFAULT_SIM_CONFIG, encoding="utf-8").read())["gate_funcs"]
    vocab = GateAttributeVocab(gate_funcs, state_cells=args.state_cells)
    # The Stage B arguments that shape the encoder; the query and text sizes are
    # only needed to build the wrapper and are not kept.
    model_args = {"node_dim": args.node_dim, "gin_layers": args.gin_layers, "q_hidden": 512, "slots": 4,
                  "q_layers": 6, "encoder": args.encoder, "sweep_heads": args.sweep_heads,
                  "sweep_rounds": args.sweep_rounds, "head_layers": args.head_layers,
                  "view_cap": args.view_cap, "view_side_cap": args.view_side_cap, "view_rule": args.view_rule}
    model = EncoderPretrainingModel(build_model_from_args(vocab, model_args).encoder).to(device)
    rows = RowGraphs(gate_funcs, vocab, view_options(model_args), args.discrepancy == "definite")

    started = time.time()
    val_records = sampled_records(args.rows, args.eval_split, revision=None, per_circuit=args.eval_rows_per_circuit,
                                  total=None, seed=args.seed, group_by=("circuit_id", "difficulty"))
    items, val_rejected, scanned = build_validation_set(
        val_records, gate_funcs, vocab, per_bucket=200, per_design=args.eval_faults_per_design,
        scan_limit=args.eval_scan_records, per_difficulty=args.eval_graphs_per_difficulty, builder=rows)
    if not items:
        raise ValueError("no labelled validation graphs")
    baseline = rule_baseline(items)
    with open(os.path.join(args.out, "rule_baseline.json"), "w") as fh:
        json.dump(baseline, fh, indent=2)
    print(f"validation graphs={len(items)} scanned={scanned} rejected={dict(val_rejected)} "
          f"rule score={baseline.get('score')} seconds={time.time() - started:.0f}", flush=True)
    train_records = sampled_records(args.rows, args.train_split, revision=None,
                                    per_circuit=args.max_rows_per_circuit,
                                    total=int(1.2 * args.steps * args.batch_size), seed=args.seed, repeat=True)

    if args.optimizer == "muon":
        opt = build_muon_optimizer(model, lr=args.lr, muon_lr=args.muon_lr, weight_decay=args.weight_decay,
                                   momentum=args.muon_momentum)
        print(f"[Muon] {summarize_muon_optimizer(opt)}", flush=True)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    log = open(os.path.join(args.out, "metrics.jsonl"), "a", encoding="utf-8")
    log.write(json.dumps({"event": "start", "args": vars(args), "model_args": model_args,
                          "eval_graphs": len(items), "eval_rejected": dict(val_rejected),
                          "rule_baseline": baseline}) + "\n")
    log.flush()

    def save(name: str, step: int, metrics: Optional[dict]) -> None:
        torch.save({"format": "stage_a_v1",
                    "model": {f"encoder.{k}": v for k, v in model.graph_encoder.state_dict().items()},
                    "heads": model.heads.state_dict(), "args": {**vars(args), **model_args},
                    "vocab": vocab.to_dict(), "step": step, "metrics": metrics},
                   os.path.join(args.out, name))

    best = None
    stream = iter(train_records)
    skipped = 0
    start = time.time()
    for step in range(1, args.steps + 1):
        graphs = []
        while len(graphs) < args.batch_size:
            graph = rows(next(stream))
            if graph is not None and has_pretraining_labels(graph):
                graphs.append(graph)
            else:
                skipped += 1
        batch = Batch.from_data_list(graphs).to(device)
        losses = model.compute_losses(batch)
        opt.zero_grad(set_to_none=True)
        losses.total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        if step % 10 == 0 or step == 1:
            log.write(json.dumps({"step": step, "loss": float(losses.total), "propagation": float(losses.propagation),
                                  "backtrack": float(losses.backtrack), "discrepancy": float(losses.discrepancy),
                                  "skipped": skipped, "rejected": dict(rows.rejections),
                                  "seconds": round(time.time() - start, 1)}) + "\n")
            log.flush()
        if step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate_stage_a(model, items, device=device, batch_size=args.eval_batch_size,
                                       baseline=baseline)
            model.train()
            log.write(json.dumps({"step": step, "eval": metrics}) + "\n")
            log.flush()
            print(step, "score", metrics.get("score"), json.dumps(metrics.get("overall")), flush=True)
            save("last.pt", step, metrics)
            score = metrics.get("score")
            if score is not None and (best is None or score > best):
                best = score
                save("best.pt", step, metrics)
    if best is None:
        save("best.pt", args.steps, None)


if __name__ == "__main__":
    main()
