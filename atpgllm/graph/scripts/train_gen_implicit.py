"""Unified Track 2 Trainer for Implicit Whole Test-Program Generation (I1 & I2).

Supports two-stage training:
- **Stage 1 (Canonical Supervised Pretraining):** Trains on ``gen_programs_v1``
  (greedy marginal fault-drop order) for ``--sup-epochs`` epochs with AdamW.
  - ``--arch hybrid`` (I1): feeds exact simulator ``uncovered_before_k`` state mask.
  - ``--arch neural_mem`` (I2): feeds ONLY Good-Machine excitation into recurrent
    GRU node memory ``H_k``, with training-only auxiliary ``cov_probe`` BCE loss.
- **Stage 2 (Sequence-Level GDPO RL Compaction):** Rolls out ``--rl-group-size``
  complete test programs per circuit with live fast-simulator fault dropping,
  computes GDPO multi-objective advantages (``sa``, ``tf``, ``lean``, ``compact``),
  and updates the policy for ``--rl-steps`` steps with a KL anchor to Stage 1.

Usage::

    PYTHONPATH=$PWD DATA_PREPROCESSING_ROOT=../data_preprocessing_seq-v5 \\
        python -m atpgllm.graph.scripts.train_gen_implicit \\
        --arch hybrid --programs ../data/freeset/gen_programs_v1 \\
        --sup-epochs 6 --rl-steps 400 --out runs/gen_implicit/I1 --device cuda
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

from atpgllm.graph.gate_features import GateAttributeVocab
from atpgllm.graph.gen_dataset import (
    ProgramCircuitSample,
    build_program_sample,
    load_program_split,
)
from atpgllm.graph.prog_hybrid import HybridProgramGenerator
from atpgllm.graph.prog_neural_mem import NeuralMemoryProgramGenerator
from atpgllm.graph.prog_rl import gdpo_rl_step, score_rolled_program
from atpgllm.training._paths import DEFAULT_SIM_CONFIG


@torch.no_grad()
def evaluate_implicit_val(
    model: torch.nn.Module,
    val_samples: List[ProgramCircuitSample],
    compiled_map: Dict[str, Any],
    device: torch.device,
    *,
    max_circuits: int = 80,
) -> Dict[str, float]:
    model.eval()
    subset = val_samples[:max_circuits]
    sa_list, tf_list, comb_list, cyc_list, ratio_list = [], [], [], [], []
    for sample in subset:
        comp = compiled_map[sample.doc_id]
        max_e = max(4, int(1.5 * max(2, sample.ref_cycles // 2)))
        entries = model.generate_program(sample, comp, max_steps=max_e, device=device)
        sc = score_rolled_program(comp, sample, entries)
        sa_list.append(sc["sa"])
        tf_list.append(sc["tf"])
        comb_list.append(sc["combined"])
        cyc_list.append(sc["cycles"])
        ratio_list.append(sc["cycles"] / max(1, sample.ref_cycles))
    model.train()
    n = max(1, len(subset))
    return {
        "val_circuits": len(subset),
        "val_fast_sa": sum(sa_list) / n,
        "val_fast_tf": sum(tf_list) / n,
        "val_fast_combined": sum(comb_list) / n,
        "val_cycles": sum(cyc_list) / n,
        "val_cycles_ratio": sum(ratio_list) / n,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arch", required=True, choices=("hybrid", "neural_mem"))
    ap.add_argument("--programs", required=True)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=178)
    ap.add_argument("--node-dim", type=int, default=256)
    ap.add_argument("--sweep-heads", type=int, default=4)
    ap.add_argument("--q-hidden", type=int, default=384)
    ap.add_argument("--q-layers", type=int, default=4)
    ap.add_argument("--num-queries", type=int, default=16)
    ap.add_argument("--sup-epochs", type=int, default=6)
    ap.add_argument("--sup-lr", type=float, default=2e-4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-steps-per-circuit", type=int, default=20)
    ap.add_argument("--probe-weight", type=float, default=0.5)
    ap.add_argument("--rl-steps", type=int, default=400)
    ap.add_argument("--rl-lr", type=float, default=2e-5)
    ap.add_argument("--rl-group-size", type=int, default=6)
    ap.add_argument("--rl-temp", type=float, default=0.85)
    ap.add_argument("--kl-coef", type=float, default=0.05)
    ap.add_argument("--ar-v0", action="store_true", help="Conditioned joint autoregressive v0 pointer decoder.")
    ap.add_argument("--init-explicit-ckpt", default="", help="Optional explicit SweepEncoder checkpoint to warm-start FaultFreeProgramTrunk.")
    ap.add_argument("--init-stage1", default="", help="Optional Stage 1 checkpoint to start RL directly.")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.environ.setdefault("FAULT_SIM_BACKEND", "fast")
    from atpgllm.training.tools import simulation_model

    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)
    gate_funcs = json.loads(Path(DEFAULT_SIM_CONFIG).read_text(encoding="utf-8"))["gate_funcs"]
    vocab = GateAttributeVocab(gate_funcs, state_cells=True)

    train_rows = load_program_split(args.programs, "train", limit=args.max_train)
    val_rows = load_program_split(args.programs, "validation", limit=args.max_val)

    train_samples = [s for s in (build_program_sample(r, gate_funcs, vocab) for r in train_rows) if s is not None]
    val_samples = [s for s in (build_program_sample(r, gate_funcs, vocab) for r in val_rows) if s is not None]
    print(f"[train_gen_implicit {args.arch}] train={len(train_samples)} val={len(val_samples)}", flush=True)

    # Pre-compile fast simulator netlists for val + train
    compiled_map: Dict[str, Any] = {}
    for s in train_samples + val_samples:
        if s.doc_id not in compiled_map:
            compiled_map[s.doc_id] = simulation_model(s.netlist)

    if args.arch == "hybrid":
        model = HybridProgramGenerator(
            vocab,
            node_dim=args.node_dim,
            heads=args.sweep_heads,
            q_hidden=args.q_hidden,
            q_layers=args.q_layers,
            num_queries=args.num_queries,
            ar_v0=args.ar_v0,
        ).to(device)
        if args.init_explicit_ckpt and not args.init_stage1:
            report = model.init_from_explicit_checkpoint(args.init_explicit_ckpt)
            print(
                f"[Explicit->Implicit transfer] loaded={report['loaded']} sliced={report['sliced']} "
                f"skipped={len(report['skipped'])} from {args.init_explicit_ckpt}",
                flush=True,
            )
    else:
        model = NeuralMemoryProgramGenerator(
            vocab,
            node_dim=args.node_dim,
            heads=args.sweep_heads,
            q_hidden=args.q_hidden,
            q_layers=args.q_layers,
            num_queries=args.num_queries,
        ).to(device)

    args.out.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out / "metrics.jsonl"
    rng = random.Random(args.seed)

    def _save(name: str, extra: dict) -> None:
        torch.save(
            {"args": vars(args), "vocab": vocab.to_dict(), "model": model.state_dict(), **extra},
            args.out / name,
        )

    # ---------------- Stage 1: Canonical Supervised Pretraining ----------------
    if args.init_stage1:
        ckpt = torch.load(args.init_stage1, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"], strict=True)
        print(f"[Stage 1] loaded checkpoint from {args.init_stage1}", flush=True)
    elif args.sup_epochs > 0:
        opt = torch.optim.AdamW(model.parameters(), lr=args.sup_lr, weight_decay=1e-2)
        total_updates = max(1, (args.sup_epochs * len(train_samples)) // max(1, args.grad_accum))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_updates, eta_min=args.sup_lr * 0.05)

        best_s1 = -1.0
        for epoch in range(1, args.sup_epochs + 1):
            t0 = time.time()
            order = list(range(len(train_samples)))
            rng.shuffle(order)
            model.train()
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for idx_i, s_idx in enumerate(order, start=1):
                sample = train_samples[s_idx]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    if args.arch == "hybrid":
                        losses = model.compute_supervised_loss(
                            sample, device, max_steps_per_circuit=args.max_steps_per_circuit
                        )
                    else:
                        losses = model.compute_supervised_loss(
                            sample, compiled_map[sample.doc_id], device,
                            max_steps_per_circuit=args.max_steps_per_circuit,
                            probe_weight=args.probe_weight,
                        )
                (losses["loss"] / args.grad_accum).backward()
                loss_sum += float(losses["loss"].item())
                if idx_i % args.grad_accum == 0 or idx_i == len(order):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                if idx_i % 500 == 0:
                    print(f"  [Stage 1 ep {epoch}] {idx_i}/{len(order)} circuits, loss={loss_sum / idx_i:.4f} ({time.time() - t0:.1f}s)", flush=True)

            val_m = evaluate_implicit_val(model, val_samples, compiled_map, device, max_circuits=min(100, len(val_samples)))
            rec = {
                "stage": "supervised",
                "epoch": epoch,
                "train_loss": round(loss_sum / max(1, len(order)), 4),
                "elapsed_s": round(time.time() - t0, 1),
                **val_m,
            }
            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(f"[Stage 1 ep {epoch}/{args.sup_epochs}] {rec}", flush=True)
            _save("stage1_last.pt", {"stage": "supervised", "epoch": epoch, "val_metrics": val_m})
            score = val_m["val_fast_combined"] - 0.05 * max(0.0, val_m["val_cycles_ratio"] - 1.0)
            if score > best_s1:
                best_s1 = score
                _save("stage1_best.pt", {"stage": "supervised", "epoch": epoch, "val_metrics": val_m})

        # Reload best Stage 1 before Stage 2 RL
        if (args.out / "stage1_best.pt").exists():
            model.load_state_dict(torch.load(args.out / "stage1_best.pt", map_location=device, weights_only=False)["model"])

    # ---------------- Stage 2: Sequence-Level GDPO RL Compaction ----------------
    if args.rl_steps > 0:
        rl_opt = torch.optim.AdamW(model.parameters(), lr=args.rl_lr, weight_decay=0.0)
        best_rl = -1.0
        val_m0 = evaluate_implicit_val(model, val_samples, compiled_map, device, max_circuits=min(100, len(val_samples)))
        best_rl = val_m0["val_fast_combined"] - 0.08 * max(0.0, val_m0["val_cycles_ratio"] - 1.0)
        _save("best.pt", {"stage": "rl", "rl_step": 0, "val_metrics": val_m0})
        print(f"[Stage 2 RL start] {val_m0}", flush=True)

        eval_every = max(50, args.rl_steps // 4)
        for rl_step in range(1, args.rl_steps + 1):
            sample = train_samples[rng.randrange(len(train_samples))]
            max_e = max(4, min(args.max_steps_per_circuit, int(1.3 * max(2, sample.ref_cycles // 2))))
            stats = gdpo_rl_step(
                model,
                None,
                sample,
                compiled_map[sample.doc_id],
                rl_opt,
                group_size=args.rl_group_size,
                max_steps=max_e,
                temperature=args.rl_temp,
                kl_coef=args.kl_coef,
                device=device,
            )
            if rl_step % 25 == 0 or rl_step == 1:
                print(f"[RL step {rl_step:4d}/{args.rl_steps}] { {k: round(v, 4) for k, v in stats.items()} }", flush=True)

            if rl_step % eval_every == 0 or rl_step == args.rl_steps:
                val_m = evaluate_implicit_val(model, val_samples, compiled_map, device, max_circuits=min(100, len(val_samples)))
                rec = {"stage": "rl", "rl_step": rl_step, **val_m}
                with metrics_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(f"[RL EVAL step {rl_step}] {rec}", flush=True)
                _save("last.pt", {"stage": "rl", "rl_step": rl_step, "val_metrics": val_m})
                score = val_m["val_fast_combined"] - 0.08 * max(0.0, val_m["val_cycles_ratio"] - 1.0)
                if score > best_rl:
                    best_rl = score
                    _save("best.pt", {"stage": "rl", "rl_step": rl_step, "val_metrics": val_m})
                    print(f"  -> new RL best.pt (score={best_rl:.4f})", flush=True)
    else:
        if (args.out / "stage1_best.pt").exists():
            payload = torch.load(args.out / "stage1_best.pt", map_location="cpu", weights_only=False)
            torch.save(payload, args.out / "best.pt")


if __name__ == "__main__":
    main()
