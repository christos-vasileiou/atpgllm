"""Unified Track 1 Trainer for Explicit Generative Graph ATPG (Designs E1, E2, E3).

Shared controlled protocol (Section 2 of ``generative_graph_atpg_plan.md``):
- Backbone: ``SweepEncoder`` (``node_dim=256``, ``heads=4``, ``rounds=1``, ``state_cells=True``,
  ``q_hidden=512``, ``q_layers=6``, ``slots=4``), optional ``--local-features``.
- Optimizer: ``AdamW(lr=1e-4)``, ``steps=20000``, ``batch_size=64``, ``seed=42``, from scratch.
- Individual-pattern sampling: every step samples ONE valid minimal-care pattern
  ``x^(j) ~ Uniform(pattern_list)`` per problem (zero mode averaging in targets).
- Periodic validation computes real fast-simulator detection (``rate_1`` and ``rate_16``)
  on a fixed validation slice so ``best.pt`` is selected by actual detection quality.

Usage::

    PYTHONPATH=$PWD DATA_PREPROCESSING_ROOT=../data_preprocessing_seq-v5 \\
        python -m atpgllm.graph.scripts.train_gen_explicit \\
        --arch diffusion --labels ../data/freeset/gen_labels_v5 \\
        --steps 20000 --batch-size 64 --out runs/gen_explicit/E1 --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch_geometric.data import Batch

from atpgllm.graph.gate_features import GateAttributeVocab
from atpgllm.graph.gen_ar import build_ar_from_args
from atpgllm.graph.gen_cvae import build_cvae_from_args
from atpgllm.graph.gen_dataset import GenProblemGraphs, load_gen_split
from atpgllm.graph.gen_diffusion import (
    attach_prop_conditioning,
    build_diffusion_from_args,
    sample_diffusion_mask,
)
from atpgllm.training._paths import DEFAULT_SIM_CONFIG
from atpgllm.training.muon import build_muon_optimizer, summarize_muon_optimizer


def _simulate_fast(sim_model: Any, vector: dict, fault: str, outputs: list) -> bool:
    from atpgllm.training.tool_feedback import read_snapshot
    from atpgllm.training.tools import run_fault_simulation

    expected = {name: "x" for name in outputs}
    snap = run_fault_simulation(dict(vector), expected, fault, model=sim_model)
    if "error" in snap.columns:
        return False
    return bool(read_snapshot(snap[["Good Machine", "Bad Machine"]].to_json(), fault, outputs).detected)


def build_model(vocab: GateAttributeVocab, args: argparse.Namespace):
    if args.arch == "diffusion":
        return build_diffusion_from_args(vocab, args)
    if args.arch == "ar":
        return build_ar_from_args(vocab, args)
    if args.arch == "cvae":
        return build_cvae_from_args(vocab, args)
    raise ValueError(f"Unknown arch {args.arch!r}")


@torch.no_grad()
def eval_detection_slice(
    model,
    val_problems: List[dict],
    val_builder: GenProblemGraphs,
    val_circuits: Dict[str, dict],
    sims: Dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate real fast-simulator detection (``rate_1``, ``rate_16``, diversity) on val slice."""
    os.environ.setdefault("FAULT_SIM_BACKEND", "fast")
    from atpgllm.training.tools import simulation_model

    model.eval()
    hit1 = hit16 = mm_hit1 = mm_hit16 = mm_n = n = 0
    uniq_sum = 0
    for prob in val_problems:
        g = val_builder.build(prob, pattern_index=0)
        if g is None:
            continue
        key = prob["netlist_key"]
        if key not in sims:
            sims[key] = simulation_model(val_circuits[key]["netlist"])
        sim_model = sims[key]
        inputs = list(prob["inputs"])
        outputs = list(prob["outputs"])

        if args.arch == "diffusion":
            parsed = val_builder.base_graph(key)[0] if args.prop_cond else None
            vecs = model.sample_vectors(
                g,
                inputs,
                num_samples=args.eval_attempts,
                steps=args.diff_steps,
                temperature=0.8,
                device=device,
                compiled=sim_model if args.prop_cond else None,
                parsed=parsed,
            )
        elif args.arch == "ar":
            vecs = model.sample_vectors(
                g,
                inputs,
                num_samples=args.eval_attempts,
                mode="sample",
                temperature=0.8,
                device=device,
            )
        elif args.arch == "cvae":
            vecs = model.sample_vectors(
                g,
                inputs,
                num_samples=args.eval_attempts,
                temperature=1.0,
                device=device,
            )
        else:
            raise ValueError(args.arch)

        hits = [_simulate_fast(sim_model, v, prob["fault"], outputs) for v in vecs]
        h1 = bool(hits and hits[0])
        h16 = any(hits)
        hit1 += int(h1)
        hit16 += int(h16)
        n += 1
        uniq_sum += len({tuple(str(v.get(p, "x")) for p in inputs) for v in vecs})
        if prob.get("unique_patterns", 1) >= 2 and prob.get("mode_disagreement", 0) >= 2:
            mm_hit1 += int(h1)
            mm_hit16 += int(h16)
            mm_n += 1

    model.train()
    return {
        "val_n": n,
        "val_rate_1": 100.0 * hit1 / max(1, n),
        "val_rate_16": 100.0 * hit16 / max(1, n),
        "val_mm_rate_1": 100.0 * mm_hit1 / max(1, mm_n) if mm_n else 0.0,
        "val_mm_rate_16": 100.0 * mm_hit16 / max(1, mm_n) if mm_n else 0.0,
        "val_unique_16": uniq_sum / max(1, n),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arch", required=True, choices=("diffusion", "ar", "cvae"))
    ap.add_argument("--labels", required=True)
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--eval-split", default="validation")
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-eval", type=int, default=400)
    ap.add_argument("--eval-attempts", type=int, default=16)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    ap.add_argument("--muon-lr", type=float, default=None)
    ap.add_argument("--muon-momentum", type=float, default=0.95)
    ap.add_argument("--node-dim", type=int, default=256)
    ap.add_argument("--sweep-heads", type=int, default=4)
    ap.add_argument("--sweep-rounds", type=int, default=1)
    ap.add_argument("--q-hidden", type=int, default=512)
    ap.add_argument("--q-layers", type=int, default=6)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--local-features", action="store_true")
    ap.add_argument("--dual", action="store_true", help="Arm A2: good-machine + fault-injected dual forward sweep.")
    # E1 diffusion options
    ap.add_argument("--prop-cond", action="store_true", help="E1-Prop: 3-valued logic propagation conditioning.")
    ap.add_argument("--diff-steps", type=int, default=4)
    ap.add_argument("--empty-prob", type=float, default=0.20)
    # E2 AR options
    ap.add_argument("--ar-order", choices=("topo", "perm"), default="topo")
    ap.add_argument("--dec-layers", type=int, default=4)
    ap.add_argument("--dec-heads", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=96)
    # E3 CVAE options
    ap.add_argument("--cvae-mode", choices=("cont", "disc"), default="disc")
    ap.add_argument("--latent-dim", type=int, default=64)
    ap.add_argument("--num-modes", type=int, default=16)
    ap.add_argument("--free-bits", type=float, default=0.25)
    ap.add_argument("--kl-warmup", type=int, default=4000)
    ap.add_argument("--max-beta", type=float, default=0.5)
    # Loss weights
    ap.add_argument("--aux-weight", type=float, default=0.5)
    ap.add_argument("--collapse-weight", type=float, default=0.5)
    # Runtime
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.environ.setdefault("FAULT_SIM_BACKEND", "fast")
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)
    gate_funcs = json.loads(Path(DEFAULT_SIM_CONFIG).read_text(encoding="utf-8"))["gate_funcs"]
    vocab = GateAttributeVocab(gate_funcs, state_cells=True)

    t0 = time.time()
    train_problems, train_circuits = load_gen_split(args.labels, args.train_split, limit=args.max_train, seed=args.seed)
    val_problems, val_circuits = load_gen_split(args.labels, args.eval_split, limit=args.max_eval, seed=args.seed)
    print(
        f"[train_gen_explicit {args.arch}] loaded train={len(train_problems):,} ({len(train_circuits)} circuits) "
        f"val={len(val_problems):,} ({len(val_circuits)} circuits) in {time.time() - t0:.1f}s",
        flush=True,
    )

    compute_hops = args.arch == "ar" and args.ar_order == "topo"
    train_builder = GenProblemGraphs(
        train_circuits,
        gate_funcs,
        vocab,
        use_prop=args.prop_cond,
        compute_hops=compute_hops,
        compute_sp=True,
    )
    val_builder = GenProblemGraphs(
        val_circuits,
        gate_funcs,
        vocab,
        use_prop=args.prop_cond,
        compute_hops=compute_hops,
        compute_sp=False,
    )

    # Base circuit graphs are cached lazily on first use (4,782 unique circuits)

    model = build_model(vocab, args).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[train_gen_explicit {args.arch}] params={n_params:,} device={device}", flush=True)

    if args.optimizer == "muon":
        optimizer = build_muon_optimizer(
            model, lr=args.lr, muon_lr=args.muon_lr, weight_decay=args.weight_decay, momentum=args.muon_momentum
        )
        print(f"[Muon] {summarize_muon_optimizer(optimizer)}", flush=True)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if args.optimizer == "muon" and args.muon_lr is not None and args.muon_lr != args.lr:
        # Each group decays to 5% of its own base LR (CosineAnnealingLR's eta_min is absolute).
        total = max(1, args.steps)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda step: 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(step, total) / total)),
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.steps), eta_min=args.lr * 0.05)

    args.out.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out / "metrics.jsonl"
    best_score = -1.0
    rng = random.Random(args.seed)
    val_sims: Dict[str, Any] = {}

    compiled_cache: Dict[str, Any] = {}
    parsed_cache: Dict[str, Any] = {}

    def _next_batch() -> tuple:
        graphs = []
        while len(graphs) < args.batch_size:
            prob = train_problems[rng.randrange(len(train_problems))]
            g = train_builder.build(prob, rng=rng)
            if g is not None:
                graphs.append(g)
                if args.prop_cond:
                    key = g.netlist_key
                    if key not in compiled_cache:
                        compiled_cache[key] = train_builder.compiled_netlist(key)
                        parsed_cache[key] = train_builder.base_graph(key)[0]
        return graphs, Batch.from_data_list(graphs).to(device)

    model.train()
    running: Dict[str, float] = {}
    run_steps = 0
    t_loop = time.time()
    use_bf16 = device.type == "cuda"

    for step in range(1, args.steps + 1):
        graphs, batch = _next_batch()
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            if args.arch == "diffusion":
                masked_pi, assign_feats = sample_diffusion_mask(batch, empty_prob=args.empty_prob)
                if args.prop_cond:
                    assign_feats = attach_prop_conditioning(
                        graphs, masked_pi, assign_feats, batch.batch, compiled_cache, parsed_cache
                    )
                losses = model.compute_losses(batch, masked_pi=masked_pi, assign_feats=assign_feats)
                loss = (
                    losses["denoise"]
                    + args.aux_weight * (losses["care_aux"] + losses["sp"] + losses["path"] + losses["obs"])
                    + args.collapse_weight * losses["anti_collapse"]
                )
            elif args.arch == "ar":
                losses = model.compute_losses(batch)
                loss = (
                    losses["ar_nll"]
                    + args.aux_weight * (losses["sp"] + losses["path"] + losses["obs"])
                    + args.collapse_weight * losses["anti_collapse"]
                )
            elif args.arch == "cvae":
                gumbel_tau = max(0.35, 1.0 - 0.65 * (step / max(1, args.steps)))
                losses = model.compute_losses(
                    batch,
                    step=step,
                    kl_warmup=args.kl_warmup,
                    max_beta=args.max_beta,
                    gumbel_tau=gumbel_tau,
                )
                loss = (
                    losses["care"]
                    + losses["value"]
                    + losses["kl"]
                    + args.aux_weight * (losses["sp"] + losses["path"] + losses["obs"])
                    + args.collapse_weight * losses["anti_collapse"]
                )
            else:
                raise ValueError(args.arch)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        running["loss"] = running.get("loss", 0.0) + float(loss.item())
        for k, v in losses.items():
            running[k] = running.get(k, 0.0) + float(v.item())
        run_steps += 1

        if step % args.log_every == 0 or step == 1:
            avg = {k: round(v / max(1, run_steps), 4) for k, v in running.items()}
            elapsed = time.time() - t_loop
            sps = step / max(1e-3, elapsed)
            print(f"[step {step:5d}/{args.steps}] {sps:.2f} it/s | {avg}", flush=True)
            running.clear()
            run_steps = 0

        if step % args.eval_every == 0 or step == args.steps:
            val_metrics = eval_detection_slice(model, val_problems, val_builder, val_circuits, val_sims, args, device)
            score = 0.5 * val_metrics["val_rate_1"] + 0.5 * val_metrics["val_rate_16"]
            row = {"step": step, "elapsed_s": round(time.time() - t_loop, 1), "score": round(score, 3), **val_metrics}
            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            print(f"[EVAL step {step}] {row}", flush=True)

            payload = {
                "step": step,
                "args": vars(args),
                "vocab": vocab.to_dict(),
                "model": model.state_dict(),
                "val_metrics": val_metrics,
            }
            torch.save(payload, args.out / "last.pt")
            if score > best_score:
                best_score = score
                torch.save(payload, args.out / "best.pt")
                print(f"  -> new best.pt (score={best_score:.3f}, r1={val_metrics['val_rate_1']:.2f}%, r16={val_metrics['val_rate_16']:.2f}%)", flush=True)


if __name__ == "__main__":
    main()
