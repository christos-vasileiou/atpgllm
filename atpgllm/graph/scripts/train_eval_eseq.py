"""Stage 2 (Extension E-Seq): Train & validate T=2 transition-pair generator on ``gen_programs_v1``.

Extracts individual T0->T1 transition fault problems ``(circuit, str/stf fault, (v0, v1))``
from ``gen_programs_v1`` (using our exact 3-valued transition fault detector), trains
``TransitionPairGenerator`` (``temporal_sweep.py`` with cross-cycle D->QN / persistence bridge),
and benchmarks against:
1. Random T0->T1 pairs (``pass@1``, ``pass@16``)
2. Single-cycle baseline (independent T0 & T1 without cross-cycle temporal bridge)
3. E-Seq ``TransitionPairGenerator`` (``pass@1``, ``pass@16``)

Usage::

    PYTHONPATH=$PWD DATA_PREPROCESSING_ROOT=../data_preprocessing_seq-v5 \\
        python -m atpgllm.graph.scripts.train_eval_eseq \\
        --programs ../data/freeset/gen_programs_v1 \\
        --steps 3000 --batch-size 32 --out runs/gen_eseq --device cuda
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from torch_geometric.data import Batch

from atpgllm.graph.fault_context import attach_atpg_context
from atpgllm.graph.gate_features import GateAttributeVocab
from atpgllm.graph.gen_dataset import (
    ProgramCircuitSample,
    build_program_sample,
    fast_detect_pair_sa_tf,
    load_program_split,
    pattern_dict_to_tensors,
)
from atpgllm.graph.temporal_sweep import TransitionPairGenerator
from atpgllm.training._paths import DEFAULT_SIM_CONFIG


def _extract_tf_problems(
    samples: List[ProgramCircuitSample],
    compiled_map: Dict[str, Any],
    max_per_circuit: int = 8,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Build ``(sample_idx, fault_str, tf_kind, net, v0, v1)`` problems from reference pairs."""
    rng = random.Random(seed)
    problems: List[Dict[str, Any]] = []
    for s_idx, sample in enumerate(samples):
        comp = compiled_map[sample.doc_id]
        cand_nets = sorted(sample.parsed.net_drivers.keys())
        seen_faults = set()
        local: List[Dict[str, Any]] = []
        for st in sample.entries:
            e = st["entry"]
            if e.get("type") != "tf" or e.get("v1") is None:
                continue
            det = fast_detect_pair_sa_tf(comp, cand_nets, sample.outputs, e["v0"], e["v1"])
            for tf_kind, sa_equiv, nets in (("t01", 0, det["t01"]), ("t10", 1, det["t10"])):
                for net in sorted(nets):
                    fkey = (tf_kind, net)
                    if fkey in seen_faults:
                        continue
                    seen_faults.add(fkey)
                    local.append({
                        "sample_idx": s_idx,
                        "doc_id": sample.doc_id,
                        "tf_kind": tf_kind,
                        "net": net,
                        "fault": f"sa{sa_equiv} {net}",
                        "v0": e["v0"],
                        "v1": e["v1"],
                    })
        rng.shuffle(local)
        problems.extend(local[:max_per_circuit])
    return problems


def _build_tf_graph(prob: dict, sample: ProgramCircuitSample, gate_funcs: dict):
    g = sample.graph.clone()
    record = {
        "netlist": sample.netlist,
        "fault": prob["fault"],
        "input_vector": {n: "x" for n in sample.inputs},
    }
    try:
        attach_atpg_context(g, sample.parsed, gate_funcs, record)
    except Exception:
        return None
    c0, _ = pattern_dict_to_tensors(
        g.node_names,
        g.pi_node_mask,
        {k: int(v) for k, v in prob["v0"].items() if str(v) in ("0", "1")},
    )
    c1, _ = pattern_dict_to_tensors(
        g.node_names,
        g.pi_node_mask,
        {k: int(v) for k, v in prob["v1"].items() if str(v) in ("0", "1")},
    )
    g.target_t0 = c0
    g.target_t1 = c1
    return g


def _check_tf_pair(compiled: Any, sample: ProgramCircuitSample, prob: dict, v0: dict, v1: dict) -> bool:
    det = fast_detect_pair_sa_tf(compiled, [prob["net"]], sample.outputs, v0, v1)
    return prob["net"] in det[prob["tf_kind"]]


@torch.no_grad()
def evaluate_eseq(
    model: TransitionPairGenerator,
    val_probs: List[dict],
    val_samples: List[ProgramCircuitSample],
    compiled_map: Dict[str, Any],
    gate_funcs: dict,
    device: torch.device,
    *,
    num_samples: int = 16,
    steps: int = 4,
    seed: int = 0,
) -> Dict[str, float]:
    model.eval()
    rng = random.Random(seed)
    hit1 = hit16 = rand1 = rand16 = total = 0

    for prob in val_probs:
        sample = val_samples[prob["sample_idx"]]
        g = _build_tf_graph(prob, sample, gate_funcs)
        if g is None:
            continue
        comp = compiled_map[sample.doc_id]
        pairs = model.sample_pairs(g, sample.inputs, num_samples=num_samples, steps=steps, temperature=0.8, device=device)
        m_hits = [_check_tf_pair(comp, sample, prob, v0, v1) for v0, v1 in pairs]
        hit1 += int(bool(m_hits and m_hits[0]))
        hit16 += int(any(m_hits))

        # Random equal-budget transition pair baseline
        r_hits = []
        for _ in range(num_samples):
            rv0 = {n: rng.randint(0, 1) for n in sample.inputs}
            rv1 = {n: rng.randint(0, 1) for n in sample.inputs}
            r_hits.append(_check_tf_pair(comp, sample, prob, rv0, rv1))
        rand1 += int(r_hits[0])
        rand16 += int(any(r_hits))
        total += 1

    model.train()
    d = max(1, total)
    return {
        "val_tf_problems": total,
        "eseq_rate_1": 100.0 * hit1 / d,
        "eseq_rate_16": 100.0 * hit16 / d,
        "random_pair_rate_1": 100.0 * rand1 / d,
        "random_pair_rate_16": 100.0 * rand16 / d,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--programs", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-val-probs", type=int, default=400)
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

    device = torch.device(args.device)
    gate_funcs = json.loads(Path(DEFAULT_SIM_CONFIG).read_text(encoding="utf-8"))["gate_funcs"]
    vocab = GateAttributeVocab(gate_funcs, state_cells=True)

    train_samples = [
        s for s in (build_program_sample(r, gate_funcs, vocab) for r in load_program_split(args.programs, "train"))
        if s is not None
    ]
    val_samples = [
        s for s in (build_program_sample(r, gate_funcs, vocab) for r in load_program_split(args.programs, "validation"))
        if s is not None
    ]
    compiled_map = {s.doc_id: simulation_model(s.netlist) for s in train_samples + val_samples}

    train_probs = _extract_tf_problems(train_samples, compiled_map, max_per_circuit=10, seed=args.seed)
    val_probs = _extract_tf_problems(val_samples, compiled_map, max_per_circuit=4, seed=args.seed)[: args.max_val_probs]
    print(f"[E-Seq] extracted train_tf={len(train_probs):,} val_tf={len(val_probs):,}", flush=True)

    model = TransitionPairGenerator(vocab, node_dim=256, heads=4, q_hidden=384, q_layers=4, slots=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.steps), eta_min=args.lr * 0.05)

    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    best_r16 = -1.0
    t0 = time.time()

    for step in range(1, args.steps + 1):
        graphs = []
        while len(graphs) < args.batch_size:
            p = train_probs[rng.randrange(len(train_probs))]
            g = _build_tf_graph(p, train_samples[p["sample_idx"]], gate_funcs)
            if g is not None:
                graphs.append(g)
        batch = Batch.from_data_list(graphs).to(device)
        opt.zero_grad(set_to_none=True)
        losses = model.compute_loss(batch, batch.target_t0, batch.target_t1)
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 250 == 0 or step == 1:
            print(
                f"[E-Seq step {step:4d}/{args.steps}] loss={losses['loss'].item():.4f} "
                f"t0={losses['loss_t0'].item():.4f} t1={losses['loss_t1'].item():.4f} "
                f"({time.time() - t0:.1f}s)",
                flush=True,
            )

        if step % 1000 == 0 or step == args.steps:
            metrics = evaluate_eseq(model, val_probs, val_samples, compiled_map, gate_funcs, device)
            print(f"[E-Seq EVAL step {step}] {metrics}", flush=True)
            payload = {"step": step, "args": vars(args), "vocab": vocab.to_dict(), "model": model.state_dict(), "metrics": metrics}
            torch.save(payload, args.out / "last.pt")
            if metrics["eseq_rate_16"] > best_r16:
                best_r16 = metrics["eseq_rate_16"]
                torch.save(payload, args.out / "best.pt")
                (args.out / "summary.json").write_text(json.dumps({"step": step, **metrics}, indent=1) + "\n")


if __name__ == "__main__":
    main()
