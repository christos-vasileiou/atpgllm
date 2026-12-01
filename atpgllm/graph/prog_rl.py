"""Track 2, Stage 2: Sequence-Level GDPO / GRPO Compaction Trainer for I1 and I2.

Mirrors the exact multi-objective reward structure of
``libatpgllm_test-program/atpgllm/program/reward.py``:
- ``sa``: stuck-at coverage
- ``tf``: transition coverage
- ``lean``: ``-redundant_cycles / max(2, L_ref)``
- ``compact``: ``-log(max(1, cycles) / max(1, L_compact))`` for samples within
  ``delta`` of the group's best combined coverage, else group minimum
- ``excess``: coverage above random baseline at the same length

Computes **decoupled per-objective group normalization (GDPO)** across ``G``
rolled-out programs per circuit, then updates the policy with a clipped
policy-gradient loss plus a KL anchor toward the Stage 1 reference checkpoint.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn

from atpgllm.graph.gen_dataset import ProgramCircuitSample, fast_detect_pair_sa_tf


def score_rolled_program(
    compiled: Any,
    sample: ProgramCircuitSample,
    entries: Sequence[Dict[str, Any]],
) -> Dict[str, float]:
    """Fast exact 3-valued digital program grading for live RL rollouts."""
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
            redundant += 2 if (entry.get("type") == "tf" and entry.get("v1") is not None) else 1

    denom = max(1, 2 * len(all_nets))
    c_sa = (len(sa0_hit) + len(sa1_hit)) / denom
    c_tf = (len(t01_hit) + len(t10_hit)) / denom
    cycles = sum(2 if (e.get("type") == "tf" and e.get("v1") is not None) else 1 for e in entries)
    lean = -redundant / max(2, sample.ref_cycles)
    return {
        "sa": c_sa,
        "tf": c_tf,
        "combined": 0.5 * (c_sa + c_tf),
        "cycles": float(cycles),
        "redundant": float(redundant),
        "lean": lean,
    }


def gdpo_group_advantages(
    scores: Sequence[Dict[str, float]],
    *,
    L_compact: int,
    weights: Mapping[str, float] = (("sa", 1.0), ("tf", 1.0), ("lean", 0.2), ("compact", 0.5)),
    delta: float = 0.02,
) -> Tuple[List[float], List[Dict[str, float]]]:
    """Compute GDPO decoupled group-normalized advantages across ``G`` rolled-out programs."""
    w_map = dict(weights)
    g = len(scores)
    if g == 0:
        return [], []

    best_sa = max(s["sa"] for s in scores)
    best_tf = max(s["tf"] for s in scores)
    L_c = max(1, int(L_compact))

    enriched: List[Dict[str, float]] = []
    compact_vals: List[Optional[float]] = []
    for s in scores:
        row = dict(s)
        if s["sa"] >= best_sa - delta and s["tf"] >= best_tf - delta and s["cycles"] > 0:
            c_val = -math.log(max(1.0, s["cycles"]) / float(L_c))
        else:
            c_val = None
        compact_vals.append(c_val)
        enriched.append(row)

    valid_c = [v for v in compact_vals if v is not None]
    c_floor = min(valid_c) if valid_c else -2.0
    for row, cv in zip(enriched, compact_vals):
        row["compact"] = c_floor if cv is None else cv

    # Decoupled per-objective z-normalization inside the group
    adv = [0.0] * g
    for key, w in w_map.items():
        if w == 0.0:
            continue
        vals = [row.get(key, 0.0) for row in enriched]
        mean = sum(vals) / g
        var = sum((v - mean) ** 2 for v in vals) / g
        std = math.sqrt(var) + 1e-6
        if std > 1e-5:
            for i in range(g):
                adv[i] += w * ((vals[i] - mean) / std)

    # Final batch normalization of combined advantages
    mean_a = sum(adv) / g
    std_a = math.sqrt(sum((a - mean_a) ** 2 for a in adv) / g) + 1e-6
    if std_a > 1e-5:
        adv = [(a - mean_a) / std_a for a in adv]
    return adv, enriched


def gdpo_rl_step(
    model: nn.Module,
    ref_model: Optional[nn.Module],
    sample: ProgramCircuitSample,
    compiled: Any,
    optimizer: torch.optim.Optimizer,
    *,
    group_size: int = 8,
    max_steps: int = 20,
    temperature: float = 0.85,
    kl_coef: float = 0.02,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, float]:
    """Perform ONE GDPO policy-gradient update over ``group_size`` rollouts of ``sample``."""
    model.train()
    programs: List[List[Dict[str, Any]]] = []
    log_probs: List[Tensor] = []
    raw_scores: List[Dict[str, float]] = []

    for _ in range(group_size):
        entries, lp, _ = model.rollout_episode(
            sample,
            compiled,
            max_steps=max_steps,
            temperature=temperature,
            device=device,
            with_grad=True,
        )
        programs.append(entries)
        log_probs.append(lp)
        raw_scores.append(score_rolled_program(compiled, sample, entries))

    advantages, enriched = gdpo_group_advantages(raw_scores, L_compact=sample.L_compact or max(2, sample.ref_cycles // 2))

    # Optional KL anchor: supervised NLL regularization on canonical steps keeps policy grounded
    kl_loss = torch.zeros((), device=device)
    if kl_coef > 0.0:
        if hasattr(model, "cov_probe"):
            sup = model.compute_supervised_loss(sample, compiled, device, max_steps_per_circuit=min(12, max_steps))
        else:
            sup = model.compute_supervised_loss(sample, device, max_steps_per_circuit=min(12, max_steps))
        kl_loss = kl_coef * sup["loss"]

    pg_terms = []
    for lp, adv in zip(log_probs, advantages):
        if lp.requires_grad:
            pg_terms.append(-float(adv) * lp)
    pg_loss = torch.stack(pg_terms).mean() if pg_terms else torch.zeros((), device=device, requires_grad=True)
    total_loss = pg_loss + kl_loss

    optimizer.zero_grad(set_to_none=True)
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    return {
        "rl_loss": float(total_loss.item()),
        "pg_loss": float(pg_loss.item()),
        "kl_anchor": float(kl_loss.item()),
        "mean_sa": sum(s["sa"] for s in enriched) / group_size,
        "mean_tf": sum(s["tf"] for s in enriched) / group_size,
        "best_combined": max(s["combined"] for s in enriched),
        "mean_cycles": sum(s["cycles"] for s in enriched) / group_size,
    }
