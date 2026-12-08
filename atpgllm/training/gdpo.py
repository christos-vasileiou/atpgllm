"""GDPO advantage computation for ATPG multi-objective rewards."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor


GDPO_EPS = 1e-4


@dataclass(frozen=True)
class GDPOResult:
    """Intermediate values retained for diagnostics and semantic tests."""

    advantages: Tensor
    normalized_objectives: Tensor
    pre_batch_advantages: Tensor
    active_group_objectives: Tensor
    valid_rows: Tensor


def reward_output_to_tensors(
    output_reward_func: list,
    device: torch.device,
    *,
    logonly_suffix: str = "_logonly",
) -> tuple[Tensor, Tensor | None, list[str] | None]:
    """Convert scalar or component-dict reward outputs to tensors."""
    first_dict = next((row for row in output_reward_func if isinstance(row, dict)), None)
    if first_dict is None:
        scalars = [
            float("nan")
            if row is None or (isinstance(row, float) and math.isnan(row))
            else float(row)
            for row in output_reward_func
        ]
        return torch.tensor(scalars, dtype=torch.float32, device=device), None, None

    component_keys = sorted(k for k in first_dict if not str(k).startswith("_"))
    scalar_rows: list[float] = []
    component_rows: list[list[float]] = []
    for row in output_reward_func:
        if isinstance(row, dict):
            scalar_rows.append(
                float(
                    sum(
                        value
                        for key, value in row.items()
                        if not str(key).startswith("_")
                        and not str(key).endswith(logonly_suffix)
                    )
                )
            )
            component_rows.append(
                [float(row.get(key, 0.0)) for key in component_keys]
            )
        elif row is None or (isinstance(row, float) and math.isnan(row)):
            scalar_rows.append(float("nan"))
            component_rows.append([float("nan")] * len(component_keys))
        else:
            scalar_rows.append(float(row))
            component_rows.append([float("nan")] * len(component_keys))

    return (
        torch.tensor(scalar_rows, dtype=torch.float32, device=device),
        torch.tensor(component_rows, dtype=torch.float32, device=device),
        component_keys,
    )


def select_objective_columns(
    component_matrix: Tensor,
    component_keys: Sequence[str],
    objective_keys: Sequence[str],
) -> Tensor:
    """Select objective columns in an explicit, stable order."""
    if component_matrix.ndim != 2:
        raise ValueError("component_matrix must have shape (completions, components)")
    if component_matrix.shape[1] != len(component_keys):
        raise ValueError("component key count does not match component_matrix width")

    key_to_index = {key: idx for idx, key in enumerate(component_keys)}
    missing = [key for key in objective_keys if key not in key_to_index]
    if missing:
        raise ValueError(f"Missing GDPO objective component(s): {missing}")
    return component_matrix[:, [key_to_index[key] for key in objective_keys]]


def compute_gdpo_advantages(
    rewards_per_objective: Tensor,
    num_generations: int,
    objective_weights: Sequence[float] | Tensor,
    *,
    eps: float = GDPO_EPS,
) -> GDPOResult:
    """Compute group reward-decoupled, globally normalized advantages.

    Non-finite entries are missing observations. They are excluded from
    per-objective statistics. A group/objective slice needs at least two valid,
    non-constant values to contribute. Rows with no valid objectives are
    excluded from final batch statistics and receive zero advantage.
    """
    if rewards_per_objective.ndim != 2:
        raise ValueError(
            "rewards_per_objective must have shape (completions, objectives)"
        )
    if num_generations < 1:
        raise ValueError("num_generations must be at least 1")

    num_rows, num_objectives = rewards_per_objective.shape
    if num_rows == 0 or num_rows % num_generations != 0:
        raise ValueError(
            "completion count must be non-zero and divisible by num_generations"
        )

    rewards = rewards_per_objective.to(dtype=torch.float32)
    weights = torch.as_tensor(
        objective_weights, dtype=torch.float32, device=rewards.device
    )
    if weights.ndim != 1 or weights.numel() != num_objectives:
        raise ValueError("objective_weights must contain one value per objective")
    if not torch.isfinite(weights).all():
        raise ValueError("objective_weights must be finite")

    grouped = rewards.reshape(-1, num_generations, num_objectives)
    valid = torch.isfinite(grouped)
    counts = valid.sum(dim=1, keepdim=True)

    safe_values = torch.where(valid, grouped, torch.zeros_like(grouped))
    means = safe_values.sum(dim=1, keepdim=True) / counts.clamp(min=1)
    centered = torch.where(valid, grouped - means, torch.zeros_like(grouped))

    # GDPO and TRL use sample standard deviation (correction=1).
    variances = centered.square().sum(dim=1, keepdim=True) / (counts - 1).clamp(min=1)
    stds = variances.sqrt()
    active = (counts > 1) & (stds > eps)

    normalized = torch.where(
        valid & active,
        centered / (stds + eps),
        torch.zeros_like(centered),
    )
    normalized_flat = normalized.reshape(num_rows, num_objectives)
    pre_batch = (normalized_flat * weights.unsqueeze(0)).sum(dim=1)

    valid_rows = valid.any(dim=2).reshape(num_rows)
    final = torch.zeros_like(pre_batch)
    valid_pre_batch = pre_batch[valid_rows]
    if valid_pre_batch.numel() > 1:
        batch_std = valid_pre_batch.std(unbiased=True)
        if torch.isfinite(batch_std) and batch_std > eps:
            final[valid_rows] = (
                valid_pre_batch - valid_pre_batch.mean()
            ) / (batch_std + eps)

    return GDPOResult(
        advantages=final,
        normalized_objectives=normalized_flat,
        pre_batch_advantages=pre_batch,
        active_group_objectives=active.squeeze(1),
        valid_rows=valid_rows,
    )


@dataclass(frozen=True)
class TurnGDPOResult:
    """Per-turn hybrid advantages combining trajectory GDPO and local step z-scores."""

    tool_advantages: list[list[float]]
    final_advantages: list[float]
    trajectory_advantages: list[float]
    tool_step_zscores: list[list[float]]
    final_claim_zscores: list[float]
    valid_rows: Tensor


def _sample_zscores(values: Sequence[float], eps: float = GDPO_EPS) -> list[float]:
    n = len(values)
    if n <= 1:
        return [0.0] * n
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    std = math.sqrt(var)
    if not math.isfinite(std) or std <= eps:
        return [0.0] * n
    return [(x - mean) / (std + eps) for x in values]


def compute_turn_level_gdpo_advantages(
    gdpo_result: GDPOResult,
    turn_rewards: Sequence[Mapping[str, Any] | None],
    num_generations: int,
    objective_keys: Sequence[str] = (),
    *,
    w_traj: float = 0.5,
    w_step: float = 0.5,
    eps: float = GDPO_EPS,
) -> TurnGDPOResult:
    """Combine episode-level GDPO advantages with per-turn relative step z-scores.

    For each prompt group of size ``num_generations``:
    - Tool-calling turns normalize their relative energy-drop step scores across
      all valid tool turns in the group (scale-invariant across turn index).
    - The final assistant turn uses the group-normalized ``claim`` z-score.
    - Each turn's advantage is ``w_traj * A_traj[i] + w_step * A_step[i, t]``.
    """
    num_rows = int(gdpo_result.advantages.numel())
    if len(turn_rewards) != num_rows:
        raise ValueError(
            f"turn_rewards length ({len(turn_rewards)}) must match GDPO rows ({num_rows})"
        )
    if num_generations < 1 or num_rows % num_generations != 0:
        raise ValueError(
            "completion count must be non-zero and divisible by num_generations"
        )

    traj_advs = [float(x) for x in gdpo_result.advantages.detach().cpu().tolist()]
    valid_list = [bool(x) for x in gdpo_result.valid_rows.detach().cpu().tolist()]
    claim_col = list(objective_keys).index("claim") if "claim" in objective_keys else None
    norm_obj = gdpo_result.normalized_objectives.detach().cpu()

    tool_advantages: list[list[float]] = [[] for _ in range(num_rows)]
    tool_step_zscores: list[list[float]] = [[] for _ in range(num_rows)]
    final_advantages: list[float] = [0.0] * num_rows
    final_claim_zscores: list[float] = [0.0] * num_rows

    num_groups = num_rows // num_generations
    for group_idx in range(num_groups):
        start = group_idx * num_generations
        end = start + num_generations

        # Pool finite tool step scores across all valid rollouts in this prompt group.
        pooled_steps: list[float] = []
        row_step_spans: list[tuple[int, int, list[int]]] = []
        for row_idx in range(start, end):
            info = turn_rewards[row_idx]
            raw_steps = list(info.get("tool_steps", ())) if isinstance(info, Mapping) else []
            if not valid_list[row_idx]:
                tool_advantages[row_idx] = [0.0] * len(raw_steps)
                tool_step_zscores[row_idx] = [0.0] * len(raw_steps)
                continue
            finite_indices: list[int] = []
            offset = len(pooled_steps)
            for pos, val in enumerate(raw_steps):
                fval = float(val)
                if math.isfinite(fval):
                    pooled_steps.append(fval)
                    finite_indices.append(pos)
            row_step_spans.append((row_idx, offset, finite_indices))
            tool_step_zscores[row_idx] = [0.0] * len(raw_steps)
            tool_advantages[row_idx] = [0.0] * len(raw_steps)

        pooled_z = _sample_zscores(pooled_steps, eps=eps)
        for row_idx, offset, finite_indices in row_step_spans:
            a_traj = traj_advs[row_idx]
            for local_pos, turn_pos in enumerate(finite_indices):
                z_val = pooled_z[offset + local_pos]
                tool_step_zscores[row_idx][turn_pos] = z_val
                tool_advantages[row_idx][turn_pos] = w_traj * a_traj + w_step * z_val
            # Non-finite tool steps (if any) fall back to w_traj * a_traj.
            finite_set = set(finite_indices)
            for turn_pos in range(len(tool_advantages[row_idx])):
                if turn_pos not in finite_set:
                    tool_advantages[row_idx][turn_pos] = w_traj * a_traj

        # Final-turn localized z-score from claim.
        if claim_col is not None:
            for row_idx in range(start, end):
                if not valid_list[row_idx]:
                    continue
                z_claim = float(norm_obj[row_idx, claim_col].item())
                final_claim_zscores[row_idx] = z_claim
                final_advantages[row_idx] = w_traj * traj_advs[row_idx] + w_step * z_claim
        else:
            valid_rows_in_group: list[int] = []
            claims_in_group: list[float] = []
            for row_idx in range(start, end):
                if not valid_list[row_idx]:
                    continue
                info = turn_rewards[row_idx]
                cval = float(info.get("final_claim", 0.0)) if isinstance(info, Mapping) else 0.0
                if math.isfinite(cval):
                    valid_rows_in_group.append(row_idx)
                    claims_in_group.append(cval)
            z_claims = _sample_zscores(claims_in_group, eps=eps)
            for row_idx, z_claim in zip(valid_rows_in_group, z_claims):
                final_claim_zscores[row_idx] = z_claim
                final_advantages[row_idx] = w_traj * traj_advs[row_idx] + w_step * z_claim

    return TurnGDPOResult(
        tool_advantages=tool_advantages,
        final_advantages=final_advantages,
        trajectory_advantages=traj_advs,
        tool_step_zscores=tool_step_zscores,
        final_claim_zscores=final_claim_zscores,
        valid_rows=gdpo_result.valid_rows,
    )


def expand_turn_advantages_to_tokens(
    tool_advantages: Sequence[Sequence[float]],
    final_advantages: Sequence[float],
    completion_mask: Tensor,
    tool_mask: Tensor | None = None,
    turn_ids: Sequence[Sequence[int]] | None = None,
) -> Tensor:
    """Expand per-turn advantages onto a ``(B, L)`` per-token advantage tensor.

    Assistant turn ``t`` receives ``tool_advantages[i][t]`` for ``t < len(tool_advantages[i])``
    and ``final_advantages[i]`` for the final assistant turn (``t >= len(tool_advantages[i])``).
    Tool-injected tokens (``tool_mask == 0`` or ``turn_id < 0``) and padding tokens
    (``completion_mask == 0``) receive ``0.0``.
    """
    batch_size, seq_len = completion_mask.shape
    if len(tool_advantages) != batch_size or len(final_advantages) != batch_size:
        raise ValueError("turn advantage lists must match completion_mask batch size")

    device = completion_mask.device
    comp_cpu = completion_mask.detach().cpu().tolist()
    tool_cpu = tool_mask.detach().cpu().tolist() if tool_mask is not None else None
    out = torch.zeros((batch_size, seq_len), dtype=torch.float32, device=device)

    for row_idx in range(batch_size):
        row_tool_advs = tool_advantages[row_idx]
        row_final_adv = float(final_advantages[row_idx])
        num_tool_turns = len(row_tool_advs)
        row_vals = [0.0] * seq_len

        if turn_ids is not None and row_idx < len(turn_ids) and turn_ids[row_idx] is not None:
            row_turns = turn_ids[row_idx]
            limit = min(seq_len, len(row_turns))
            for pos in range(limit):
                if not comp_cpu[row_idx][pos]:
                    continue
                if tool_cpu is not None and not tool_cpu[row_idx][pos]:
                    continue
                tid = int(row_turns[pos])
                if tid < 0:
                    continue
                row_vals[pos] = float(row_tool_advs[tid]) if tid < num_tool_turns else row_final_adv
        else:
            # Infer contiguous assistant turns from completion_mask and tool_mask.
            cur_turn = -1
            in_assistant = False
            for pos in range(seq_len):
                if not comp_cpu[row_idx][pos]:
                    in_assistant = False
                    continue
                is_assistant = True if tool_cpu is None else bool(tool_cpu[row_idx][pos])
                if not is_assistant:
                    in_assistant = False
                    continue
                if not in_assistant:
                    cur_turn += 1
                    in_assistant = True
                row_vals[pos] = float(row_tool_advs[cur_turn]) if cur_turn < num_tool_turns else row_final_adv

        out[row_idx] = torch.tensor(row_vals, dtype=torch.float32, device=device)
    return out
