"""On-policy self-distillation: OPSD (Zhao et al., arXiv:2601.18734) and SDFT (Shenfeld et al., arXiv:2601.19897).

One network plays two policies. The student sees the prompt and samples a completion.
The teacher is the same network with a privileged reference in its prompt and with
teacher weights (frozen initial weights for OPSD, an EMA of the student for SDFT).
The loss compares the two next-token distributions at every completion position.
``docs/SELF_DISTILLATION.md`` records what the reference code does and where this
module differs from it.

Typical step::

    distiller = SelfDistiller(peft_model, SelfDistillConfig.opsd())
    passed, distill = zero_pass_rows(prompts, rollouts, verifier_fn, group_size=k)
    batch = build_batch(student_prompt_ids, teacher_prompt_ids, completion_ids, pad_id,
                        skip_first_n_tokens=cfg.skip_first_n_tokens, distill=distill)
    loss, stats = distiller.loss(batch)
    loss.backward(); optimizer.step(); optimizer.zero_grad()
    distiller.after_optimizer_step()

The decoder is called directly (outside any DDP wrapper), so this is single process.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterator, Optional, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from atpgllm.training.inkling_kernels import _resolve_backbone_for_flce

# OPSD data_collator.py (reason_first=False). The math wrapper ("Problem: ...", the \boxed
# instruction) belongs to the task prompt, so {prompt} is the student's whole user turn.
OPSD_TEACHER_TEMPLATE = (
    "{prompt}\n\n"
    "Here is a reference solution to this problem:\n"
    "=== Reference Solution Begin ===\n{reference}\n=== Reference Solution End ===\n"
    "\n\nAfter reading the reference solution above, make sure you truly understand "
    "the reasoning behind each step — do not copy or paraphrase it. Now, using your "
    "own words and independent reasoning, derive the same final answer to the problem above. "
    "Think step by step, explore different approaches, and don't be afraid to backtrack "
    "or reconsider if something doesn't work out:\n\n"
)

# SDFT main.py (tooluse and science sets), verbatim.
SDFT_TEACHER_TEMPLATE = (
    "\n{prompt}\n\n"
    "This is an example for a response to the question:\n{reference}\n\n"
    "Now answer with a response of your own, including the thinking process.\n"
)

_TEACHER_MODES = ("frozen", "ema")
_DIVERGENCES = ("forward_kl", "reverse_kl", "jsd")
_REDUCTIONS = ("token", "sequence")


@dataclass(frozen=True)
class SelfDistillConfig:
    """Loss and teacher settings.

    teacher_mode: ``"frozen"`` keeps the initial trainable weights (OPSD). ``"ema"`` moves
        them toward the student after every optimizer step (SDFT).
    ema_decay: ``teacher = ema_decay * teacher + (1 - ema_decay) * student``.
    divergence: ``"forward_kl"`` is KL(teacher || student), ``"reverse_kl"`` is
        KL(student || teacher), ``"jsd"`` is the generalized JSD with ``jsd_beta``.
    kl_clip: upper clamp on each vocabulary term before the vocabulary sum (OPSD
        ``jsd_token_clip``). A clamped term has no gradient.
    skip_first_n_tokens: completion positions left out of the loss (SDFT uses 3).
    temperature: divides student and teacher logits (the sampling temperature).
    reduction: ``"token"`` averages over all kept tokens (OPSD). ``"sequence"`` averages
        within each row and then over rows (SDFT).
    chunk_size: completion positions per LM-head chunk.
    """

    teacher_mode: str = "frozen"
    ema_decay: float = 0.99
    divergence: str = "forward_kl"
    jsd_beta: float = 0.5
    kl_clip: Optional[float] = None
    skip_first_n_tokens: int = 0
    temperature: float = 1.0
    reduction: str = "token"
    chunk_size: int = 256

    def __post_init__(self) -> None:
        if self.teacher_mode not in _TEACHER_MODES:
            raise ValueError(f"teacher_mode must be one of {_TEACHER_MODES}, got {self.teacher_mode!r}")
        if self.divergence not in _DIVERGENCES:
            raise ValueError(f"divergence must be one of {_DIVERGENCES}, got {self.divergence!r}")
        if self.reduction not in _REDUCTIONS:
            raise ValueError(f"reduction must be one of {_REDUCTIONS}, got {self.reduction!r}")
        if not 0.0 < self.jsd_beta < 1.0:
            raise ValueError("jsd_beta must lie strictly between 0 and 1 (use forward_kl or reverse_kl at the ends)")
        if not 0.0 <= self.ema_decay <= 1.0:
            raise ValueError("ema_decay must lie in [0, 1]")
        if self.kl_clip is not None and self.kl_clip <= 0.0:
            raise ValueError("kl_clip must be positive or None")
        if self.skip_first_n_tokens < 0 or self.chunk_size < 1 or self.temperature <= 0.0:
            raise ValueError("skip_first_n_tokens >= 0, chunk_size >= 1 and temperature > 0 are required")

    @classmethod
    def opsd(cls, **overrides: Any) -> "SelfDistillConfig":
        """Released OPSD setting (scripts/run_opsd_8b.sh): frozen teacher, forward KL, clip 0.06, T 1.1."""
        return replace(
            cls(teacher_mode="frozen", divergence="forward_kl", kl_clip=0.06, temperature=1.1, reduction="token"),
            **overrides,
        )

    @classmethod
    def sdft(cls, **overrides: Any) -> "SelfDistillConfig":
        """Released SDFT setting (main.py): EMA teacher with decay 0.99, forward KL, skip 3, T 1.0."""
        return replace(
            cls(
                teacher_mode="ema",
                ema_decay=0.99,
                divergence="forward_kl",
                skip_first_n_tokens=3,
                temperature=1.0,
                reduction="sequence",
            ),
            **overrides,
        )


def teacher_messages(
    messages: Sequence[dict], reference: str, template: str = SDFT_TEACHER_TEMPLATE
) -> list[dict]:
    """Copy ``messages`` with the last user turn rewritten as ``template(prompt, reference)``.

    Earlier turns (system prompt, tool schema) stay as they are, so both prompts end in the
    same assistant header and only the user turn carries the reference.
    """
    out = [dict(m) for m in messages]
    users = [i for i, m in enumerate(out) if m.get("role") == "user"]
    if not users:
        raise ValueError("messages have no user turn to attach the reference to")
    last = users[-1]
    out[last]["content"] = template.format(prompt=out[last]["content"], reference=reference)
    return out


def chat_prompt_ids(tokenizer: Any, messages: Sequence[dict], **template_kwargs: Any) -> list[int]:
    """Token ids of ``messages`` rendered with the generation prompt appended."""
    ids = tokenizer.apply_chat_template(
        list(messages), add_generation_prompt=True, tokenize=True, **template_kwargs
    )
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    if ids and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    return [int(t) for t in ids]


def zero_pass_rows(
    prompts: Sequence[Any],
    rollouts: Sequence[Any],
    verifier_fn: Callable[[Any, Any], bool],
    group_size: int,
) -> tuple[list[bool], list[bool]]:
    """Verifier gate: distill only prompts whose ``group_size`` rollouts all failed.

    Rows come in contiguous groups of ``group_size`` rollouts of one prompt. Returns
    ``(passed, distill)``. ``passed[i]`` is the verifier verdict of rollout ``i``, and
    ``distill[i]`` is True when no rollout of its prompt passed. Rollouts of prompts with
    at least one pass get ``distill`` False and are left for verifier RL.
    """
    if len(prompts) != len(rollouts):
        raise ValueError(f"{len(prompts)} prompts but {len(rollouts)} rollouts")
    if group_size < 1 or len(rollouts) % group_size:
        raise ValueError(f"{len(rollouts)} rollouts do not split into groups of {group_size}")
    passed = [bool(verifier_fn(p, r)) for p, r in zip(prompts, rollouts)]
    distill: list[bool] = []
    for start in range(0, len(rollouts), group_size):
        group = prompts[start:start + group_size]
        if any(p != group[0] for p in group):
            raise ValueError(f"rows {start}..{start + group_size - 1} mix prompts, groups must be contiguous")
        distill.extend([not any(passed[start:start + group_size])] * group_size)
    return passed, distill


@dataclass
class DistillBatch:
    """Packed student and teacher rows with aligned completion positions.

    ``student_index[n]`` and ``teacher_index[n]`` are flat indices into the ``[B * L]``
    hidden states of the two forwards. Both point at the position that predicts
    ``targets[n]``, so the two gathers line up although the prompts differ in length.
    """

    student_ids: Tensor
    student_mask: Tensor
    teacher_ids: Tensor
    teacher_mask: Tensor
    student_index: Tensor
    teacher_index: Tensor
    targets: Tensor
    rows: Tensor
    weights: Tensor
    kept_rows: list[int]

    @property
    def num_rows(self) -> int:
        return len(self.kept_rows)

    def to(self, device: torch.device | str) -> "DistillBatch":
        moved = {k: (v.to(device) if isinstance(v, Tensor) else v) for k, v in self.__dict__.items()}
        return DistillBatch(**moved)


def _pack(rows: list[list[int]], pad_id: int) -> tuple[Tensor, Tensor]:
    width = max((len(r) for r in rows), default=1)
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, :len(r)] = torch.tensor(r, dtype=torch.long)
        mask[i, :len(r)] = 1
    return ids, mask


def build_batch(
    student_prompts: Sequence[Sequence[int]],
    teacher_prompts: Sequence[Sequence[int]],
    completions: Sequence[Sequence[int]],
    pad_id: int,
    *,
    skip_first_n_tokens: int = 0,
    distill: Optional[Sequence[bool]] = None,
) -> DistillBatch:
    """Pack rows as ``prompt + completion + pads`` for both sides.

    The hidden state at position ``P_i - 1 + j`` predicts completion token ``j`` of row
    ``i``, where ``P_i`` is that side's prompt length. No padding sits between a prompt and
    its completion, so position ids stay ``0..L-1``. Rows with ``distill`` False are left
    out of the batch entirely. The first ``skip_first_n_tokens`` completion tokens of each
    row get weight 0.
    """
    n = len(completions)
    if len(student_prompts) != n or len(teacher_prompts) != n:
        raise ValueError("student_prompts, teacher_prompts and completions need one entry per row")
    keep = [i for i in range(n) if (distill is None or distill[i]) and len(completions[i]) > 0]
    for i in keep:
        if not student_prompts[i] or not teacher_prompts[i]:
            raise ValueError(f"row {i} has an empty prompt, so no position predicts its first token")

    s_rows = [list(student_prompts[i]) + list(completions[i]) for i in keep]
    t_rows = [list(teacher_prompts[i]) + list(completions[i]) for i in keep]
    student_ids, student_mask = _pack(s_rows, pad_id)
    teacher_ids, teacher_mask = _pack(t_rows, pad_id)
    s_width, t_width = student_ids.shape[1], teacher_ids.shape[1]

    s_index, t_index, targets, rows, weights = [], [], [], [], []
    for b, i in enumerate(keep):
        c = len(completions[i])
        s0 = b * s_width + len(student_prompts[i]) - 1
        t0 = b * t_width + len(teacher_prompts[i]) - 1
        s_index.extend(range(s0, s0 + c))
        t_index.extend(range(t0, t0 + c))
        targets.extend(int(t) for t in completions[i])
        rows.extend([b] * c)
        weights.extend(0.0 if j < skip_first_n_tokens else 1.0 for j in range(c))

    return DistillBatch(
        student_ids=student_ids,
        student_mask=student_mask,
        teacher_ids=teacher_ids,
        teacher_mask=teacher_mask,
        student_index=torch.tensor(s_index, dtype=torch.long),
        teacher_index=torch.tensor(t_index, dtype=torch.long),
        targets=torch.tensor(targets, dtype=torch.long),
        rows=torch.tensor(rows, dtype=torch.long),
        weights=torch.tensor(weights, dtype=torch.float32),
        kept_rows=keep,
    )


def token_divergence(student_logits: Tensor, teacher_logits: Tensor, config: SelfDistillConfig) -> Tensor:
    """Divergence of each position, ``[..., V] -> [...]``, in fp32.

    Matches ``F.kl_div(..., log_target=True)`` as both reference repos use it, with an
    optional clamp of each vocabulary term (OPSD ``jsd_token_clip``) before the sum.
    Gradients reach ``student_logits`` only.
    """
    tau = config.temperature
    ls = F.log_softmax(student_logits.float() / tau, dim=-1)
    lt = F.log_softmax(teacher_logits.detach().float() / tau, dim=-1)
    if config.divergence == "forward_kl":
        terms = lt.exp() * (lt - ls)
    elif config.divergence == "reverse_kl":
        terms = ls.exp() * (ls - lt)
    else:
        beta = config.jsd_beta
        lm = torch.logaddexp(ls + math.log(1.0 - beta), lt + math.log(beta))
        terms = beta * lt.exp() * (lt - lm) + (1.0 - beta) * ls.exp() * (ls - lm)
    if config.kl_clip is not None:
        terms = terms.clamp(max=config.kl_clip)
    return terms.sum(dim=-1)


class SelfDistiller:
    """Teacher weights and the chunked self-distillation loss for one model.

    Teacher weights are an fp32 copy of the trainable parameters, taken here. They are
    swapped into the model only for the teacher forward, which runs first and under
    ``no_grad``. The LM head must be frozen, since both sides project through it.
    """

    def __init__(self, model: nn.Module, config: SelfDistillConfig) -> None:
        self.model = model
        self.config = config
        self.decoder, self.lm_head, softcap, logits_scaling = _resolve_backbone_for_flce(model)
        self.softcap = float(softcap) if softcap is not None and float(softcap) > 0.0 else None
        self.logits_scaling = float(logits_scaling)
        if any(p.requires_grad for p in self.lm_head.parameters()):
            raise ValueError("the LM head is trainable, but student and teacher share it; freeze it")
        self._trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        if not self._trainable:
            raise ValueError("model has no trainable parameters")
        self.teacher_weights = {n: p.detach().float().clone() for n, p in self._trainable}

    @contextmanager
    def teacher_weights_applied(self) -> Iterator[None]:
        """Swap the teacher weights into the trainable parameters, restoring them on exit."""
        saved: dict[str, Tensor] = {}
        try:
            with torch.no_grad():
                for name, param in self._trainable:
                    saved[name] = param.data
                    param.data = self.teacher_weights[name].to(device=param.device, dtype=param.dtype)
            yield
        finally:
            for name, param in self._trainable:
                if name in saved:
                    param.data = saved[name]

    @torch.no_grad()
    def after_optimizer_step(self) -> None:
        """EMA update of the teacher weights. A no-op for the frozen teacher."""
        if self.config.teacher_mode != "ema":
            return
        decay = self.config.ema_decay
        for name, param in self._trainable:
            teacher = self.teacher_weights[name]
            teacher.mul_(decay).add_(param.detach().to(device=teacher.device, dtype=torch.float32), alpha=1.0 - decay)

    def project(self, hidden: Tensor) -> Tensor:
        """Logits as the model computes them (LM head, logit scaling, final softcap), in fp32."""
        logits = self.lm_head(hidden).float()
        if self.logits_scaling != 1.0:
            logits = logits / self.logits_scaling
        if self.softcap is not None:
            logits = torch.tanh(logits / self.softcap) * self.softcap
        return logits

    def _hidden(self, input_ids: Tensor, attention_mask: Tensor, index: Tensor) -> Tensor:
        out = self.decoder(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        return hidden.reshape(-1, hidden.shape[-1]).index_select(0, index)

    def _teacher_hidden(self, batch: DistillBatch) -> Tensor:
        # Eval mode so LoRA dropout cannot make the target random. OPSD's frozen teacher skips
        # the adapters entirely, which has the same effect.
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad(), self.teacher_weights_applied():
                return self._hidden(batch.teacher_ids, batch.teacher_mask, batch.teacher_index)
        finally:
            self.model.train(was_training)

    def _chunk_divergence(self, student_hidden: Tensor, teacher_hidden: Tensor) -> Tensor:
        return token_divergence(self.project(student_hidden), self.project(teacher_hidden), self.config)

    def _zero_loss(self) -> Tensor:
        # Zero, but attached to every trainable parameter, so backward and gradient hooks still run.
        return sum(param.reshape(-1)[:1].float().sum() * 0.0 for _, param in self._trainable)

    def head_max_abs_diff(self, input_ids: Tensor, attention_mask: Optional[Tensor] = None) -> float:
        """Largest |project(decoder hidden) - model(...).logits| on one input, a check of the head path."""
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        with torch.no_grad():
            reference = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits.float()
            out = self.decoder(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            mine = self.project(hidden)
        return float((mine - reference).abs().max())

    def loss(self, batch: DistillBatch) -> tuple[Tensor, dict[str, float]]:
        """Self-distillation loss of one packed batch, with gradients for the student only."""
        cfg = self.config
        device = next(self.decoder.parameters()).device
        batch = batch.to(device)
        stats = {"rows": float(batch.num_rows), "tokens": float(batch.weights.sum())}
        if batch.targets.numel() == 0:
            stats["divergence"] = 0.0
            return self._zero_loss(), stats

        teacher_hidden = self._teacher_hidden(batch)
        student_hidden = self._hidden(batch.student_ids, batch.student_mask, batch.student_index)

        chunks = []
        for start in range(0, student_hidden.shape[0], cfg.chunk_size):
            s_chunk = student_hidden[start:start + cfg.chunk_size]
            t_chunk = teacher_hidden[start:start + cfg.chunk_size]
            if torch.is_grad_enabled() and s_chunk.requires_grad:
                chunks.append(checkpoint(self._chunk_divergence, s_chunk, t_chunk, use_reentrant=False))
            else:
                chunks.append(self._chunk_divergence(s_chunk, t_chunk))
        divergence = torch.cat(chunks)

        weights = batch.weights
        if cfg.reduction == "token":
            loss = (divergence * weights).sum() / weights.sum().clamp(min=1.0)
        else:
            row_sum = divergence.new_zeros(batch.num_rows).index_add(0, batch.rows, divergence * weights)
            row_cnt = weights.new_zeros(batch.num_rows).index_add(0, batch.rows, weights)
            loss = (row_sum / row_cnt.clamp(min=1.0)).sum() / (row_cnt > 0).sum().clamp(min=1)
        with torch.no_grad():
            stats["divergence"] = float((divergence * weights).sum() / weights.sum().clamp(min=1.0))
        return loss, stats

    @torch.no_grad()
    def divergence_per_token(self, batch: DistillBatch) -> Tensor:
        """Divergence at every packed completion position, ``[N]`` in fp32, without gradients."""
        device = next(self.decoder.parameters()).device
        batch = batch.to(device)
        if batch.targets.numel() == 0:
            return torch.zeros(0, device=device)
        teacher_hidden = self._teacher_hidden(batch)
        student_hidden = self._hidden(batch.student_ids, batch.student_mask, batch.student_index)
        return torch.cat([
            self._chunk_divergence(student_hidden[i:i + self.config.chunk_size],
                                   teacher_hidden[i:i + self.config.chunk_size])
            for i in range(0, student_hidden.shape[0], self.config.chunk_size)
        ])
