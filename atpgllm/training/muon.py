"""Muon optimizer with an auxiliary AdamW for non-matrix parameters.

Muon (MomentUm Orthogonalized by Newton-Schulz) updates 2D hidden weight
matrices with the orthogonalized momentum. Embeddings, norms, biases, scalars,
and final output heads stay on AdamW. The Muon update is scaled by
``0.2 * sqrt(max(fan_out, fan_in))`` (Moonshot), so its RMS matches AdamW's and
both optimizers share one learning rate and weight decay.

Only ``torch`` and the standard library are needed.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import torch
from torch import Tensor, nn

logger = logging.getLogger(__name__)

__all__ = [
    "zeropower_via_newtonschulz5",
    "MuonWithAuxAdam",
    "collect_final_head_param_ids",
    "classify_muon_parameter",
    "build_muon_param_groups",
    "build_muon_optimizer",
    "summarize_muon_optimizer",
    "make_muon_trainer_class",
]

NS_COEFFS = (3.4445, -4.7750, 2.0315)

MUON_DEFAULTS: Dict[str, Any] = {
    "lr": 1e-3, "momentum": 0.95, "nesterov": True, "ns_steps": 5, "weight_decay": 0.0, "eps": 1e-7,
}
ADAMW_DEFAULTS: Dict[str, Any] = {"lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.0}

# Embedding / query / codebook tables (any path segment).
EMBEDDING_SEGMENTS = frozenset({
    "embed_tokens", "wte", "wpe", "word_embeddings", "token_emb", "pos_emb", "role_emb", "slot_emb",
    "query_embeddings", "mode_codebook", "driver_pin_emb", "sink_pin_emb", "stuck_emb", "val_emb",
})
EMBEDDING_SUFFIXES = ("_emb", "_embeddings", "_codebook")
# Final output, classifier, pointer, contrastive heads and MoE routers (any path segment).
# Only the exact segment ``gate`` is a router: ``gate_proj`` and ``ffn_gate`` are hidden matrices.
HEAD_SEGMENTS = frozenset({
    "lm_head", "embed_out", "classifier", "score", "ptr_q", "ptr_k", "graph_proj", "text_proj",
    "val_head", "router", "gate",
})
FINAL_HEAD_NAMES = frozenset({"head", "prior_net", "classifier"})

_NORM_TYPES: Tuple[type, ...] = (
    nn.Embedding, nn.EmbeddingBag, nn.LayerNorm, nn.modules.batchnorm._BatchNorm, nn.GroupNorm,
) + ((nn.RMSNorm,) if hasattr(nn, "RMSNorm") else ())


# --------------------------------------------------------------------------- #
# Newton-Schulz orthogonalization
# --------------------------------------------------------------------------- #

def zeropower_via_newtonschulz5(G: Tensor, steps: int = 5, eps: float = 1e-7) -> Tensor:
    """Approximate the orthogonal factor ``U V^T`` of ``G = U S V^T`` with a quintic iteration.

    The coefficients push all singular values into roughly ``[0.7, 1.2]``, which is
    enough for Muon and stable in bfloat16.
    """
    if G.ndim != 2:
        raise ValueError(f"zeropower_via_newtonschulz5 expects a 2D tensor, got shape {tuple(G.shape)}")
    a, b, c = NS_COEFFS
    X = G.to(torch.bfloat16 if G.is_cuda else torch.float32)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


# --------------------------------------------------------------------------- #
# Optimizer
# --------------------------------------------------------------------------- #

def _fp32_state(state: Dict[str, Any], key: str, p: Tensor) -> Tensor:
    """Return ``state[key]`` as fp32 on ``p.device``; create zeros if missing.

    ``Optimizer.load_state_dict`` restores buffers on the checkpoint device and in
    the parameter dtype, so both are fixed here on first use.
    """
    buf = state.get(key)
    if buf is None:
        buf = torch.zeros_like(p, dtype=torch.float32, memory_format=torch.preserve_format)
    elif buf.device != p.device or buf.dtype != torch.float32:
        buf = buf.to(device=p.device, dtype=torch.float32)
    state[key] = buf
    return buf


class MuonWithAuxAdam(torch.optim.Optimizer):
    """Muon for groups with ``use_muon=True``; decoupled AdamW for the rest.

    Each param group carries its own defaults (Muon or AdamW), so groups of both
    kinds coexist in one optimizer and in one LR scheduler.
    """

    def __init__(self, params: Iterable[Union[Tensor, Dict[str, Any]]]) -> None:
        super().__init__(params, defaults={})

    def add_param_group(self, param_group: Dict[str, Any]) -> None:
        group = dict(param_group)
        params = group["params"]
        group["params"] = [params] if isinstance(params, Tensor) else list(params)
        group["use_muon"] = bool(group.get("use_muon", False))
        for key, value in (MUON_DEFAULTS if group["use_muon"] else ADAMW_DEFAULTS).items():
            group.setdefault(key, value)
        if group["use_muon"]:
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError(
                        f"Muon param groups accept only 2D parameters, got shape {tuple(p.shape)}"
                    )
        super().add_param_group(group)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], Any]] = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            if group["use_muon"]:
                self._muon_step(group)
            else:
                self._adamw_step(group)
        return loss

    def _muon_step(self, group: Dict[str, Any]) -> None:
        lr, momentum, wd = group["lr"], group["momentum"], group["weight_decay"]
        for p in group["params"]:
            if p.grad is None:
                continue
            g = p.grad.float()
            buf = _fp32_state(self.state[p], "momentum_buffer", p)
            buf.mul_(momentum).add_(g)
            update = g.add(buf, alpha=momentum) if group["nesterov"] else buf
            orth = zeropower_via_newtonschulz5(update, steps=group["ns_steps"], eps=group["eps"])
            scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
            if wd != 0.0:
                p.mul_(1.0 - lr * wd)
            p.add_(orth.to(p.dtype), alpha=-lr * scale)

    def _adamw_step(self, group: Dict[str, Any]) -> None:
        lr, wd, eps = group["lr"], group["weight_decay"], group["eps"]
        beta1, beta2 = group["betas"]
        for p in group["params"]:
            if p.grad is None:
                continue
            g = p.grad.float()
            state = self.state[p]
            exp_avg = _fp32_state(state, "exp_avg", p)
            exp_avg_sq = _fp32_state(state, "exp_avg_sq", p)
            step = int(state.get("step", 0)) + 1
            state["step"] = step
            exp_avg.lerp_(g, 1.0 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
            bias1 = 1.0 - beta1 ** step
            bias2 = 1.0 - beta2 ** step
            denom = (exp_avg_sq / bias2).sqrt_().add_(eps)
            if wd != 0.0:
                p.mul_(1.0 - lr * wd)
            p.add_((exp_avg / denom).to(p.dtype), alpha=-lr / bias1)


# --------------------------------------------------------------------------- #
# Parameter partitioning
# --------------------------------------------------------------------------- #

def _leaf(name: str) -> str:
    return name.rsplit(".", 1)[-1]


def collect_final_head_param_ids(root: nn.Module) -> Set[int]:
    """Return ``id(p)`` of the last ``nn.Linear`` in every output-head ``nn.Sequential``.

    A head is an ``nn.Sequential`` named ``*_head``, ``head``, ``prior_net`` or
    ``classifier``, or any child of an ``nn.ModuleDict`` named ``heads``. Hidden
    linears inside the same head stay eligible for Muon. A bare ``nn.Linear``
    inside ``heads`` is a final head itself.
    """
    modules = dict(root.named_modules())
    ids: Set[int] = set()
    for name, module in modules.items():
        if not name:
            continue
        parent_name = name.rsplit(".", 1)[0] if "." in name else ""
        parent = modules.get(parent_name)
        in_heads = isinstance(parent, nn.ModuleDict) and parent_name != "" and _leaf(parent_name) == "heads"
        leaf = _leaf(name)
        if isinstance(module, nn.Sequential) and (
            leaf.endswith("_head") or leaf in FINAL_HEAD_NAMES or in_heads
        ):
            linears = [m for m in module.children() if isinstance(m, nn.Linear)]
            if linears:
                ids.update(id(p) for p in linears[-1].parameters())
        elif isinstance(module, nn.Linear) and in_heads:
            ids.update(id(p) for p in module.parameters())
    return ids


def classify_muon_parameter(
    name: str,
    param: nn.Parameter,
    owner_module: Optional[nn.Module] = None,
    final_head_param_ids: Optional[Set[int]] = None,
) -> bool:
    """``True`` if ``param`` is a hidden 2D weight matrix that Muon should update."""
    if param.ndim != 2 or min(param.shape) < 2:
        return False
    if final_head_param_ids is not None and id(param) in final_head_param_ids:
        return False
    if owner_module is not None:
        cls_name = type(owner_module).__name__
        if isinstance(owner_module, _NORM_TYPES) or cls_name.endswith(("Norm", "Embedding")):
            return False
    segments = name.split(".") if name else []
    if any(s in EMBEDDING_SEGMENTS for s in segments):
        return False
    if segments and segments[-1].endswith(EMBEDDING_SUFFIXES):
        return False
    if any(s in HEAD_SEGMENTS for s in segments):
        return False
    return True


# --------------------------------------------------------------------------- #
# Group / optimizer builders
# --------------------------------------------------------------------------- #

def _spec_modules(spec: Dict[str, Any]) -> List[nn.Module]:
    modules = list(spec.get("modules") or [])
    if spec.get("module") is not None:
        modules.insert(0, spec["module"])
    return modules


def build_muon_param_groups(
    group_specs: Sequence[Dict[str, Any]],
    *,
    muon_lr_scale: float = 1.0,
    weight_decay: float = 0.0,
    muon_weight_decay: Optional[float] = None,
    momentum: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 5,
    adamw_betas: Tuple[float, float] = (0.9, 0.999),
    adamw_eps: float = 1e-8,
) -> List[Dict[str, Any]]:
    """Split each spec's trainable params into Muon / AdamW-decay / AdamW-no-decay groups.

    A spec is a dict with ``module`` or ``modules``, optional bare ``params``,
    ``lr``, and optional ``weight_decay``, ``muon_lr`` and ``force_adamw``.
    Parameters are deduplicated by identity in spec order, and groups keep the
    spec order. Bare params have no name or owner, so only their shape decides.
    """
    seen: Set[int] = set()
    groups: List[Dict[str, Any]] = []
    for spec in group_specs:
        spec_lr = float(spec["lr"])
        spec_wd = float(spec.get("weight_decay", weight_decay))
        spec_muon_lr = float(spec.get("muon_lr", spec_lr * muon_lr_scale))
        spec_muon_wd = spec_wd if muon_weight_decay is None else float(muon_weight_decay)
        force_adamw = bool(spec.get("force_adamw", False))

        named: List[Tuple[str, nn.Parameter, Optional[nn.Module]]] = []
        head_ids: Set[int] = set()
        for root in _spec_modules(spec):
            head_ids |= collect_final_head_param_ids(root)
            for mod_name, module in root.named_modules():
                for p_name, p in module.named_parameters(recurse=False):
                    named.append((f"{mod_name}.{p_name}" if mod_name else p_name, p, module))
        named.extend(("", p, None) for p in spec.get("params") or [])

        muon, adam_decay, adam_no_decay = [], [], []
        for name, p, owner in named:
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if not force_adamw and classify_muon_parameter(name, p, owner, head_ids):
                muon.append(p)
            elif p.ndim >= 2:
                adam_decay.append(p)
            else:
                adam_no_decay.append(p)

        adam = {"use_muon": False, "lr": spec_lr, "betas": tuple(adamw_betas), "eps": adamw_eps}
        candidates = [
            (muon, {"use_muon": True, "lr": spec_muon_lr, "weight_decay": spec_muon_wd,
                    "momentum": momentum, "nesterov": nesterov, "ns_steps": ns_steps}),
            (adam_decay, {**adam, "weight_decay": spec_wd}),
            (adam_no_decay, {**adam, "weight_decay": 0.0}),
        ]
        groups.extend({"params": ps, **cfg} for ps, cfg in candidates if ps)
    return groups


def build_muon_optimizer(
    model_or_specs: Union[nn.Module, Sequence[Dict[str, Any]]],
    *,
    lr: Optional[float] = None,
    muon_lr: Optional[float] = None,
    muon_lr_scale: Optional[float] = None,
    weight_decay: float = 0.0,
    muon_weight_decay: Optional[float] = None,
    momentum: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 5,
    adamw_betas: Tuple[float, float] = (0.9, 0.999),
    adamw_eps: float = 1e-8,
) -> MuonWithAuxAdam:
    """Build ``MuonWithAuxAdam`` from a model (``lr`` required) or from group specs."""
    if isinstance(model_or_specs, nn.Module):
        if lr is None:
            raise ValueError("build_muon_optimizer(model) requires lr")
        specs: Sequence[Dict[str, Any]] = [{"module": model_or_specs, "lr": lr}]
    else:
        specs = model_or_specs
    if muon_lr_scale is None:
        muon_lr_scale = muon_lr / lr if muon_lr is not None and lr else 1.0
    groups = build_muon_param_groups(
        specs, muon_lr_scale=muon_lr_scale, weight_decay=weight_decay,
        muon_weight_decay=muon_weight_decay, momentum=momentum, nesterov=nesterov,
        ns_steps=ns_steps, adamw_betas=adamw_betas, adamw_eps=adamw_eps,
    )
    if not groups:
        raise ValueError("build_muon_optimizer found no trainable parameters")
    return MuonWithAuxAdam(groups)


def summarize_muon_optimizer(optimizer: MuonWithAuxAdam) -> str:
    """One-line count of tensors and elements per optimizer kind."""
    counts = {True: [0, 0], False: [0, 0]}
    for group in optimizer.param_groups:
        c = counts[bool(group.get("use_muon", False))]
        c[0] += len(group["params"])
        c[1] += sum(p.numel() for p in group["params"])
    (mt, mp), (at, ap) = counts[True], counts[False]
    return f"MuonWithAuxAdam: Muon {mt} tensors ({mp:,} params) | AdamW {at} tensors ({ap:,} params)"


def make_muon_trainer_class(
    base_trainer_cls: type,
    *,
    muon_lr: Optional[float] = None,
    muon_momentum: float = 0.95,
    muon_weight_decay: Optional[float] = None,
) -> type:
    """Subclass a HF ``Trainer`` so ``create_optimizer`` builds ``MuonWithAuxAdam``."""

    class MuonTrainer(base_trainer_cls):  # type: ignore[misc, valid-type]
        def create_optimizer(self):
            if getattr(self, "is_deepspeed_enabled", False) or getattr(self.args, "deepspeed", None):
                raise ValueError(
                    "MuonWithAuxAdam is incompatible with DeepSpeed ZeRO parameter flattening; "
                    "unset DEEPSPEED_CONFIG (use plain DDP) or use --optimizer adamw."
                )
            if getattr(self, "optimizer", None) is None:
                self.optimizer = build_muon_optimizer(
                    self.model,
                    lr=self.args.learning_rate,
                    muon_lr=muon_lr,
                    weight_decay=self.args.weight_decay,
                    muon_weight_decay=muon_weight_decay,
                    momentum=muon_momentum,
                )
                if getattr(self.args, "process_index", 0) == 0:
                    summary = summarize_muon_optimizer(self.optimizer)
                    logger.info(summary)
                    print(f"[Muon] {summary}", flush=True)
            return self.optimizer

    MuonTrainer.__name__ = MuonTrainer.__qualname__ = f"Muon{base_trainer_cls.__name__}"
    return MuonTrainer
