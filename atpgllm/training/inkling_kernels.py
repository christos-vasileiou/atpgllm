"""High-throughput kernels for Inkling2Loop and large-vocabulary SFT/multimodal training.

1. ``patch_inkling_flex_attention``: replaces Inkling2Loop's O(L^2) eager attention
   with PyTorch ``FlexAttention`` (fusing input-dependent relative position bias via
   ``score_mod``) plus an exact per-query zero-value attention sink gate derived from
   the returned log-sum-exp:

       softmax([l_1, ..., l_K, s_i])_j = softmax(l)_j * sigmoid(LSE_i - s_i)

   KV-cache decoding (``cache is not None``) and short/CPU tensors fall back to the
   original eager forward so generation and CPU tests stay bit-identical.

2. ``fused_linear_ce_loss`` and ``LigerFLCESFTTrainer``: use Liger's Triton
   ``LigerFusedLinearCrossEntropyLoss`` (with native ``final_logit_softcapping`` and
   optional ``logits_scaling``) to compute cross-entropy without materializing the
   ``[B, L, V]`` logits tensor (~11.5 GB in fp32 for Inkling's 200k vocabulary at 14k
   tokens), falling back cleanly to chunked checkpointed cross-entropy on CPU or when
   ``liger_kernel`` is not installed.
"""

from __future__ import annotations

import os
import sys
import sysconfig
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any, Optional

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint
from transformers.utils import ModelOutput


@dataclass
class LigerFLCEOutput(ModelOutput):
    """Dict-backed ModelOutput so PyTorch DDP _find_tensors traverses ``loss``."""

    loss: Optional[Tensor] = None
    token_accuracy: Optional[Tensor] = None
    valid_tokens: Optional[Tensor] = None
    logits: Optional[Tensor] = None


def _ensure_python_headers_for_triton() -> None:
    """Expose venv-local Python.h via C_INCLUDE_PATH on clusters lacking system python-devel."""
    sys_inc = sysconfig.get_path("include")
    if sys_inc and (Path(sys_inc) / "Python.h").is_file():
        return
    ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    candidates = [
        Path(sys.prefix) / "include" / ver,
        Path(sys.prefix) / "include",
    ]
    for cand in candidates:
        if (cand / "Python.h").is_file():
            existing = os.environ.get("C_INCLUDE_PATH", "")
            parts = [p for p in existing.split(":") if p]
            if str(cand) not in parts:
                os.environ["C_INCLUDE_PATH"] = f"{cand}:{existing}" if existing else str(cand)
            return


def _env_enabled(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def liger_flce_available() -> bool:
    """Whether Liger's Triton fused linear cross-entropy kernel is importable."""
    try:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss  # noqa: F401
        return True
    except Exception:
        return False


def flex_attention_available() -> bool:
    """Whether PyTorch FlexAttention with ``return_lse=True`` is importable."""
    try:
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention  # noqa: F401
        return True
    except Exception:
        return False


def get_text_config(model_or_config: Any) -> Any:
    """Return the text sub-config for VLMs/multimodal models, or the config itself."""
    cfg = getattr(model_or_config, "config", model_or_config)
    if cfg is None:
        return None
    if hasattr(cfg, "get_text_config"):
        try:
            return cfg.get_text_config()
        except Exception:
            pass
    return getattr(cfg, "text_config", cfg)


def apply_exact_lse_sink_gate(
    attn_out: Tensor,
    lse: Tensor,
    sinks: Tensor,
) -> Tensor:
    """Scale standard attention output by the exact per-query zero-value sink gate.

    Args:
        attn_out: ``[B, H, Q, D]`` attention output before the sink term.
        lse: ``[B, H, Q]`` natural log-sum-exp of the pre-sink attention logits.
        sinks: ``[B, H, Q, 1]`` (or ``[B, H, Q]``) per-query sink logits.

    Returns:
        ``[B, H, Q, D]`` tensor in ``attn_out.dtype`` equal to
        ``sum_j (exp(l_ij) / (sum_k exp(l_ik) + exp(s_i))) * v_j``.
    """
    sinks_f = sinks.squeeze(-1).float() if sinks.ndim == 4 else sinks.float()
    lse_f = lse.float()
    gate = torch.where(
        torch.isfinite(lse_f),
        torch.sigmoid(lse_f - sinks_f),
        torch.zeros_like(lse_f),
    )
    return (attn_out.float() * gate.unsqueeze(-1)).to(attn_out.dtype)


def _inkling_flex_attention_impl(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    rel_logits: Tensor,
    sinks: Tensor,
    scaling: float,
    block_mask: Any,
    rel_extent: int,
    enable_gqa: bool,
) -> Tensor:
    from torch.nn.attention.flex_attention import flex_attention

    def score_mod(score, b, h, q_idx, kv_idx):
        dist = q_idx - kv_idx
        in_range = (dist >= 0) & (dist < rel_extent)
        safe_dist = torch.clamp(dist, 0, rel_extent - 1)
        bias = torch.where(in_range, rel_logits[b, h, q_idx, safe_dist], 0.0)
        return score + bias

    out, lse = flex_attention(
        query,
        key,
        value,
        score_mod=score_mod,
        block_mask=block_mask,
        scale=scaling,
        enable_gqa=enable_gqa,
        return_lse=True,
    )
    return apply_exact_lse_sink_gate(out, lse, sinks).transpose(1, 2).contiguous()


# The four mask_mod definitions in build_inkling_block_mask times grad on/off already
# reach dynamo's default recompile_limit of 8. Past the limit dynamo runs flex_attention
# eagerly, and eager flex_attention under non-reentrant gradient checkpointing raises
# "Detected that you are using FX to symbolically trace a dynamo-optimized function"
# (juno 579347, 579357). Allow more entries, and fail with dynamo's own message if
# they still run out.
_INKLING_FLEX_RECOMPILE_LIMIT = 64


@lru_cache(maxsize=2)
def _get_compiled_inkling_flex_attention(compile_kernel: bool = True):
    _ensure_python_headers_for_triton()
    if not compile_kernel:
        return _inkling_flex_attention_impl
    from torch._dynamo import config as dynamo_config

    dynamo_config.recompile_limit = max(dynamo_config.recompile_limit, _INKLING_FLEX_RECOMPILE_LIMIT)
    dynamo_config.fail_on_recompile_limit_hit = True
    return torch.compile(_inkling_flex_attention_impl, dynamic=True)


# Bounded LRU cache for unpadded causal/sliding BlockMasks keyed by
# (q_len, kv_len, sliding_window, device_str).
_UNPADDED_BLOCK_MASK_CACHE: "OrderedDict[tuple[int, int, Optional[int], str], Any]" = OrderedDict()
_UNPADDED_BLOCK_MASK_CACHE_MAX = 32


def build_inkling_block_mask(
    q_len: int,
    kv_len: int,
    sliding_window: Optional[int],
    pad_mask_2d: Optional[Tensor],
    device: torch.device,
):
    """Construct (or fetch cached) FlexAttention BlockMask for causal/sliding + optional padding."""
    from torch.nn.attention.flex_attention import create_block_mask

    if pad_mask_2d is None:
        key = (q_len, kv_len, sliding_window, str(device))
        cached = _UNPADDED_BLOCK_MASK_CACHE.get(key)
        if cached is not None:
            _UNPADDED_BLOCK_MASK_CACHE.move_to_end(key)
            return cached
        if sliding_window is not None:
            def mask_mod(b, h, q_idx, kv_idx):
                return (q_idx >= kv_idx) & ((q_idx - kv_idx) < sliding_window)
        else:
            def mask_mod(b, h, q_idx, kv_idx):
                return q_idx >= kv_idx
        bm = create_block_mask(
            mask_mod, B=None, H=None, Q_LEN=q_len, KV_LEN=kv_len, device=device
        )
        _UNPADDED_BLOCK_MASK_CACHE[key] = bm
        while len(_UNPADDED_BLOCK_MASK_CACHE) > _UNPADDED_BLOCK_MASK_CACHE_MAX:
            _UNPADDED_BLOCK_MASK_CACHE.popitem(last=False)
        return bm

    pad_bool = pad_mask_2d.to(device=device, dtype=torch.bool)
    if sliding_window is not None:
        def mask_mod(b, h, q_idx, kv_idx):
            causal = (q_idx >= kv_idx) & ((q_idx - kv_idx) < sliding_window)
            return causal & (pad_bool[b, kv_idx] | (q_idx == kv_idx))
    else:
        def mask_mod(b, h, q_idx, kv_idx):
            causal = q_idx >= kv_idx
            return causal & (pad_bool[b, kv_idx] | (q_idx == kv_idx))
    return create_block_mask(
        mask_mod, B=pad_bool.shape[0], H=None, Q_LEN=q_len, KV_LEN=kv_len, device=device
    )


def _compute_rel_logits(rpb: nn.Module, hidden_states: Tensor, position_ids: Tensor) -> Tensor:
    """Compute ``[B, H, Q, rel_extent]`` relative bias logits without expanding to ``[B, H, Q, K]``."""
    relative_states = rpb.linear(hidden_states).view(*hidden_states.shape[:-1], rpb.num_heads, -1)
    relative_states = rpb.norm(relative_states, position_ids)
    return (relative_states @ rpb.proj).transpose(1, 2).contiguous()


def _extract_pad_mask_from_4d(attention_mask: Tensor) -> Optional[Tensor]:
    """Best-effort 2D key-validity mask from a 4D causal additive mask ``[B, 1, Q, K]``."""
    if attention_mask.ndim != 4 or attention_mask.shape[2] != attention_mask.shape[3]:
        return None
    # Key k is valid if unmasked for the last causal query (or on the diagonal when k == Q-1).
    # For a standard 2D padding mask, a padded key is masked for all real queries q > k.
    # Checking the final query row works for right-padding; for left-padding, any key k
    # that is masked at q = Q - 1 (for full attention) is padded. For sliding attention,
    # checking whether all positions in column k are masked except possibly diagonal.
    m = attention_mask[:, 0] > -1e4  # [B, Q, K]
    q_len = m.shape[1]
    if q_len == 1:
        return None
    # Count how many queries attend to key k; a real key k < Q-1 is attended to by at least
    # itself AND k+1 (both within any window >= 2), whereas a padded key is masked for k+1.
    # For the final key k = Q-1, check whether the diagonal is unmasked AND either Q-1 == 0
    # or query Q-1 attends to Q-2 (if Q-1 is right-padded, it is typically masked or has no
    # real tokens after it, which never harms causal queries < Q-1).
    next_q_unmasked = m[:, 1:, :-1].diagonal(dim1=1, dim2=2)  # [B, Q-1]: m[b, k+1, k]
    last_diag = m[:, -1:, -1]  # [B, 1]
    valid = torch.cat([next_q_unmasked, last_diag], dim=1)
    if bool(valid.all()):
        return None
    return valid


def _find_inkling_text_models(model: nn.Module) -> list[nn.Module]:
    return [m for m in model.modules() if m.__class__.__name__ == "Inkling2LoopTextModel"]


def is_inkling_checkpoint(model_name_or_path: str | os.PathLike) -> bool:
    """True when a checkpoint's ``config.json`` names an Inkling2 architecture (e.g. TML-d24-varloop).

    Reads only ``config.json``: from a local directory, else through the Hub cache
    (no download under ``HF_HUB_OFFLINE``). An unreadable config counts as not Inkling.
    """
    import json

    path = Path(model_name_or_path)
    if path.is_dir():
        config_file = path / "config.json"
    else:
        from huggingface_hub import hf_hub_download

        try:  # the cache first: compute nodes may have no network
            config_file = Path(hf_hub_download(str(model_name_or_path), "config.json", local_files_only=True))
        except Exception:
            try:
                config_file = Path(hf_hub_download(str(model_name_or_path), "config.json"))
            except Exception:
                return False
    try:
        architectures = json.loads(config_file.read_text()).get("architectures") or []
    except (OSError, ValueError):
        return False
    return any(str(name).startswith("Inkling2") for name in architectures)


def patch_inkling_flex_attention(
    model: nn.Module,
    *,
    min_seq_len: int = 128,
    compile_kernel: bool = True,
    enabled: Optional[bool] = None,
) -> int:
    """Patch Inkling2Loop attention layers in-place to use FlexAttention + exact LSE sink gate.

    Returns the number of patched attention modules (0 if disabled, unsupported, or not an
    Inkling2Loop model). Idempotent across repeated calls.
    """
    if enabled is None:
        enabled = _env_enabled("INKLING_FLEX_ATTENTION", default=True)
    if not enabled or not flex_attention_available():
        return 0

    text_models = _find_inkling_text_models(model)
    if not text_models:
        return 0

    attn_classes = {"Inkling2LoopSlidingAttention", "Inkling2LoopFullAttention"}
    patched = 0

    for text_model in text_models:
        if getattr(text_model, "_inkling_flex_patched", False):
            continue

        orig_text_forward = text_model.forward

        def _wrapped_text_forward(
            self_tm,
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            cache=None,
            inputs_embeds=None,
            use_cache=None,
            **kwargs,
        ):
            seq_len = (
                inputs_embeds.shape[1]
                if inputs_embeds is not None
                else (input_ids.shape[1] if input_ids is not None else 0)
            )
            device = (
                inputs_embeds.device
                if inputs_embeds is not None
                else (input_ids.device if input_ids is not None else torch.device("cpu"))
            )
            can_flex = (
                cache is None
                and not bool(use_cache)
                and device.type == "cuda"
                and seq_len >= min_seq_len
                and (attention_mask is None or (isinstance(attention_mask, Tensor) and attention_mask.ndim == 2))
            )
            if not can_flex:
                self_tm._inkling_flex_ctx = None
                return orig_text_forward(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    cache=cache,
                    inputs_embeds=inputs_embeds,
                    use_cache=use_cache,
                    **kwargs,
                )

            pad_mask_2d = None
            if attention_mask is not None:
                mask_bool = attention_mask.bool()
                if not bool(mask_bool.all()):
                    pad_mask_2d = mask_bool

            # Avoid allocating the two giant 4D [B, 1, L, L] causal masks in TextModel.forward
            # while keeping the 2D linear_attention mask intact for sconv.
            mask_dict = {
                "full_attention": None,
                "sliding_attention": None,
                "linear_attention": pad_mask_2d,
            }
            self_tm._inkling_flex_ctx = {
                "pad_mask_2d": pad_mask_2d,
                "block_masks": {},
            }
            try:
                return orig_text_forward(
                    input_ids=input_ids,
                    attention_mask=mask_dict,
                    position_ids=position_ids,
                    cache=cache,
                    inputs_embeds=inputs_embeds,
                    use_cache=use_cache,
                    **kwargs,
                )
            finally:
                self_tm._inkling_flex_ctx = None

        text_model._orig_inkling_forward = orig_text_forward
        text_model._inkling_flex_ctx = None
        text_model.forward = MethodType(_wrapped_text_forward, text_model)
        text_model._inkling_flex_patched = True

        for module in text_model.modules():
            if module.__class__.__name__ not in attn_classes:
                continue
            if getattr(module, "_inkling_flex_patched", False):
                continue

            orig_attn_forward = module.forward
            tm_ref = text_model

            def _make_attn_forward(orig_fn, tm):
                def _flex_attn_forward(
                    self_attn,
                    hidden_states: Tensor,
                    attention_mask: Optional[Tensor],
                    relative_distance: Tensor,
                    conv_mask: Optional[Tensor] = None,
                    cache=None,
                    key_hidden_states: Optional[Tensor] = None,
                    value_hidden_states: Optional[Tensor] = None,
                    cache_offset: int = 0,
                    **kwargs,
                ):
                    q_len = hidden_states.shape[1]
                    dropout_p = 0.0 if not self_attn.training else float(getattr(self_attn, "attention_dropout", 0.0))
                    if (
                        cache is not None
                        or not hidden_states.is_cuda
                        or q_len < min_seq_len
                        or dropout_p > 0.0
                    ):
                        return orig_fn(
                            hidden_states=hidden_states,
                            attention_mask=attention_mask,
                            relative_distance=relative_distance,
                            conv_mask=conv_mask,
                            cache=cache,
                            key_hidden_states=key_hidden_states,
                            value_hidden_states=value_hidden_states,
                            cache_offset=cache_offset,
                            **kwargs,
                        )

                    ctx = getattr(tm, "_inkling_flex_ctx", None)
                    if ctx is not None:
                        pad_mask_2d = ctx["pad_mask_2d"]
                        bm_cache = ctx["block_masks"]
                    elif attention_mask is not None and attention_mask.ndim == 4:
                        pad_mask_2d = _extract_pad_mask_from_4d(attention_mask)
                        bm_cache = None
                    elif conv_mask is not None and isinstance(conv_mask, Tensor) and conv_mask.ndim == 2:
                        # Under gradient checkpointing, recomputation runs after TextModel.forward
                        # cleared _inkling_flex_ctx. Recover the exact same 2D pad mask from
                        # conv_mask (= mask_dict["linear_attention"]) so forward and recomputation
                        # build identical BlockMasks and save identical tensors.
                        pad_mask_2d = conv_mask.bool()
                        bm_cache = None
                    else:
                        pad_mask_2d = None
                        bm_cache = None

                    key_in = hidden_states if key_hidden_states is None else key_hidden_states
                    val_in = hidden_states if value_hidden_states is None else value_hidden_states
                    input_shape = hidden_states.shape[:-1]
                    position_ids = kwargs["position_ids"]

                    query_states = self_attn.q_proj(hidden_states, position_ids)
                    key_states = self_attn.k_proj(
                        key_in, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
                    )
                    value_states = self_attn.v_proj(
                        val_in, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
                    )

                    kv_len = key_states.shape[2]
                    if q_len != kv_len:
                        return orig_fn(
                            hidden_states=hidden_states,
                            attention_mask=attention_mask,
                            relative_distance=relative_distance,
                            conv_mask=conv_mask,
                            cache=cache,
                            key_hidden_states=key_hidden_states,
                            value_hidden_states=value_hidden_states,
                            cache_offset=cache_offset,
                            **kwargs,
                        )

                    window = getattr(self_attn, "sliding_window", None)
                    bm_key = (q_len, kv_len, window)
                    if bm_cache is not None and bm_key in bm_cache:
                        block_mask = bm_cache[bm_key]
                    else:
                        block_mask = build_inkling_block_mask(
                            q_len, kv_len, window, pad_mask_2d, query_states.device
                        )
                        if bm_cache is not None:
                            bm_cache[bm_key] = block_mask

                    rel_logits = _compute_rel_logits(
                        self_attn.relative_position_bias, hidden_states, position_ids
                    )
                    sinks = self_attn.sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)
                    kernel = _get_compiled_inkling_flex_attention(compile_kernel)
                    attn_output = kernel(
                        query_states,
                        key_states,
                        value_states,
                        rel_logits,
                        sinks,
                        float(self_attn.scaling),
                        block_mask,
                        int(self_attn.rel_extent),
                        bool(query_states.shape[1] != key_states.shape[1]),
                    )
                    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
                    attn_output = self_attn.o_proj(attn_output, hidden_states)
                    return attn_output, None

                return _flex_attn_forward

            module._orig_inkling_forward = orig_attn_forward
            module.forward = MethodType(_make_attn_forward(orig_attn_forward, tm_ref), module)
            module._inkling_flex_patched = True
            patched += 1

    if patched:
        print(
            f"[InklingKernels] Patched {patched} attention modules with FlexAttention + exact LSE sink gate "
            f"(min_seq_len={min_seq_len}, compile={compile_kernel}).",
            flush=True,
        )
    return patched


def fused_linear_ce_loss(
    hidden_states: Tensor,
    lm_head: nn.Module,
    targets: Tensor,
    *,
    reduction: str = "mean",
    ignore_index: int = -100,
    softcap: Optional[float] = None,
    logits_scaling: float = 1.0,
    return_token_accuracy: bool = False,
    chunk_size: int = 256,
    use_liger: Optional[bool] = None,
):
    """Compute linear projection + cross-entropy without materializing ``[N, V]`` logits.

    Uses ``LigerFusedLinearCrossEntropyLoss`` on CUDA when available, otherwise falls back
    to chunked gradient-checkpointed cross-entropy with identical softcap and scaling math.
    """
    if use_liger is None:
        use_liger = _env_enabled("USE_LIGER_FLCE", default=True)

    flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
    flat_targets = targets.reshape(-1).to(dtype=torch.long)

    if flat_hidden.shape[0] == 0:
        zero = flat_hidden.new_zeros((), dtype=torch.float32)
        if reduction == "none":
            zero = flat_hidden.new_zeros((0,), dtype=torch.float32)
        if return_token_accuracy:
            return zero, flat_hidden.new_zeros((), dtype=torch.float32)
        return zero

    weight = lm_head.weight
    bias = getattr(lm_head, "bias", None)
    scaled_hidden = flat_hidden / float(logits_scaling) if float(logits_scaling) != 1.0 else flat_hidden
    cap = float(softcap) if softcap is not None and float(softcap) > 0.0 else None

    if use_liger and scaled_hidden.is_cuda and liger_flce_available():
        _ensure_python_headers_for_triton()
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

        # When logits_scaling != 1.0 and bias is present, Liger would add bias unscaled;
        # scale bias too so head(h) / scale == (h / scale) @ W^T + (b / scale).
        scaled_bias = (
            (bias / float(logits_scaling)).to(weight.dtype)
            if (bias is not None and float(logits_scaling) != 1.0)
            else bias
        )
        loss_fn = LigerFusedLinearCrossEntropyLoss(
            ignore_index=ignore_index,
            reduction=reduction,
            softcap=cap,
            return_token_accuracy=return_token_accuracy,
        )
        out = loss_fn(weight, scaled_hidden.to(weight.dtype).contiguous(), flat_targets, bias=scaled_bias)
        if return_token_accuracy:
            return out.loss, out.token_accuracy
        return out

    # Exact chunked checkpointed fallback (CPU or liger_kernel unavailable).
    def _chunk_losses(states: Tensor, chunk_targets: Tensor) -> Tensor:
        logits = lm_head(states).float()
        if float(logits_scaling) != 1.0:
            logits = logits / float(logits_scaling)
        if cap is not None:
            logits = torch.tanh(logits / cap) * cap
        return nn.functional.cross_entropy(
            logits, chunk_targets, ignore_index=ignore_index, reduction="none"
        )

    chunks = []
    correct_count = 0
    valid_count = 0
    for i in range(0, flat_hidden.shape[0], chunk_size):
        s_chunk = flat_hidden[i:i + chunk_size]
        t_chunk = flat_targets[i:i + chunk_size]
        if torch.is_grad_enabled() and s_chunk.requires_grad:
            c_loss = checkpoint(_chunk_losses, s_chunk, t_chunk, use_reentrant=False)
        else:
            c_loss = _chunk_losses(s_chunk, t_chunk)
        chunks.append(c_loss)
        if return_token_accuracy:
            with torch.no_grad():
                valid_mask = t_chunk != ignore_index
                if bool(valid_mask.any()):
                    logits = lm_head(s_chunk[valid_mask]).float()
                    if float(logits_scaling) != 1.0:
                        logits = logits / float(logits_scaling)
                    if cap is not None:
                        logits = torch.tanh(logits / cap) * cap
                    preds = logits.argmax(dim=-1)
                    correct_count += int((preds == t_chunk[valid_mask]).sum().item())
                    valid_count += int(valid_mask.sum().item())

    per_token = torch.cat(chunks, dim=0)
    if reduction == "none":
        loss = per_token
    elif reduction == "sum":
        loss = per_token.sum()
    else:
        valid = (flat_targets != ignore_index).sum().clamp(min=1)
        loss = per_token.sum() / valid

    if return_token_accuracy:
        acc = torch.tensor(
            (correct_count / valid_count) if valid_count > 0 else 0.0,
            device=flat_hidden.device,
            dtype=torch.float32,
        )
        return loss, acc
    return loss


def _unwrap_base_model(model: nn.Module) -> nn.Module:
    unwrapped = model.module if hasattr(model, "module") else model
    return unwrapped.get_base_model() if hasattr(unwrapped, "get_base_model") else unwrapped


def _resolve_backbone_for_flce(model: nn.Module) -> tuple[nn.Module, nn.Module, Optional[float], float]:
    """Return ``(decoder, lm_head, softcap, logits_scaling)`` for a CausalLM/VLM/PeftModel."""
    base = _unwrap_base_model(model)
    text_cfg = get_text_config(base)
    softcap = getattr(text_cfg, "final_logit_softcapping", None)
    logits_scaling = float(getattr(text_cfg, "logits_scaling", getattr(base.config, "logits_scaling", 1.0)) or 1.0)
    lm_head = base.get_output_embeddings()
    if lm_head is None:
        raise RuntimeError(f"Model {type(base).__name__} does not expose get_output_embeddings()")
    # Use get_decoder() for ImageTextToText models (Inkling2Loop) and .model for CausalLMs.
    if hasattr(base, "get_decoder"):
        decoder = base.get_decoder()
    elif hasattr(base, "model"):
        decoder = base.model
    elif hasattr(base, "transformer"):
        decoder = base.transformer
    else:
        raise RuntimeError(f"Cannot locate decoder backbone on {type(base).__name__}")
    return decoder, lm_head, softcap, logits_scaling


def patch_liger_fused_linear_ce(model: nn.Module) -> bool:
    """Attach a DDP/FSDP/PEFT-safe Liger FLCE fast path to ``base.forward``.

    Only activates when ``base._active_liger_flce`` is True and ``labels`` is provided,
    so standard forward calls, generation, and GRPO log-prob passes are completely unchanged.
    """
    base = _unwrap_base_model(model)
    if getattr(base, "_liger_flce_patched", False):
        return True
    decoder, lm_head, softcap, logits_scaling = _resolve_backbone_for_flce(base)
    orig_forward = base.forward

    def _liger_flce_forward(self_base, *args, **kwargs):
        labels = kwargs.get("labels")
        if not getattr(self_base, "_active_liger_flce", False) or labels is None:
            return orig_forward(*args, **kwargs)

        backbone_inputs = {
            k: v for k, v in kwargs.items()
            if k in ("input_ids", "attention_mask", "position_ids", "inputs_embeds")
        }
        backbone_inputs["use_cache"] = False
        outputs = decoder(**backbone_inputs)
        hidden_states = outputs.last_hidden_state

        shift_hidden = hidden_states[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        loss_sum, token_acc = fused_linear_ce_loss(
            shift_hidden,
            lm_head,
            shift_labels,
            reduction="sum",
            ignore_index=-100,
            softcap=softcap,
            logits_scaling=logits_scaling,
            return_token_accuracy=True,
            use_liger=True,
        )
        valid_local = (shift_labels != -100).sum()
        return LigerFLCEOutput(
            loss=loss_sum,
            token_accuracy=token_acc,
            valid_tokens=valid_local,
            logits=None,
        )

    base._orig_liger_flce_forward = orig_forward
    base._active_liger_flce = False
    base.forward = MethodType(_liger_flce_forward, base)
    base._liger_flce_patched = True
    return True


def sync_each_batch_for_static_graph(model: Any, training_args: Any) -> bool:
    """Make the Trainer all-reduce DDP gradients on every micro-batch for looped Inkling models.

    ``LigerFLCESFTTrainer.compute_loss`` puts DDP in static graph mode for these models.
    In its first backward pass, static graph DDP all-reduces every gradient at the end of
    the pass, even inside ``no_sync``. With gradient accumulation the Trainer runs every
    micro-batch but the last of a step inside ``no_sync``, where DDP never prepares the
    reducer for a backward pass, so that all-reduce fails with ``expect_autograd_hooks_
    INTERNAL ASSERT FAILED`` (juno job 555999). ``sync_each_batch`` keeps the Trainer out
    of ``no_sync`` (transformers 5 reads it per micro-batch). Only the LoRA gradients are
    all-reduced, so the extra traffic is small.

    Must run before the Trainer builds its Accelerator. Returns True when the flag was set.
    """
    if not isinstance(model, nn.Module) or training_args is None:
        return False
    if getattr(training_args, "gradient_accumulation_steps", 1) <= 1:
        return False
    # compute_loss only turns on static graph for a DDP-wrapped model.
    if getattr(training_args, "fsdp", None) or getattr(training_args, "deepspeed", None):
        return False
    accelerator_config = getattr(training_args, "accelerator_config", None)
    if accelerator_config is None or not _find_inkling_text_models(model):
        return False
    # The Trainer writes num_steps=1 into this dict when it builds the Accelerator, and
    # rejects num_steps together with gradient_accumulation_steps > 1, so start fresh.
    grad_acc_kwargs = {
        k: v for k, v in (accelerator_config.gradient_accumulation_kwargs or {}).items() if k != "num_steps"
    }
    grad_acc_kwargs["sync_each_batch"] = True
    accelerator_config.gradient_accumulation_kwargs = grad_acc_kwargs
    return True


def make_liger_flce_sft_trainer_class(base_trainer_cls):
    """Build an SFTTrainer subclass that computes shifted loss via LigerFusedLinearCrossEntropyLoss.

    Routes through ``model(**fwd_inputs)`` so DistributedDataParallel, FSDP, and PEFT
    forward/backward hooks execute natively.
    """

    class LigerFLCESFTTrainer(base_trainer_cls):
        def __init__(self, *args, **kwargs):
            model = kwargs.get("model", args[0] if args else None)
            training_args = kwargs.get("args", args[1] if len(args) > 1 else None)
            if sync_each_batch_for_static_graph(model, training_args):
                print(
                    "[InklingKernels] Looped Inkling layers use DDP static graph: gradients are "
                    "all-reduced on every micro-batch (sync_each_batch=True)."
                )
            super().__init__(*args, **kwargs)
            patch_liger_fused_linear_ce(self.model)

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.get("labels")
            if labels is None:
                return super().compute_loss(
                    model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
                )

            mode = "train" if self.model.training else "eval"
            base = _unwrap_base_model(model)
            patch_liger_fused_linear_ce(base)

            # Looped-layer models (e.g. Inkling2Loop) reuse parameters across passes
            # under gradient checkpointing, which requires DDP static graph mode.
            if (
                isinstance(model, torch.nn.parallel.DistributedDataParallel)
                and not getattr(model, "_inkling_static_graph_set", False)
                and bool(_find_inkling_text_models(base))
            ):
                model._set_static_graph()
                model._inkling_static_graph_set = True

            fwd_inputs = {
                k: v for k, v in inputs.items()
                if k in ("input_ids", "attention_mask", "position_ids", "inputs_embeds", "labels")
            }
            fwd_inputs["use_cache"] = False

            base._active_liger_flce = True
            try:
                outputs = model(**fwd_inputs)
            finally:
                base._active_liger_flce = False

            loss_sum = outputs.loss
            token_acc = outputs.token_accuracy
            valid_local = outputs.valid_tokens

            denom = valid_local if num_items_in_batch is None else num_items_in_batch
            loss = loss_sum / torch.as_tensor(denom, device=loss_sum.device, dtype=loss_sum.dtype).clamp(min=1)

            if getattr(self.args, "average_tokens_across_devices", False) and num_items_in_batch is not None:
                tp = self.get_tp_size() if hasattr(self, "get_tp_size") else 1
                loss = loss * (self.accelerator.num_processes // max(1, tp))

            if hasattr(self, "_metrics") and mode in self._metrics:
                num_valid = self.accelerator.gather_for_metrics(valid_local).sum()
                correct_local = token_acc.to(loss_sum.device) * valid_local.float()
                num_correct = self.accelerator.gather_for_metrics(correct_local).sum()
                acc_val = (num_correct / num_valid).item() if num_valid > 0 else 0.0
                self._metrics[mode]["mean_token_accuracy"].append(acc_val)

            if mode == "train" and hasattr(self, "_total_train_tokens"):
                if "attention_mask" in inputs:
                    ntok = self.accelerator.gather_for_metrics(inputs["attention_mask"].sum()).sum().item()
                elif "input_ids" in inputs:
                    ntok = self.accelerator.gather_for_metrics(
                        torch.tensor(inputs["input_ids"].numel(), device=loss_sum.device)
                    ).sum().item()
                else:
                    ntok = 0
                tp = getattr(self, "_tp_size", 1) or 1
                self._total_train_tokens += ntok // tp
                if hasattr(self, "_metrics") and mode in self._metrics:
                    self._metrics[mode]["num_tokens"] = [self._total_train_tokens]

            if return_outputs:
                return loss, LigerFLCEOutput(loss=loss, logits=None)
            return loss

    LigerFLCESFTTrainer.__name__ = "LigerFLCESFTTrainer"
    return LigerFLCESFTTrainer


_INKLING_HF_TO_VLLM_SUBSTR = (
    ("model.language_model.", "model.llm."),
    (".self_attn.q_proj.linear.", ".attn.wq_du."),
    (".self_attn.k_proj.linear.", ".attn.wk_dv."),
    (".self_attn.v_proj.linear.", ".attn.wv_dv."),
    (".self_attn.o_proj.linear.", ".attn.wo_ud."),
    (".self_attn.o_proj.gate_proj.", ".attn.gate_attn."),
    (".self_attn.sink_proj.", ".attn.attn_sink_proj."),
    (".self_attn.relative_position_bias.linear.", ".attn.wr_du."),
)

_INKLING_TARGET_MAP = {
    "q_proj.linear": "wq_du",
    "k_proj.linear": "wk_dv",
    "v_proj.linear": "wv_dv",
    "o_proj.linear": "wo_ud",
    "o_proj.gate_proj": "gate_attn",
    "sink_proj": "attn_sink_proj",
    "relative_position_bias.linear": "wr_du",
}


def convert_inkling_lora_for_vllm(src_dir: Path | str, dst_dir: Optional[Path | str] = None) -> Path:
    """Convert an HF transformers-5.25 Inkling2Loop PEFT adapter to vLLM's checkpoint key names.

    vLLM's ``Inkling2LoopForConditionalGeneration`` expects checkpoint module names
    (``model.llm.layers.N.attn.wq_du`` etc.), whereas HF PEFT saves
    ``model.language_model.layers.N.self_attn.q_proj.linear``. Non-Inkling adapters
    are returned unchanged (``Path(src_dir)``).
    """
    import json
    from safetensors.torch import load_file, save_file

    src = Path(src_dir)
    cfg_path = src / "adapter_config.json"
    weights_path = src / "adapter_model.safetensors"
    if not cfg_path.is_file() or not weights_path.is_file():
        return src

    weights = load_file(str(weights_path), device="cpu")
    is_inkling_hf = any("model.language_model." in k and ".self_attn." in k for k in weights)
    if not is_inkling_hf:
        return src

    dst = Path(dst_dir) if dst_dir is not None else src
    dst.mkdir(parents=True, exist_ok=True)

    renamed: dict[str, Tensor] = {}
    for key, tensor in weights.items():
        new_key = key
        for old_sub, new_sub in _INKLING_HF_TO_VLLM_SUBSTR:
            new_key = new_key.replace(old_sub, new_sub)
        renamed[new_key] = tensor

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    targets = cfg.get("target_modules")
    if isinstance(targets, list):
        cfg["target_modules"] = [_INKLING_TARGET_MAP.get(t, t) for t in targets]

    pid = os.getpid()
    tmp_weights = dst / f".adapter_model.{pid}.safetensors.tmp"
    save_file(renamed, str(tmp_weights))
    os.replace(tmp_weights, dst / "adapter_model.safetensors")
    tmp_cfg = dst / f".adapter_config.{pid}.json.tmp"
    tmp_cfg.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_cfg, dst / "adapter_config.json")
    return dst
