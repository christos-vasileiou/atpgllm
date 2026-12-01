"""
model_utils.py
==============

Model loading, LoRA injection and configuration helpers for both
standard (``BitsAndBytes`` + ``PEFT``) and *unsloth* training modes.

Public API
----------
* :func:`load_quantised_model` — load a 4-bit quantised causal LM.
* :func:`get_lora_config` — standard LoRA hyper-parameters.
* :func:`prepare_lora_model` — inject LoRA adapters into a quantised model.
* :func:`load_unsloth_model` — load model + tokenizer via unsloth.
* :func:`prepare_unsloth_lora_model` — apply LoRA via unsloth's fused kernels.
* :func:`load_unsloth_model_from_adapter` — resume from a saved adapter
  with an unsloth-optimised base.
* :func:`smart_sync_model_config` — synchronise model/generation config
  with the tokenizer's special-token IDs.
* :func:`load_model_from_adapter` — standard adapter loading (no unsloth).
"""

from __future__ import annotations

import inspect
import json
import os
import re
from copy import deepcopy

import torch

from transformers import Trainer
from transformers.trainer_pt_utils import get_parameter_names
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS

from typing_extensions import deprecated

# NOTE: unsloth's side-effect import (which monkey-patches transformers,
# peft and trl) is handled by the *entry-point* script (training_code.py)
# ONLY when ``--use_unsloth`` is present.  Importing unsloth here
# unconditionally would pollute non-unsloth training runs, causing
# dtype checks, unexpected kwargs and other failures in the patched
# Trainer classes.  The lazy import in ``_lazy_import_unsloth()`` below
# is safe because it only pulls in ``FastLanguageModel`` — the heavy
# monkey-patching already happened (or didn't) at startup.

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel


# =====================================================================
# UNSLOTH SUPPORT (lazy import – avoids triggering CUDA initialisation
# at module-import time when unsloth is not needed)
# =====================================================================
_UNSLOTH_AVAILABLE = None   # None = not yet checked; True/False after first check
_FastLM = None


def _lazy_import_unsloth() -> bool:
    """Import ``unsloth`` on first use and cache the result.

    Deferring the import prevents unsloth's module-level CUDA calls
    from running when the library isn't actually needed (e.g. standard
    BitsAndBytes + PEFT training).
    """
    global _UNSLOTH_AVAILABLE, _FastLM
    if _UNSLOTH_AVAILABLE is None:
        try:
            from unsloth import FastLanguageModel as FastLM
            _FastLM = FastLM
            _UNSLOTH_AVAILABLE = True
        except ImportError:
            _FastLM = None
            _UNSLOTH_AVAILABLE = False
    return _UNSLOTH_AVAILABLE


def _require_unsloth() -> None:
    """Raise a clear error when unsloth is requested but not installed."""
    if not _lazy_import_unsloth():
        raise ImportError(
            "unsloth is not installed.  Install it with:\n"
            "    pip install unsloth\n"
            "Or remove --use_unsloth / set USE_UNSLOTH=0 to use standard training."
        )


# =====================================================================
# Standard (BitsAndBytes + PEFT) model loading
# =====================================================================

def infer_per_gpu_max_memory(gib: float | None = None) -> dict[int, str] | None:
    """
    Build a ``max_memory`` dict for ``from_pretrained(device_map="auto")``.

    Respects ``MOE_MAX_MEMORY_GIB`` (per-GPU cap) when set; otherwise uses
    ``gib`` or ~95 % of each device’s total VRAM.
    """
    if not torch.cuda.is_available():
        return None
    n = torch.cuda.device_count()
    if n <= 1:
        return None
    env_gib = os.environ.get("MOE_MAX_MEMORY_GIB")
    if env_gib:
        cap = float(env_gib)
    elif gib is not None:
        cap = gib
    else:
        cap = None
    out: dict[int, str] = {}
    for i in range(n):
        if cap is not None:
            out[i] = f"{cap:.0f}GiB"
        else:
            total = torch.cuda.get_device_properties(i).total_memory
            out[i] = f"{int(total * 0.95 / (1024 ** 3))}GiB"
    return out


def get_qwen_moe_lora_config(
    r: int | None = None,
    lora_alpha: int | None = None,
    target_modules: list[str] | None = None,
    tune_router: bool | None = None,
) -> LoraConfig:
    """
    LoRA config for Qwen-style MoE (Qwen1.5-MoE, Qwen3-MoE, etc.).

    Targets attention projections and per-expert ``gate_proj`` / ``up_proj`` /
    ``down_proj``.  Optionally includes the routing ``gate`` when
    ``tune_router`` or env ``TUNE_MOE_ROUTER=1``.
    """
    if tune_router is None:
        tune_router = os.environ.get("TUNE_MOE_ROUTER", "0").lower() in (
            "1",
            "true",
            "yes",
        )
    if target_modules is None:
        targets = list(_QWEN_MOE_LORA_TARGET_MODULES)
        if tune_router:
            targets = list(_QWEN_MOE_ROUTER_MODULE) + targets
    else:
        targets = list(target_modules)
    return get_lora_config(r=r, lora_alpha=lora_alpha, target_modules=targets)


def base_precision() -> str:
    """``nf4`` (default, QLoRA) or ``bf16``, from env ``BASE_PRECISION``."""
    value = os.environ.get("BASE_PRECISION", "nf4").strip().lower() or "nf4"
    if value not in ("nf4", "bf16"):
        raise ValueError(f"BASE_PRECISION must be nf4 or bf16, got {value!r}")
    return value


def _resolve_auto_model_class(model_name: str):
    """Return ``(auto_cls, concrete_cls)`` for causal LM or image-text-to-text checkpoints."""
    from transformers import AutoConfig, MODEL_FOR_CAUSAL_LM_MAPPING
    try:
        config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    except Exception:
        return AutoModelForCausalLM, None
    if type(config) in MODEL_FOR_CAUSAL_LM_MAPPING:
        return AutoModelForCausalLM, MODEL_FOR_CAUSAL_LM_MAPPING[type(config)]
    try:
        from transformers import (
            AutoModelForImageTextToText,
            MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING,
        )
        if type(config) in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING:
            return AutoModelForImageTextToText, MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING[type(config)]
    except ImportError:
        pass
    return AutoModelForCausalLM, None


def _from_pretrained_safe_kernels(auto_cls, model_name: str, pretrained_kwargs: dict):
    """Call ``auto_cls.from_pretrained`` with offline Hub-kernel fallback.

    Transformers >= 5.25 enables ``use_kernels=True`` on CUDA by default and may
    raise in ``HF_HUB_OFFLINE=1`` mode if a ``kernels-community/*`` repo is not
    pre-cached. Honor ``USE_KERNELS=0`` and fall back to ``use_kernels=False``
    on offline kernel-cache errors instead of aborting the job.
    """
    import inspect
    kwargs = dict(pretrained_kwargs)
    sig = inspect.signature(auto_cls.from_pretrained)
    accepts_use_kernels = (
        "use_kernels" in sig.parameters
        or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    )
    use_kernels_env = os.environ.get("USE_KERNELS", "").strip().lower()
    if accepts_use_kernels and use_kernels_env in ("0", "false", "no", "off"):
        kwargs["use_kernels"] = False
    try:
        return auto_cls.from_pretrained(model_name, **kwargs)
    except ValueError as exc:
        msg = str(exc)
        if accepts_use_kernels and ("offline mode" in msg or "kernels-community" in msg):
            print(
                f"[model_utils] Hub kernel unavailable offline ({exc}); "
                "retrying from_pretrained with use_kernels=False.",
                flush=True,
            )
            kwargs["use_kernels"] = False
            return auto_cls.from_pretrained(model_name, **kwargs)
        raise


def load_quantised_model(
    model_name: str,
    device_map: str | dict = "auto",
    max_memory: dict | None = None,
) -> AutoModelForCausalLM:
    """
    Load a base causal language model in 4-bit quantised form using
    ``BitsAndBytesConfig``.  Gradient checkpointing is enabled to save
    memory.  With ``BASE_PRECISION=bf16`` the base stays in bfloat16
    instead (LoRA on a full-precision base, for MoE models that fit one GPU).
    
    Parameters
    ----------
    model_name : str
        HuggingFace Hub identifier of the base model.
    device_map : str | dict
        Device placement strategy.  ``"auto"`` (default) spreads the
        model across all visible GPUs.  A dict like ``{"": "cuda:0"}``
        pins to a single device (used in DDP mode).
    """
    from transformers.utils import is_flash_attn_3_available, is_flash_attn_2_available
    auto_cls, concrete_cls = _resolve_auto_model_class(model_name)
    pretrained_kwargs = {
        "device_map": device_map,
        "trust_remote_code": True,
    }
    if base_precision() == "bf16":
        pretrained_kwargs["torch_dtype"] = torch.bfloat16
    else:
        # Checkpoints stored in ModelOpt NVFP4/MXFP8 (e.g. TML-d24-varloop) carry a
        # config.quantization_config that transformers dequantizes on load; clear it so
        # BitsAndBytesConfig can quantize linear layers cleanly for 4-bit QLoRA.
        from transformers import AutoConfig
        try:
            cfg = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
            qcfg = getattr(cfg, "quantization_config", None)
            if isinstance(qcfg, dict) and qcfg.get("quant_method") == "modelopt":
                cfg.quantization_config = None
                pretrained_kwargs["config"] = cfg
        except Exception:
            pass
        pretrained_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    supports_flash = getattr(concrete_cls, "_supports_flash_attn", True) if concrete_cls is not None else True
    supports_sdpa = getattr(concrete_cls, "_supports_sdpa", True) if concrete_cls is not None else True
    if supports_flash and is_flash_attn_3_available():
        pretrained_kwargs["attn_implementation"] = "flash_attention_3"
    elif supports_flash and is_flash_attn_2_available():
        pretrained_kwargs["attn_implementation"] = "flash_attention_2"
    elif supports_sdpa:
        pretrained_kwargs["attn_implementation"] = "sdpa"
    else:
        pretrained_kwargs["attn_implementation"] = "eager"
    if max_memory is None and device_map == "auto":
        max_memory = infer_per_gpu_max_memory()
    if max_memory is not None:
        pretrained_kwargs["max_memory"] = max_memory
    model = _from_pretrained_safe_kernels(auto_cls, model_name, pretrained_kwargs)
    return model


def _remove_accelerate_hooks_robust(model) -> None:
    """
    Remove accelerate hooks from wrapped models (e.g. PEFT) safely.
    
    ``accelerate.remove_hook_from_submodules`` can fail on wrapper modules when
    attributes are proxied through ``__getattr__`` (as in ``PeftModel``).  In
    that case we retry on likely wrapped/base modules.
    """
    from accelerate.hooks import remove_hook_from_submodules
    
    candidates = [model]
    if hasattr(model, "get_base_model"):
        try:
            base = model.get_base_model()
            if base is not None:
                candidates.append(base)
        except Exception:
            pass
    for attr in ("base_model", "model"):
        obj = getattr(model, attr, None)
        if obj is not None:
            candidates.append(obj)
    
    seen = set()
    for candidate in candidates:
        if candidate is None:
            continue
        obj_id = id(candidate)
        if obj_id in seen:
            continue
        seen.add(obj_id)
        try:
            remove_hook_from_submodules(candidate)
        except AttributeError:
            # PEFT wrappers may proxy _hf_hook and fail on delattr at wrapper
            # level. This is safe to ignore after retrying inner modules.
            continue


def unload_model_to_cpu(model, clear_cuda_cache: bool = True):
    """
    Remove accelerate dispatch hooks (if present) and move model to CPU.
    
    Returns
    -------
    model
        The same model object, now resident on CPU.
    """
    # Import lazily so non-accelerate code paths are not affected.
    # A dispatched model has per-block hooks; remove them first so tensors are
    # materialized correctly before `.to("cpu")`.
    _remove_accelerate_hooks_robust(model)
    model.to("cpu")
    
    if clear_cuda_cache and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model


def save_optimizer_state_to_cpu(optimizer) -> dict:
    """
    Snapshot optimizer state to a CPU-only state dict.
    
    This is intended for temporary model re-creation flows where the model is
    rebuilt on GPUs and optimizer state must be restored afterwards.
    """
    state = deepcopy(optimizer.state_dict())
    for param_state in state.get("state", {}).values():
        for k, v in list(param_state.items()):
            if torch.is_tensor(v):
                param_state[k] = v.detach().to("cpu")
    return state


def load_optimizer_state_from_cpu(optimizer, state_dict: dict, model=None) -> None:
    """
    Restore optimizer state from a CPU snapshot and place tensors correctly.
    
    Parameters
    ----------
    optimizer
        Optimizer instance bound to the *new* model parameters.
    state_dict : dict
        State dictionary produced by :func:`save_optimizer_state_to_cpu`.
    model : optional
        If provided, optimizer tensors are moved to each parameter's current
        device after ``optimizer.load_state_dict(...)``.
    """
    optimizer.load_state_dict(state_dict)
    
    # Align state tensors with the current parameter device placement.
    # This is needed when restoring CPU snapshots into GPU-resident training.
    if model is not None:
        for param in model.parameters():
            if param not in optimizer.state:
                continue
            param_state = optimizer.state[param]
            for k, v in list(param_state.items()):
                if torch.is_tensor(v):
                    param_state[k] = v.to(param.device, non_blocking=True)


def build_optimizer_for_model(model, args):
    # 1) Resolve optimizer implementation from args.optim (e.g. paged_adamw_32bit)
    opt_cls, opt_kwargs = Trainer.get_optimizer_cls_and_kwargs(args, model)

    # 2) Recreate Trainer-style param groups (decay / no-decay)
    decay_names = get_parameter_names(model, ALL_LAYERNORM_LAYERS)
    decay_names = [n for n in decay_names if "bias" not in n]

    grouped = [
        {
            "params": [p for n, p in model.named_parameters() if n in decay_names and p.requires_grad],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if n not in decay_names and p.requires_grad],
            "weight_decay": 0.0,
        },
    ]

    # 3) Create optimizer
    return opt_cls(grouped, **opt_kwargs)


_DEFAULT_LORA_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

# Attention + expert MLP (Qwen1.5-MoE, Qwen3-MoE, Mixtral-style checkpoints).
_QWEN_MOE_LORA_TARGET_MODULES = _DEFAULT_LORA_TARGET_MODULES

# Optional router tuning (set TUNE_MOE_ROUTER=1 in the launch env).
_QWEN_MOE_ROUTER_MODULE = ("gate",)


def get_lora_config(
    r: int | None = None,
    lora_alpha: int | None = None,
    target_modules: list[str] | None = None,
) -> LoraConfig:
    """
    Return the standard LoRA configuration used for both SFT and GRPO
    training.  This ensures consistency when continuing from SFT to GRPO.

    When *use_unsloth* is ``True`` the dropout is forced to 0 because
    unsloth's fused kernels do not support non-zero LoRA dropout.

    Parameters
    ----------
    r, lora_alpha, target_modules
        Optional overrides; when omitted, defaults match the historical
        behaviour (``r=8``, ``lora_alpha=16``, full attention + MLP set).
    """
    _r = 8 if r is None else r
    _alpha = 16 if lora_alpha is None else lora_alpha
    _targets = list(target_modules) if target_modules is not None else list(_DEFAULT_LORA_TARGET_MODULES)
    return LoraConfig(
        r=_r,
        lora_alpha=_alpha,
        target_modules=_targets,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )


def prepare_lora_model(
    base_model: AutoModelForCausalLM,
    lora_config: LoraConfig = None,
) -> AutoModelForCausalLM:
    """
    Inject LoRA adapters into a quantised base model.

    Parameters
    ----------
    base_model : AutoModelForCausalLM
        The base model to add LoRA adapters to.
    lora_config : LoraConfig, optional
        The LoRA configuration to use.  If *None*, :func:`get_lora_config`
        is called.
    """
    if getattr(base_model, "is_loaded_in_4bit", False) or getattr(base_model, "is_loaded_in_8bit", False):
        base_model = prepare_model_for_kbit_training(
            base_model, use_gradient_checkpointing=True,
        )
    else:
        # prepare_model_for_kbit_training would upcast a bf16 base to fp32.
        base_model.gradient_checkpointing_enable()
        base_model.enable_input_require_grads()

    if lora_config is None:
        lora_config = get_lora_config()

    peft_model = get_peft_model(base_model, lora_config)
    peft_model.print_trainable_parameters()
    return peft_model


# =====================================================================
# UNSLOTH MODEL LOADING HELPERS
# =====================================================================


@deprecated("Use load_quantised_model instead")
def load_unsloth_model(
    model_name: str,
    max_seq_length: int = 8192,
    fast_inference: bool = False,
    device_map: str | dict | None = None,
) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Load a base model and tokenizer using unsloth's ``FastLanguageModel``.

    This replaces both :func:`load_quantised_model` **and** the separate
    tokenizer loading step, providing up to 2× faster training and up to
    80 % less VRAM through hand-written Triton kernels.

    Parameters
    ----------
    model_name : str
        HuggingFace Hub identifier of the base model.
    max_seq_length : int
        Maximum sequence length the model will see (default 8192).
    fast_inference : bool
        If *True*, unsloth spins up a vLLM engine alongside the training
        model.  This roughly **doubles** GPU memory usage and should only
        be enabled for GRPO (which needs online generation) on GPUs with
        enough headroom.  Must be *False* for DDP/MIG where each worker
        has limited VRAM (e.g. 12 GB MIG instances).  Default: *False*.
    device_map : str | dict | None
        Device placement strategy forwarded to unsloth / transformers.
        On MIG nodes or DDP, pass ``{"": "cuda:0"}`` to pin to the single
        visible device.  Without this, ``torchrun`` sets ``LOCAL_RANK``
        and transformers' ``caching_allocator_warmup`` may try to probe
        device *N* when only device 0 exists → ``invalid device ordinal``.
        If *None* (default), unsloth picks automatically.

    Returns
    -------
    tuple[AutoModelForCausalLM, AutoTokenizer]
    """
    _require_unsloth()
    kwargs = dict(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=None,           # auto-detect best dtype for the GPU
        load_in_4bit=True,    # 4-bit QLoRA
        fast_inference=fast_inference,
    )
    if device_map is not None:
        kwargs["device_map"] = device_map
    model, tokenizer = _FastLM.from_pretrained(**kwargs)
    if not tokenizer.eos_token:
        tokenizer.add_special_tokens({"eos_token": "</s>"})
    if not tokenizer.pad_token:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


@deprecated("Use prepare_lora_model instead")
def prepare_unsloth_lora_model(
    model,
    lora_config: LoraConfig | None = None,
) -> AutoModelForCausalLM:
    """
    Apply LoRA adapters via unsloth's optimised ``get_peft_model``.

    Replaces :func:`prepare_lora_model` when running in unsloth mode.
    Uses unsloth's own gradient-checkpointing implementation
    (``"unsloth"`` mode) and forces ``lora_dropout=0`` as required by
    the fused Triton kernels.

    Parameters
    ----------
    model
        Base model returned by :func:`load_unsloth_model`.
    lora_config : LoraConfig, optional
        LoRA hyper-parameters.  If *None*, :func:`get_lora_config` is
        used with ``use_unsloth=True``.
    """
    _require_unsloth()
    if lora_config is None:
        lora_config = get_lora_config(use_unsloth=True)

    # ── PEFT / unsloth version compatibility shim ──────────────────────
    # Unsloth ≥ 2026.2 internally passes ``target_parameters`` when it
    # constructs a ``LoraConfig`` inside ``get_peft_model``.  That kwarg
    # was added in PEFT ≥ 0.14; on older PEFT (e.g. 0.13.2) the call
    # explodes with ``TypeError: unexpected keyword argument``.
    #
    # Workaround: temporarily patch ``LoraConfig.__init__`` to silently
    # discard the unknown kwarg, then restore the original immediately
    # after.  If PEFT already supports it, the patch is skipped entirely.
    _needs_patch = (
        "target_parameters"
        not in inspect.signature(LoraConfig.__init__).parameters
    )
    if _needs_patch:
        _orig_lora_init = LoraConfig.__init__

        def _compat_lora_init(self, *args, **kwargs):
            kwargs.pop("target_parameters", None)
            return _orig_lora_init(self, *args, **kwargs)

        LoraConfig.__init__ = _compat_lora_init

    try:
        model = _FastLM.get_peft_model(
            model,
            r=lora_config.r,
            lora_alpha=lora_config.lora_alpha,
            target_modules=list(lora_config.target_modules),
            lora_dropout=0,                             # required by unsloth
            bias="none",
            use_gradient_checkpointing="unsloth",       # long-context optimised
            random_state=42,
        )
    finally:
        if _needs_patch:
            LoraConfig.__init__ = _orig_lora_init

    model.print_trainable_parameters()
    return model


@deprecated("Use load_model_from_adapter instead")
def load_unsloth_model_from_adapter(
    adapter_path: str,
    max_seq_length: int = 8192,
    fast_inference: bool = False,
    device_map: str | dict | None = None,
) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Load a previously saved LoRA adapter on top of an unsloth-optimised
    base model.

    Reads ``adapter_config.json`` to determine the base model, loads it
    via :func:`load_unsloth_model`, then loads the LoRA weights through
    PEFT's ``PeftModel.from_pretrained``.

    Parameters
    ----------
    adapter_path : str
        Directory containing ``adapter_config.json`` and the adapter
        weight files.
    max_seq_length : int
        Maximum sequence length (default 8192).
    fast_inference : bool
        See :func:`load_unsloth_model`.  Default: *False*.
    device_map : str | dict | None
        See :func:`load_unsloth_model`.  Default: *None*.

    Returns
    -------
    tuple[AutoModelForCausalLM, AutoTokenizer]
    """
    _require_unsloth()

    adapter_config_path = os.path.join(adapter_path, "adapter_config.json")
    with open(adapter_config_path, 'r') as f:
        adapter_config = json.load(f)

    base_model_name = adapter_config.get("base_model_name_or_path")
    if not base_model_name:
        raise ValueError(
            f"Could not find base_model_name_or_path in {adapter_config_path}"
        )

    print(f"[Unsloth] Loading base model: {base_model_name}")
    kwargs = dict(
        model_name=base_model_name,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=True,
        fast_inference=fast_inference,
    )
    if device_map is not None:
        kwargs["device_map"] = device_map
    model, tokenizer = _FastLM.from_pretrained(**kwargs)

    if not tokenizer.eos_token:
        tokenizer.add_special_tokens({"eos_token": "</s>"})
    if not tokenizer.pad_token:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[Unsloth] Loading LoRA adapter from: {adapter_path}")
    model = PeftModel.from_pretrained(model, adapter_path, is_trainable=True)
    model.print_trainable_parameters()

    return model, tokenizer


# =====================================================================
# Model / tokenizer synchronisation
# =====================================================================

def smart_sync_model_config(model, tokenizer):
    """
    Synchronise the model's configuration (and generation config) with
    the tokenizer's special-token IDs.

    This prevents the *"The tokenizer has new PAD/BOS/EOS tokens…"*
    warning and ensures the model uses the correct tokens during
    training/generation.

    Parameters
    ----------
    model
        The ``AutoModelForCausalLM`` (or similar) object.
    tokenizer
        The ``AutoTokenizer`` object.

    Returns
    -------
    model
        The updated model with synced configuration.
    """
    token_keys = ["pad_token_id", "bos_token_id", "eos_token_id"]

    for key in token_keys:
        tokenizer_token_id = getattr(tokenizer, key, None)
        model_config_id = getattr(model.config, key, None)

        if tokenizer_token_id is not None and model_config_id != tokenizer_token_id:
            setattr(model.config, key, tokenizer_token_id)
            print(f"Synced {key}: Model config updated to {tokenizer_token_id}")

            if hasattr(model, "generation_config") and model.generation_config is not None:
                setattr(model.generation_config, key, tokenizer_token_id)

    return model


# =====================================================================
# Chat template patching for assistant-only loss
# =====================================================================

def patch_qwen_chat_template_for_assistant_mask(tokenizer) -> bool:
    """Inject ``{% generation %}`` markers into a Qwen2/2.5/3 chat template.

    The stock Qwen2/2.5/3 ``chat_template`` does not wrap assistant blocks in
    ``{% generation %} ... {% endgeneration %}``, which means
    ``tokenizer.apply_chat_template(..., return_assistant_tokens_mask=True)``
    returns an all-zero mask and ``SFTConfig(assistant_only_loss=True)`` is
    unusable.  This helper patches the template in-place so that:

    * user / system / tool turns are *not* in the generation block (loss = -100);
    * the assistant role header ``<|im_start|>assistant\\n`` is *not* in the
      block (it matches what ``add_generation_prompt=True`` emits at inference);
    * everything the assistant actually emits — natural-language content,
      ``<tool_call>{...}</tool_call>`` JSON, and the closing ``<|im_end|>``
      newline — *is* in the block (loss is computed there).

    Returns ``True`` if a patch was applied, ``False`` if the template already
    had generation markers (no-op).  Raises ``RuntimeError`` if the template
    structure doesn't match the known Qwen layout so the caller fails loudly
    instead of silently training on every token.
    """
    tpl = tokenizer.chat_template or ""
    if re.search(r"\{%-?\s*generation\s*-?%\}", tpl):
        return False

    new = tpl.replace(
        '{%- if (message.role == "user") or (message.role == "system" and not loop.first) or (message.role == "assistant" and not message.tool_calls) %}\n'
        "        {{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + '\\n' }}",
        '{%- if (message.role == "user") or (message.role == "system" and not loop.first) %}\n'
        "        {{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + '\\n' }}\n"
        '    {%- elif message.role == "assistant" and not message.tool_calls %}\n'
        "        {{- '<|im_start|>' + message.role + '\\n' }}\n"
        "        {%- generation %}\n"
        "        {{- message.content + '<|im_end|>' + '\\n' }}\n"
        "        {%- endgeneration %}",
    ).replace(
        '{%- elif message.role == "assistant" %}\n'
        "        {{- '<|im_start|>' + message.role }}\n"
        "        {%- if message.content %}\n"
        "            {{- '\\n' + message.content }}\n"
        "        {%- endif %}",
        '{%- elif message.role == "assistant" %}\n'
        "        {{- '<|im_start|>' + message.role + '\\n' }}\n"
        "        {%- generation %}\n"
        "        {%- if message.content %}\n"
        "            {{- message.content }}\n"
        "        {%- endif %}",
    ).replace(
        "        {%- endfor %}\n        {{- '<|im_end|>\\n' }}\n    {%- elif message.role == \"tool\" %}",
        "        {%- endfor %}\n        {{- '<|im_end|>\\n' }}\n        {%- endgeneration %}\n    {%- elif message.role == \"tool\" %}",
    )

    if new == tpl:
        # Qwen3 2507 (Instruct, incl. Qwen3-30B-A3B MoE): one assistant branch
        # that writes content, tool calls and <|im_end|> in sequence.
        new = tpl.replace(
            '{%- elif message.role == "assistant" %}\n'
            "        {{- '<|im_start|>' + message.role + '\\n' + content }}",
            '{%- elif message.role == "assistant" %}\n'
            "        {{- '<|im_start|>' + message.role + '\\n' }}\n"
            "        {%- generation %}\n"
            "        {{- content }}",
        ).replace(
            "        {{- '<|im_end|>\\n' }}\n    {%- elif message.role == \"tool\" %}",
            "        {{- '<|im_end|>\\n' }}\n        {%- endgeneration %}\n    {%- elif message.role == \"tool\" %}",
        )
        expected = 1
    else:
        expected = 2
    if new == tpl or new.count("{%- generation %}") != expected or new.count("{%- endgeneration %}") != expected:
        raise RuntimeError(
            "patch_qwen_chat_template_for_assistant_mask: could not locate the "
            "expected Qwen2/2.5/3 template patterns. Inspect "
            "tokenizer.chat_template; the upstream template may have changed."
        )

    tokenizer.chat_template = new
    return True


def patch_granite_chat_template_for_assistant_mask(tokenizer) -> bool:
    """Inject ``{% generation %}`` markers into a Granite 3.x/4.1 chat template.

    IBM Granite 3.x/4.1 instruct templates render assistant turns as::

        <|start_of_role|>assistant<|end_of_role|>{content}{tool_calls}<|end_of_text|>

    without ``{% generation %}``, so ``return_assistant_tokens_mask=True`` is
    all zeros and ``SFTConfig(assistant_only_loss=True)`` cannot work.  This
    helper wraps assistant *content* (and tool-call JSON / EOS) in a generation
    block while leaving the role header outside it — matching
    ``add_generation_prompt=True``, which emits only
    ``<|start_of_role|>assistant<|end_of_role|>``.

    Granite 4.2 uses ChatML (``im_start``) with XML tool calls; that layout is
    handled by :func:`patch_granite42_chat_template_for_assistant_mask`.

    Returns ``True`` if a patch was applied, ``False`` if generation markers
    were already present.  Raises ``RuntimeError`` if the template is not the
    known Granite layout.
    """
    tpl = tokenizer.chat_template or ""
    if re.search(r"\{%-?\s*generation\s*-?%\}", tpl):
        return False

    new = tpl.replace(
        "    {%- elif message.role == 'assistant' %}\n"
        "        {{- '<|start_of_role|>' + message.role + '<|end_of_role|>' + content.val }}\n",
        "    {%- elif message.role == 'assistant' %}\n"
        "        {{- '<|start_of_role|>' + message.role + '<|end_of_role|>' }}\n"
        "        {%- generation %}\n"
        "        {{- content.val }}\n",
    ).replace(
        "        {%- endif %}\n"
        "        {{- '<|end_of_text|>\\n' }}\n"
        "    {%- elif message.role == 'tool' %}",
        "        {%- endif %}\n"
        "        {{- '<|end_of_text|>\\n' }}\n"
        "        {%- endgeneration %}\n"
        "    {%- elif message.role == 'tool' %}",
    )

    if (
        new == tpl
        or new.count("{%- generation %}") != 1
        or new.count("{%- endgeneration %}") != 1
    ):
        raise RuntimeError(
            "patch_granite_chat_template_for_assistant_mask: could not locate the "
            "expected Granite template patterns. Inspect tokenizer.chat_template; "
            "the upstream ibm-granite chat_template.jinja may have changed."
        )

    tokenizer.chat_template = new
    return True


def _is_granite42_chat_template(tpl: str) -> bool:
    """True for Granite 4.2 ChatML jinja (thinking + XML ``<function=`` tools)."""
    return (
        "im_start" in tpl
        and "enable_thinking" in tpl
        and "<function=" in tpl
        and "start_of_role" not in tpl
    )


def patch_granite42_chat_template_for_assistant_mask(tokenizer) -> bool:
    """Inject ``{% generation %}`` markers into a Granite 4.2 ChatML template.

    ``ibm-granite/granite-4.2-*`` uses ChatML (``<|im_start|>``) with
    ``enable_thinking`` and XML tool calls (``<function=`` / ``<parameter=``),
    not Granite 4.1's ``start_of_role`` layout.  Stock jinja has no
    ``{% generation %}`` markers.

    Assistant *content* (thinking, XML tool calls, ``<|im_end|>``) is wrapped
    in a generation block; ``<|im_start|>assistant\\n`` stays outside so it
    matches ``add_generation_prompt=True`` (``<|im_start|>assistant\\n<think>\\n``
    when thinking is on).

    Returns ``True`` if a patch was applied, ``False`` if generation markers
    were already present.  Raises ``RuntimeError`` if the template is not the
    known Granite 4.2 layout.
    """
    tpl = tokenizer.chat_template or ""
    if re.search(r"\{%-?\s*generation\s*-?%\}", tpl):
        return False

    new = (
        tpl.replace(
            "            {{- '<|im_start|>assistant\\n' }}\n"
            "                {%- set include_content = not (truncate_history_thinking and loop.index0 < ns.last_user_idx) %}",
            "            {{- '<|im_start|>assistant\\n' }}\n"
            "                {%- generation %}\n"
            "                {%- set include_content = not (truncate_history_thinking and loop.index0 < ns.last_user_idx) %}",
        ).replace(
            "                {{- '<|im_end|>\\n' }}\n"
            "        {%- else %}\n"
            "            {# Assistant message doesn't have tool calls. #}",
            "                {{- '<|im_end|>\\n' }}\n"
            "                {%- endgeneration %}\n"
            "        {%- else %}\n"
            "            {# Assistant message doesn't have tool calls. #}",
        ).replace(
            "                {{- '<|im_start|>assistant\\n' ~ (content | default('', true) | string | trim) ~ '<|im_end|>\\n' }}",
            "                {{- '<|im_start|>assistant\\n' }}\n"
            "                {%- generation %}\n"
            "                {{- (content | default('', true) | string | trim) ~ '<|im_end|>\\n' }}\n"
            "                {%- endgeneration %}",
        ).replace(
            "                    {{- '<|im_start|>assistant\\n' ~ c ~ '<|im_end|>\\n' }}",
            "                    {{- '<|im_start|>assistant\\n' }}\n"
            "                    {%- generation %}\n"
            "                    {{- c ~ '<|im_end|>\\n' }}\n"
            "                    {%- endgeneration %}",
        ).replace(
            "                    {{- '<|im_start|>assistant\\n<|im_end|>\\n' }}",
            "                    {{- '<|im_start|>assistant\\n' }}\n"
            "                    {%- generation %}\n"
            "                    {{- '<|im_end|>\\n' }}\n"
            "                    {%- endgeneration %}",
        )
    )

    if (
        new == tpl
        or new.count("{%- generation %}") != 4
        or new.count("{%- endgeneration %}") != 4
    ):
        raise RuntimeError(
            "patch_granite42_chat_template_for_assistant_mask: could not locate "
            "the expected Granite 4.2 ChatML patterns. Inspect "
            "tokenizer.chat_template; the upstream ibm-granite chat_template.jinja "
            "may have changed."
        )

    tokenizer.chat_template = new
    return True


def patch_chat_template_for_assistant_mask(tokenizer) -> bool:
    """Dispatch assistant-mask patching for Qwen ChatML or Granite templates.

    No-op (returns ``False``) when the template already contains
    ``{% generation %}``.  Routes Granite 3.x/4.1 (``start_of_role``),
    Granite 4.2 (ChatML + ``enable_thinking`` + XML ``<function=``), and
    Qwen (``im_start``) to the format-specific patchers.  Raises if the
    template is none of these and has no generation markers, so SFT does
    not silently train on every token.
    """
    tpl = tokenizer.chat_template or ""
    if re.search(r"\{%-?\s*generation\s*-?%\}", tpl):
        return False
    if "start_of_role" in tpl and "end_of_role" in tpl:
        return patch_granite_chat_template_for_assistant_mask(tokenizer)
    if _is_granite42_chat_template(tpl):
        return patch_granite42_chat_template_for_assistant_mask(tokenizer)
    if "im_start" in tpl:
        return patch_qwen_chat_template_for_assistant_mask(tokenizer)
    raise RuntimeError(
        "patch_chat_template_for_assistant_mask: tokenizer.chat_template has no "
        "{% generation %} markers and is neither Qwen ChatML, Granite "
        "start_of_role, nor Granite 4.2 ChatML. Inspect the template before "
        "running assistant_only_loss=True."
    )


# =====================================================================
# Standard adapter loading (no unsloth)
# =====================================================================

def load_model_from_adapter(
    adapter_path: str,
    device_map: str | dict = "auto",
) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Load a previously fine-tuned model from a saved adapter directory.

    This function reads the adapter configuration to determine the base
    model, loads the quantised base model, and then loads the LoRA
    adapters on top.  The tokenizer is loaded from the base model.

    Parameters
    ----------
    adapter_path : str
        Path to the directory containing the saved adapter files
        (``adapter_config.json``, ``adapter_model.safetensors``,
        tokenizer files, etc.)
    device_map : str | dict
        Device placement strategy passed through to
        :func:`load_quantised_model`.  ``"auto"`` (default) spreads the
        model across all visible GPUs; a dict like ``{"": "cuda:0"}``
        pins to a single device (used in DDP mode).

    Returns
    -------
    tuple[AutoModelForCausalLM, AutoTokenizer]
        The model with loaded LoRA adapters and the tokenizer.
    """
    # Fail fast and loudly: a missing/incorrect path must not return
    # ``(None, None)`` — that only defers the failure to a cryptic
    # ``'NoneType' object has no attribute 'config'`` much later.
    if not os.path.isdir(adapter_path):
        raise FileNotFoundError(
            f"load_model_from_adapter: adapter/checkpoint directory does not exist: "
            f"{adapter_path!r} (resolved: {os.path.abspath(adapter_path)}, "
            f"cwd: {os.getcwd()}). Check --resume_from / RESUME_FROM in your launch config."
        )

    # SFT checkpoints keep adapter_config.json at the top level; legacy
    # dual-adapter bundles nest it under combined/policy/.
    _candidates = [
        os.path.join(adapter_path, "adapter_config.json"),
        os.path.join(adapter_path, "combined", "policy", "adapter_config.json"),
    ]
    adapter_config_path = next((p for p in _candidates if os.path.exists(p)), None)
    if adapter_config_path is None:
        raise FileNotFoundError(
            "load_model_from_adapter: no adapter_config.json found under "
            f"{adapter_path!r}. Looked in: "
            + ", ".join(os.path.abspath(p) for p in _candidates)
            + ". Ensure the path points at a PEFT/LoRA checkpoint directory."
        )

    with open(adapter_config_path, 'r') as f:
        adapter_config = json.load(f)

    base_model_name = adapter_config.get("base_model_name_or_path")
    if not base_model_name:
        raise ValueError(
            f"Could not find base_model_name_or_path in {adapter_config_path}"
        )

    print(f"Loading base model: {base_model_name}")

    tokenizer_config_path = os.path.join(adapter_path, "tokenizer_config.json")
    if os.path.exists(tokenizer_config_path):
        print(f"Loading tokenizer from adapter directory: {adapter_path}")
        tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    else:
        print(f"Loading tokenizer from base model: {base_model_name}")
        tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)

    if not tokenizer.eos_token:
        tokenizer.add_special_tokens({"eos_token": "</s>"})
    if not tokenizer.pad_token:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = load_quantised_model(base_model_name, device_map=device_map)
    if getattr(base_model, "is_loaded_in_4bit", False) or getattr(base_model, "is_loaded_in_8bit", False):
        base_model = prepare_model_for_kbit_training(
            base_model, use_gradient_checkpointing=True,
        )
    else:
        # prepare_model_for_kbit_training would upcast a bf16 base to fp32.
        base_model.gradient_checkpointing_enable()
        base_model.enable_input_require_grads()

    # Sanitize adapter_config.json: strip keys that are not valid PEFT/LoRA
    # parameters.  Older checkpoints may contain 'max_model_length' injected
    # by ContextLengthHistogramCallback, which causes PeftModel.from_pretrained
    # to crash with "LoraConfig.__init__() got an unexpected keyword argument".
    _NON_PEFT_KEYS = {"max_model_length", "max_position_embeddings"}
    _adapter_cfg_path = os.path.join(adapter_path, "adapter_config.json")
    if os.path.exists(_adapter_cfg_path):
        with open(_adapter_cfg_path, "r") as _f:
            _cfg = json.load(_f)
        _removed = {k: _cfg.pop(k) for k in _NON_PEFT_KEYS if k in _cfg}
        if _removed:
            with open(_adapter_cfg_path, "w") as _f:
                json.dump(_cfg, _f, indent=2)
            print(f"[load_model_from_adapter] Removed non-PEFT keys from adapter_config.json: {list(_removed.keys())}")

    print(f"Loading LoRA adapter from: {adapter_path}")
    model = PeftModel.from_pretrained(base_model, adapter_path, is_trainable=True)
    model.print_trainable_parameters()

    return model, tokenizer


# =====================================================================
# QLoRA-faithful export for evaluation serving
# =====================================================================

def export_qlora_merged_bf16(
    adapter_path: str,
    output_dir: str,
    device_map: str | dict | None = None,
) -> str:
    """
    Materialise the exact bf16 weights that GRPO training pushed to its vLLM
    server (see ``DualAdapterGRPOTrainer._move_model_to_vllm``):

        ``W' = dequantize_4bit(W_nf4) + B·A·scaling``

    for every LoRA-targeted linear layer.  Embeddings, norms, biases and
    ``lm_head`` keep the clean Hub values — training never quantised them.

    Serving the *Hub* bf16 checkpoint with the LoRA mounted dynamically is
    NOT equivalent: the adapter was trained against the NF4-quantised base,
    so evaluation must reproduce the dequantised base, not the clean one.

    Requires a CUDA device (bitsandbytes dequantisation) and roughly
    2x model-size CPU RAM.  Writes a standard HF model directory (weights +
    config + tokenizer) that vLLM / transformers can serve directly without
    ``enable_lora``.

    Parameters
    ----------
    adapter_path : str
        Directory with ``adapter_config.json`` + ``adapter_model.safetensors``
        (e.g. ``grpo_7b_exper1/checkpoint-10/policy``).
    output_dir : str
        Destination directory for the merged bf16 model.
    device_map : str | dict, optional
        Placement for the temporary 4-bit load (default: ``cuda:0``).

    Returns
    -------
    str
        *output_dir*, for chaining.
    """
    import gc
    import bitsandbytes as bnb

    with open(os.path.join(adapter_path, "adapter_config.json")) as f:
        base_model_name = json.load(f)["base_model_name_or_path"]

    if device_map is None:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "export_qlora_merged_bf16 requires a CUDA device for "
                "bitsandbytes 4-bit dequantisation."
            )
        device_map = {"": "cuda:0"}

    print(f"[export_qlora_merged_bf16] Loading 4-bit base: {base_model_name}")
    base_model = load_quantised_model(base_model_name, device_map=device_map)
    print(f"[export_qlora_merged_bf16] Loading adapter: {adapter_path}")
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()

    merged_sd: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        # LoRA-wrapped linears: dequantise base + fold active adapter deltas.
        for name, module in model.named_modules():
            if hasattr(module, "lora_A") and hasattr(module, "base_layer"):
                base_layer = module.base_layer
                if hasattr(base_layer.weight, "quant_state"):
                    w = bnb.functional.dequantize_4bit(
                        base_layer.weight.data, base_layer.weight.quant_state
                    ).to(torch.bfloat16)
                else:
                    w = base_layer.weight.data.clone().to(torch.bfloat16)
                for adapter_name in module.active_adapters:
                    if adapter_name in module.lora_A:
                        lora_A = module.lora_A[adapter_name].weight.to(w.device, torch.bfloat16)
                        lora_B = module.lora_B[adapter_name].weight.to(w.device, torch.bfloat16)
                        w += (lora_B @ lora_A) * module.scaling[adapter_name]
                hf_name = name.replace("base_model.model.", "") + ".weight"
                merged_sd[hf_name] = w.cpu()
        # Quantised linears WITHOUT LoRA (none with the default target set,
        # but kept for safety): dequantise only.
        for name, module in model.named_modules():
            if isinstance(module, bnb.nn.Linear4bit):
                hf_name = (
                    name.replace("base_model.model.", "").replace(".base_layer", "")
                    + ".weight"
                )
                if hf_name not in merged_sd:
                    merged_sd[hf_name] = (
                        bnb.functional.dequantize_4bit(
                            module.weight.data, module.weight.quant_state
                        )
                        .to(torch.bfloat16)
                        .cpu()
                    )

    del model, base_model
    gc.collect()
    torch.cuda.empty_cache()

    print(f"[export_qlora_merged_bf16] Writing merged bf16 model to: {output_dir}")
    auto_cls, _ = _resolve_auto_model_class(base_model_name)
    clean_model = auto_cls.from_pretrained(
        base_model_name,
        dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
    )
    missing, unexpected = clean_model.load_state_dict(merged_sd, strict=False)
    # ``missing`` is expected: embeddings / norms / biases / lm_head keep the
    # clean Hub values.  ``unexpected`` means our name mapping broke.
    if unexpected:
        raise RuntimeError(
            f"export_qlora_merged_bf16: {len(unexpected)} unexpected keys "
            f"(name-mapping mismatch), e.g. {unexpected[:3]}"
        )
    n_replaced = len(merged_sd)
    print(
        f"[export_qlora_merged_bf16] Replaced {n_replaced} linear weights; "
        f"{len(missing)} params kept from the clean base."
    )
    clean_model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    tokenizer.save_pretrained(output_dir)

    del clean_model, merged_sd
    gc.collect()
    return output_dir
