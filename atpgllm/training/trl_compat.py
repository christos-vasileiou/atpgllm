"""Compatibility helpers bridging TRL 0.26 (myenv) and TRL 1.x (myenv-inkling)."""

from __future__ import annotations

import contextlib
import importlib.metadata
import os
from functools import lru_cache


@lru_cache(maxsize=1)
def is_trl_v1() -> bool:
    """Return True when the installed TRL release is 1.0 or newer."""
    try:
        from packaging.version import Version
        return Version(importlib.metadata.version("trl")) >= Version("1.0.0")
    except Exception:
        try:
            from trl import GRPOTrainer
            return hasattr(GRPOTrainer, "_tokenize_prompts")
        except Exception:
            return False


def flatten_vllm_logprobs(logprobs):
    """Normalize TRL 1.x 3D vLLM logprobs (B, L, K) down to 2D (B, L) floats.

    TRL 0.26 returns 2D ``list[list[float]]`` directly; TRL 1.x returns 3D
    ``list[list[list[float | None]]]`` where index 0 is the sampled token's
    logprob when ``logprobs=0``. Leaves 2D inputs and ``None`` unchanged.
    """
    if not logprobs:
        return logprobs
    return [
        [lp[0] if isinstance(lp, (list, tuple)) else lp for lp in seq]
        for seq in logprobs
    ]


def build_vllm_generate_sampling_params(trainer, *, n: int, max_tokens: int) -> dict:
    """Build kwargs for ``vllm_client.generate(...)`` across TRL 0.26 and 1.x."""
    regex = getattr(
        trainer,
        "guided_decoding_regex",
        getattr(trainer.args, "vllm_structured_outputs_regex", None),
    )
    if is_trl_v1():
        return {
            "n": n,
            "repetition_penalty": trainer.repetition_penalty,
            "temperature": trainer.temperature,
            "top_p": trainer.top_p,
            "top_k": 0 if trainer.top_k is None else trainer.top_k,
            "min_p": 0.0 if trainer.min_p is None else trainer.min_p,
            "max_tokens": max_tokens,
            "structured_outputs_regex": regex,
            "generation_kwargs": trainer.args.generation_kwargs,
        }
    return {
        "n": n,
        "repetition_penalty": trainer.repetition_penalty,
        "temperature": trainer.temperature,
        "top_p": trainer.top_p,
        "top_k": -1 if trainer.top_k is None else trainer.top_k,
        "min_p": 0.0 if trainer.min_p is None else trainer.min_p,
        "max_tokens": max_tokens,
        "guided_decoding_regex": regex,
        "generation_kwargs": trainer.args.generation_kwargs,
    }


def prepare_train_dataset_for_trl_init(train_dataset):
    """Wrap non-HF map-style datasets (e.g. RollingPromptBuffer) for TRL 1.x __init__.

    TRL 1.x enforces ``isinstance(train_dataset, (Dataset, IterableDataset))`` in
    ``GRPOTrainer.__init__``, even though map-style training only reads
    ``len(self.train_dataset)`` and ``self.train_dataset[i]`` via ``RepeatSampler``
    and ``DataLoader``. Pass a 1-row placeholder ``Dataset`` into ``super().__init__``
    and restore ``self.train_dataset = original`` immediately afterward.
    """
    if train_dataset is None or not is_trl_v1():
        return train_dataset, False
    from datasets import Dataset, IterableDataset

    if isinstance(train_dataset, (Dataset, IterableDataset)):
        return train_dataset, False
    placeholder = Dataset.from_dict({"prompt": [[{"role": "user", "content": ""}]]})
    return placeholder, True


def normalize_logged_completions_for_wandb(logs: dict | None) -> None:
    """Ensure every logged completion row has a uniform schema for ``wandb.Table``.

    TRL 1.x logs ``self._logs["completion"]`` via ``wandb.Table(dataframe=df)``.
    W&B rejects a table when one row has ``{"role", "content"}`` and another has
    extra keys such as ``reasoning_content``, ``tool_calls``, or ``name``.
    Fold any extra message fields into ``content`` so every conversational row
    has the uniform ``list[{"role": str, "content": str}]`` schema.
    """
    if not isinstance(logs, dict):
        return
    completions = logs.get("completion")
    if not completions:
        return
    import json

    normalized = []
    for entry in completions:
        if isinstance(entry, list):
            clean_msgs = []
            for msg in entry:
                if isinstance(msg, dict):
                    role = str(msg.get("role", ""))
                    parts = []
                    reasoning = msg.get("reasoning_content")
                    if reasoning:
                        parts.append(f"<think>\n{reasoning}\n</think>")
                    content = msg.get("content")
                    if content is not None and content != "":
                        parts.append(content if isinstance(content, str) else json.dumps(content, ensure_ascii=False))
                    tool_calls = msg.get("tool_calls")
                    if tool_calls:
                        parts.append(json.dumps({"tool_calls": tool_calls}, ensure_ascii=False))
                    name = msg.get("name")
                    if name and role == "tool":
                        role = f"tool:{name}"
                    clean_msgs.append({"role": role, "content": "\n".join(parts)})
                else:
                    clean_msgs.append({"role": "", "content": str(msg)})
            normalized.append(clean_msgs)
        else:
            normalized.append(entry)
    completions.clear()
    completions.extend(normalized)


def sync_trl_v1_trainer_attrs(trainer) -> None:
    """Expose TRL 0.26 attribute names on TRL 1.x GRPOTrainer subclasses."""
    if not hasattr(trainer, "vllm_client") and hasattr(trainer, "vllm_generation"):
        trainer.vllm_client = getattr(trainer.vllm_generation, "vllm_client", None)
    if not hasattr(trainer, "guided_decoding_regex"):
        trainer.guided_decoding_regex = getattr(
            trainer.args, "vllm_structured_outputs_regex", None
        )
    if not hasattr(trainer, "vllm_tensor_parallel_size"):
        trainer.vllm_tensor_parallel_size = getattr(
            trainer.args, "vllm_tensor_parallel_size", 1
        )
    if not hasattr(trainer, "eos_token_id"):
        eos_ids = getattr(trainer, "eos_token_ids", None)
        if eos_ids:
            trainer.eos_token_id = eos_ids[0]
        else:
            trainer.eos_token_id = getattr(trainer.processing_class, "eos_token_id", None)
    if not hasattr(trainer, "pad_token_id"):
        tok = getattr(trainer, "_tokenizer", trainer.processing_class)
        trainer.pad_token_id = getattr(tok, "pad_token_id", None)


@contextlib.contextmanager
def vllm_lora_server_init_context(args):
    """Allow TRL 1.x server-mode HTTP VLLMClient without local ``vllm`` or NCCL.

    In multi-venv Inkling setups the trainer runs in ``myenv-inkling`` (no local
    ``vllm`` wheel) while ``trl vllm-serve`` runs in ``myenv-inkling-vllm`` and
    weights sync via HTTP ``/v1/load_lora_adapter`` (``VLLM_SYNC_MODE=lora``).
    TRL 1.x's ``VLLMGeneration._init_vllm`` and ``VLLMClient.__init__`` gate on
    local ``is_vllm_available()`` and call ``init_communicator()`` for NCCL even
    though HTTP generation and LoRA hot-reloading only need ``requests``.
    """
    use_vllm = bool(getattr(args, "use_vllm", False))
    vllm_mode = getattr(args, "vllm_mode", None)
    sync_mode = os.environ.get("VLLM_SYNC_MODE", "full").strip().lower()
    if not (use_vllm and vllm_mode == "server" and is_trl_v1()):
        yield
        return

    import trl.generation.vllm_client as vc_mod
    import trl.generation.vllm_generation as vg_mod
    from trl.import_utils import is_vllm_available

    need_vllm_bypass = not is_vllm_available()
    skip_communicator = sync_mode == "lora"
    if not (need_vllm_bypass or skip_communicator):
        yield
        return

    orig_vg_avail = vg_mod.is_vllm_available
    orig_vc_avail = vc_mod.is_vllm_available
    orig_init_comm = vc_mod.VLLMClient.init_communicator
    try:
        if need_vllm_bypass:
            vg_mod.is_vllm_available = lambda *a, **kw: True
            vc_mod.is_vllm_available = lambda *a, **kw: True
        if skip_communicator:
            vc_mod.VLLMClient.init_communicator = lambda self, device=0: None
        yield
    finally:
        vg_mod.is_vllm_available = orig_vg_avail
        vc_mod.is_vllm_available = orig_vc_avail
        vc_mod.VLLMClient.init_communicator = orig_init_comm
