"""Construct graph/Q-Former stacks from validated alignment checkpoints."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def local_pretrained(name: str) -> str:
    """``name`` itself, or its local Hub snapshot when ``HF_HUB_OFFLINE`` is on.

    With a Hub id, transformers 4.57's tokenizer loader (``_patch_mistral_regex``)
    asks the Hub API for the model's info even with ``local_files_only``, so an
    offline load by id fails (juno pilot 473238). A local snapshot path skips
    that call and loads the same files."""
    offline = os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes", "on")
    if not offline or Path(name).exists():
        return name
    from huggingface_hub import snapshot_download

    return snapshot_download(name, local_files_only=True)

from atpgllm.graph.checkpoints import (
    STAGE_GRAPH_TEXT_ALIGNMENT,
    load_stage_checkpoint,
)
from atpgllm.graph.gate_features import GateAttributeVocab
from atpgllm.graph.models_stage1 import GraphQFormer, NetlistGraphEncoder

RETEST_FORMAT = "bridges_retest_v1"


def _substate(state: dict[str, Any], prefix: str) -> dict[str, Any]:
    dotted = prefix + "."
    return {
        key[len(dotted):]: value
        for key, value in state.items()
        if key.startswith(dotted)
    }


def load_aligned_graph_stack(
    checkpoint_path: str | Path,
    vocab: GateAttributeVocab,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load only inference-time graph modules, without the Stage-1 text encoder.

    Accepts:
    - Stage-1 graph-text alignment checkpoints
    - BRIDGES re-test checkpoints (``train_retest``, both ``gin`` and ``sweep``)
    - Explicit generative graph checkpoints (``train_gen_explicit``, ``ar`` and ``diffusion``)
    """
    import torch

    peek = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    if isinstance(peek, dict) and peek.get("format") == RETEST_FORMAT:
        return _load_retest_stack(peek, vocab)
    if isinstance(peek, dict) and peek.get("arch") in ("ar", "diffusion") and "model" in peek and "vocab" in peek:
        return _load_gen_explicit_stack(peek, vocab)
    checkpoint = load_stage_checkpoint(
        checkpoint_path,
        expected_stages=[STAGE_GRAPH_TEXT_ALIGNMENT],
        vocab=vocab,
    )
    architecture = checkpoint["architecture"]
    graph_config = dict(architecture["graph_encoder"])
    graph_encoder = NetlistGraphEncoder(vocab=vocab, **graph_config)
    q_former = GraphQFormer(
        d_node=graph_encoder.out_dim,
        hidden_dim=architecture["qformer_hidden_dim"],
        num_queries=architecture["num_queries"],
        num_layers=architecture["qformer_layers"],
        num_heads=architecture["qformer_heads"],
        ffn_dim=(
            architecture.get("qformer_ffn_multiplier", 4)
            * architecture["qformer_hidden_dim"]
        ),
        cross_attn_every_n=architecture["qformer_cross_every_n"],
        dropout=architecture.get("qformer_dropout", 0.0),
    )
    model_state = checkpoint["states"]["model"]
    graph_encoder.load_state_dict(
        _substate(model_state, "graph_encoder"),
        strict=True,
    )
    q_former.load_state_dict(
        _substate(model_state, "q_former"),
        strict=True,
    )
    return graph_encoder, q_former, checkpoint


def _match_saved_vocab(saved_dict: dict[str, Any], vocab: GateAttributeVocab) -> GateAttributeVocab:
    saved = GateAttributeVocab.from_dict(saved_dict)
    if saved.fingerprint == vocab.with_state_cells().fingerprint:
        return saved
    if saved.fingerprint != vocab.fingerprint:
        raise ValueError("graph checkpoint was trained with another gate vocabulary")
    return vocab


def _load_retest_stack(payload: dict[str, Any], vocab: GateAttributeVocab):
    """Encoder (``gin`` or ``sweep``) and role Q-Former from a ``train_retest`` checkpoint."""
    from atpgllm.graph.retest_qformer import RoleQueryFormer

    a = payload["args"]
    encoder = a.get("encoder", "gin")
    vocab = _match_saved_vocab(payload["vocab"], vocab)
    if encoder == "gin":
        graph_encoder: Any = NetlistGraphEncoder(
            vocab=vocab,
            node_dim=a["node_dim"],
            gin_hidden_dim=a["node_dim"],
            gin_num_layers=a["gin_layers"],
        )
    elif encoder == "sweep":
        from atpgllm.graph.sweep_encoder import SweepEncoder

        graph_encoder = SweepEncoder(
            vocab=vocab,
            node_dim=a["node_dim"],
            heads=a.get("sweep_heads", a.get("heads", 4)),
            rounds=a.get("sweep_rounds", a.get("rounds", 1)),
            dual=bool(a.get("dual", False)),
            local_features=bool(a.get("local_features", False)),
        )
    else:
        raise ValueError(f"Unsupported graph encoder {encoder!r}; expected 'gin' or 'sweep'")

    q_former = RoleQueryFormer(
        d_node=graph_encoder.out_dim,
        hidden_dim=a["q_hidden"],
        slots_per_role=a["slots"],
        num_layers=a["q_layers"],
    )
    state = payload["model"]
    graph_encoder.load_state_dict(_substate(state, "encoder"), strict=True)
    q_former.load_state_dict(_substate(state, "q_former"), strict=True)
    architecture = {
        "format": RETEST_FORMAT,
        "encoder_type": encoder,
        "graph_encoder": dict(graph_encoder.config),
        "qformer": "role_query_former",
        "qformer_hidden_dim": a["q_hidden"],
        "num_queries": q_former.num_queries,
        "slots_per_role": a["slots"],
        "qformer_layers": a["q_layers"],
        "train_step": payload.get("step"),
    }
    return graph_encoder, q_former, {"architecture": architecture, "stage": "bridges_retest", "vocab": vocab}


def _load_gen_explicit_stack(payload: dict[str, Any], vocab: GateAttributeVocab):
    """Encoder (``SweepEncoder`` / ``AssignmentSweepEncoder``) and ``RoleQueryFormer`` from ``train_gen_explicit``."""
    from atpgllm.graph.retest_qformer import RoleQueryFormer

    arch = payload["arch"]
    a = payload.get("args") or {}
    vocab = _match_saved_vocab(payload["vocab"], vocab)
    node_dim = a.get("node_dim", 256)
    heads = a.get("sweep_heads", 4)
    rounds = a.get("sweep_rounds", 1)
    dual = bool(a.get("dual", False))
    local_features = bool(a.get("local_features", False))

    if arch == "ar":
        from atpgllm.graph.sweep_encoder import SweepEncoder

        graph_encoder: Any = SweepEncoder(
            vocab=vocab,
            node_dim=node_dim,
            heads=heads,
            rounds=rounds,
            dual=dual,
            local_features=local_features,
        )
    elif arch == "diffusion":
        from atpgllm.graph.gen_diffusion import AssignmentSweepEncoder

        graph_encoder = AssignmentSweepEncoder(
            vocab=vocab,
            node_dim=node_dim,
            heads=heads,
            rounds=rounds,
            dual=dual,
            local_features=local_features,
        )
    else:
        raise ValueError(f"Unsupported gen_explicit arch {arch!r}")

    q_hidden = a.get("q_hidden", 512)
    slots = a.get("slots", 4)
    q_layers = a.get("q_layers", 6)
    q_former = RoleQueryFormer(
        d_node=graph_encoder.out_dim,
        hidden_dim=q_hidden,
        slots_per_role=slots,
        num_layers=q_layers,
    )
    state = payload["model"]
    graph_encoder.load_state_dict(_substate(state, "encoder"), strict=True)
    q_former.load_state_dict(_substate(state, "q_former"), strict=True)
    architecture = {
        "format": f"gen_explicit_{arch}",
        "encoder_type": "sweep" if arch == "ar" else "assignment_sweep",
        "graph_encoder": dict(graph_encoder.config),
        "qformer": "role_query_former",
        "qformer_hidden_dim": q_hidden,
        "num_queries": q_former.num_queries,
        "slots_per_role": slots,
        "qformer_layers": q_layers,
        "train_step": payload.get("step"),
    }
    return graph_encoder, q_former, {"architecture": architecture, "stage": f"gen_explicit_{arch}", "vocab": vocab}
