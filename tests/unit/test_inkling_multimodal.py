"""Unit tests for Phase 4: Inkling2Loop multimodal graph modality, Stage A hints, and dual-adapter GDPO carry-over."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
from torch import nn
from torch_geometric.data import Batch

from atpgllm.graph.dataset import record_to_pyg
from atpgllm.graph.gate_features import GateAttributeVocab
from atpgllm.graph.models_stage1 import NetlistGraphEncoder
from atpgllm.graph.retest_qformer import RoleQueryFormer
from atpgllm.multimodal.data import (
    collate_anchors,
    graph_position,
    netlist_key,
    port_anchors,
    rich_hint_text,
    template_turns,
    tokenize_tool_conversation,
)
from atpgllm.multimodal.model import GraphConditionedCausalLM
from atpgllm.multimodal.tool_rollout import tool_turn_tokens
from atpgllm.training.reward_function_factory import RewardFunctionFactory


_NETLIST = (
    "module c_and ( a, b, y );\n"
    "  input a, b;\n"
    "  output y;\n"
    "  AND2x2_ASAP7_75t_R U1 ( .A(a), .B(b), .Y(y) );\n"
    "endmodule\n"
)


class _ToyInklingTokenizer:
    """Deterministic tokenizer mimicking Inkling2Loop's exact template contract."""

    eos_token = "<|content_model_end_sampling|>"
    pad_token_id = 0
    chat_template = (
        '<|message_system|><|message_user|><|message_model|><|message_tool|>'
        '<|content_thinking|><|content_invoke_tool_json|><|end_message|>'
        '<|content_model_end_sampling|>{%- generation -%}{%- endgeneration -%}'
    )

    def __init__(self):
        self._vocab = {
            "<pad>": 0,
            "<|message_system|>": 1,
            "<|message_user|>": 2,
            "<|message_model|>": 3,
            "<|message_tool|>": 4,
            "<|content_text|>": 5,
            "<|content_thinking|>": 6,
            "<|content_invoke_tool_json|>": 7,
            "<|end_message|>": 8,
            "<|content_model_end_sampling|>": 9,
            "<GRAPH_CONTEXT>": 10,
        }
        self._inv = {v: k for k, v in self._vocab.items()}

    @property
    def eos_token_id(self):
        return self._vocab[self.eos_token]

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._vocab.get(token, -1)

    def _split(self, text: str) -> list[str]:
        import re
        special_re = re.compile(
            r"(<\|message_system\|>|<\|message_user\|>|<\|message_model\|>|<\|message_tool\|>|"
            r"<\|content_text\|>|<\|content_thinking\|>|<\|content_invoke_tool_json\|>|"
            r"<\|end_message\|>|<\|content_model_end_sampling\|>|<GRAPH_CONTEXT>)"
        )
        word_re = re.compile(r"\w+|[^\w\s]+|\s+")
        tokens: list[str] = []
        for chunk in special_re.split(text):
            if not chunk:
                continue
            if special_re.fullmatch(chunk):
                tokens.append(chunk)
            else:
                tokens.extend(word_re.findall(chunk))
        return tokens

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = []
        for tok in self._split(text):
            if tok not in self._vocab:
                idx = len(self._vocab)
                self._vocab[tok] = idx
                self._inv[idx] = tok
            ids.append(self._vocab[tok])
        return ids

    def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False):
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        out = {"input_ids": ids}
        if return_offsets_mapping:
            offsets = []
            pos = 0
            for tok in self._split(text):
                offsets.append((pos, pos + len(tok)))
                pos += len(tok)
            out["offset_mapping"] = offsets
        return out

    def decode(self, ids, skip_special_tokens: bool = False, **kwargs) -> str:
        specials = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}
        return "".join(
            self._inv.get(int(i), "")
            for i in ids
            if not (skip_special_tokens and int(i) in specials)
        )

    def apply_chat_template(self, messages, *, tools=None, tokenize=False, add_generation_prompt=False):
        parts = []
        if tools:
            parts.append("<|message_system|>tool_declare<|content_text|>tools<|end_message|>")
        for msg in messages:
            role = msg["role"]
            if role == "system":
                parts.append(f"<|message_system|><|content_text|>{msg.get('content', '')}<|end_message|>")
            elif role == "user":
                parts.append(f"<|message_user|><|content_text|>{msg.get('content', '')}<|end_message|>")
            elif role == "tool":
                name = msg.get("name", "")
                parts.append(f"<|message_tool|>{name}<|content_text|>{msg.get('content', '')}<|end_message|>")
            elif role == "assistant":
                if msg.get("reasoning_content"):
                    parts.append(
                        f"<|message_model|><|content_thinking|>{msg['reasoning_content']}<|end_message|>"
                    )
                if msg.get("content"):
                    parts.append(f"<|message_model|><|content_text|>{msg['content']}<|end_message|>")
                for tc in msg.get("tool_calls") or []:
                    fn = tc["function"]
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        raise ValueError("tool call arguments must be a parsed object, not a JSON string")
                    blob = json.dumps({"name": fn["name"], "args": args}, sort_keys=True, separators=(",", ":"))
                    parts.append(f"<|message_model|><|content_invoke_tool_json|>{blob}<|end_message|>")
                parts.append("<|content_model_end_sampling|>")
        rendered = "".join(parts)
        if tokenize:
            return self.encode(rendered, add_special_tokens=False)
        return rendered


class _ToyMultimodalLM(nn.Module):
    """Minimal ImageTextToText-like backbone exposing get_decoder / get_input_embeddings / get_output_embeddings."""

    def __init__(self, vocab_size: int = 512, hidden: int = 32):
        super().__init__()
        from transformers import PretrainedConfig
        self.config = PretrainedConfig(
            logits_scaling=1.0,
            model_type="inkling2_loop",
            tie_word_embeddings=False,
        )
        self.embed_tokens = nn.Embedding(vocab_size, hidden)
        self.q_proj = nn.Module()
        self.q_proj.linear = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Module()
        self.o_proj.linear = nn.Linear(hidden, hidden, bias=False)
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def get_decoder(self):
        parent = self

        class _Dec(nn.Module):
            def forward(self, inputs_embeds, attention_mask=None, **kwargs):
                h = parent.o_proj.linear(torch.relu(parent.q_proj.linear(inputs_embeds)))
                return SimpleNamespace(last_hidden_state=h)

        return _Dec()

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None, **kwargs):
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        h = self.get_decoder()(inputs_embeds=inputs_embeds, attention_mask=attention_mask).last_hidden_state
        return SimpleNamespace(logits=self.lm_head(h))


def _make_record():
    return {
        "netlist": _NETLIST,
        "fault": "sa0 y",
        "input_vector": json.dumps({"a": 1, "b": 1}),
        "expected_output": json.dumps({"y": 1}),
        "system_content": "You are an ATPG assistant.",
        "user_content": "Generate a test pattern for {fault} on the circuit:\n{netlist}",
    }


def test_inkling_multimodal_data_assistant_only_loss_and_tool_tokens():
    tok = _ToyInklingTokenizer()
    messages = [
        {"role": "system", "content": "You are an ATPG assistant."},
        {"role": "user", "content": "Find pattern for sa0 y."},
        {
            "role": "assistant",
            "content": "<think>Try a=1, b=0 first.</think>\n\n",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": "fault_simulation_tool", "arguments": {"fault": "sa0 y"}},
                }
            ],
        },
        {"role": "tool", "name": "fault_simulation_tool", "content": '{"Good Machine":{"y":0},"Bad Machine":{"y":0}}'},
        {
            "role": "assistant",
            "content": "<think>Missed, try b=1.</think>\n\nTo sum up:\nINPUT_VECTOR: \"a:1, b:1\"",
        },
    ]

    adapted = template_turns(messages, tok)
    assert adapted[2]["reasoning_content"] == "Try a=1, b=0 first."
    assert adapted[2]["content"] == ""
    assert adapted[4]["reasoning_content"] == "Missed, try b=1."

    # Assistant-only loss masking: mask failed first turn (index 2), train final turn (index 4).
    ids, labels = tokenize_tool_conversation(
        adapted, trainable=[False, False, False, False, True], tokenizer=tok
    )
    assert len(ids) == len(labels)
    trained_ids = [tok_id for tok_id, lbl in zip(ids, labels) if lbl != -100]
    trained_text = tok.decode(trained_ids, skip_special_tokens=False)
    assert "Missed, try b=1." in trained_text
    assert "Try a=1, b=0 first." not in trained_text
    assert "Find pattern for sa0 y." not in trained_text

    # Tool-turn token splicing must match SFT rendering token-for-token.
    block = tool_turn_tokens(tok, '{"Good Machine":{"y":1}}', tool_name="fault_simulation_tool")
    decoded_block = tok.decode(block, skip_special_tokens=False)
    assert "<|message_tool|>fault_simulation_tool<|content_text|>" in decoded_block

    # transformers 5.25 returns a BatchEncoding (UserDict/Mapping, not a dict subclass) for tokenize=True.
    from collections import UserDict

    orig_apply = tok.apply_chat_template

    def _batch_encoding_apply(*args, **kwargs):
        out = orig_apply(*args, **kwargs)
        if kwargs.get("tokenize"):
            return UserDict({"input_ids": out, "attention_mask": [1] * len(out)})
        return out

    tok.apply_chat_template = _batch_encoding_apply
    ids_be, labels_be = tokenize_tool_conversation(
        adapted, trainable=[False, False, False, False, True], tokenizer=tok
    )
    assert ids_be == ids
    assert labels_be == labels


def test_inkling_graph_both_fusion_hints_and_dual_adapter_gdpo_carryover():
    import scripts.train.multimodal_training as mt

    from atpgllm.training._paths import resolve_sim_config_path

    torch.manual_seed(0)
    tok = _ToyInklingTokenizer()
    gate_funcs = json.loads(resolve_sim_config_path().read_text(encoding="utf-8"))["gate_funcs"]
    record = _make_record()
    vocab = GateAttributeVocab(gate_funcs, state_cells=True)
    graph = record_to_pyg(record, gate_funcs, vocab)
    assert graph is not None

    # Stage A rich hint formatting + GRPO prompt construction
    rich = {
        "inputs": {"a": [0.95, 0.99], "b": [0.92, 0.96]},
        "outputs": {"y": 0.98},
    }
    hints = {(netlist_key(record), record["fault"]): rich_hint_text(rich)}
    prompt_ids = mt._grpo_prompt(
        record, tok, "ports", graph=graph, port_bits=True, hints=hints
    )
    assert prompt_ids is not None
    prompt_text = tok.decode(prompt_ids, skip_special_tokens=False)
    assert "a=1" in prompt_text and "b=1" in prompt_text and "<GRAPH_CONTEXT>" in prompt_text

    graph_at = graph_position(tok, prompt_ids)
    anchors = collate_anchors([
        SimpleNamespace(graph=graph, anchors=port_anchors(tok, prompt_ids, graph_at, graph))
    ])

    # Build GraphConditionedCausalLM with fusion="both" (prefix + port_anchor) on Inkling-like LM
    encoder = NetlistGraphEncoder(
        vocab=vocab,
        node_dim=32,
        gin_hidden_dim=32,
        gin_num_layers=1,
        dropout=0.0,
    )
    q_former = RoleQueryFormer(
        d_node=32,
        hidden_dim=32,
        slots_per_role=2,
        num_layers=1,
        num_heads=4,
        dropout=0.0,
    )
    base_llm = _ToyMultimodalLM(vocab_size=512, hidden=32)
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=["q_proj.linear", "o_proj.linear"],
        lora_dropout=0.0,
    )
    llm = get_peft_model(base_llm, lora_cfg, adapter_name="reference")
    llm.add_adapter("policy", copy.deepcopy(lora_cfg))
    set_peft_model_state_dict(
        llm, get_peft_model_state_dict(llm, adapter_name="reference"), adapter_name="policy"
    )
    llm.set_adapter("policy")
    for name, p in llm.named_parameters():
        if ".reference." in name:
            p.requires_grad = False

    model = GraphConditionedCausalLM(
        encoder,
        q_former,
        llm,
        prefix_at="placeholder",
        freeze_graph_batchnorm=True,
        fusion="both",
    )
    # Give port_anchor a non-zero gate to verify reference vs policy carry-over covers anchors too.
    with torch.no_grad():
        model.port_anchor.alpha.fill_(0.5)

    reference_modules = (
        copy.deepcopy(model.graph_encoder),
        copy.deepcopy(model.q_former),
        copy.deepcopy(model.graph_to_llm),
        copy.deepcopy(model.port_anchor),
    )
    for m in reference_modules:
        m.eval()
        for p in m.parameters():
            p.requires_grad = False

    g_batch = Batch.from_data_list([graph])
    prompt_t = torch.tensor([prompt_ids])
    prompt_m = torch.ones_like(prompt_t)
    comp_ids = tok.encode('<|message_model|><|content_text|>INPUT_VECTOR: "a:1, b:1"<|end_message|><|content_model_end_sampling|>')
    comp_t = torch.tensor([comp_ids])
    comp_m = torch.ones_like(comp_t)

    model.eval()
    with torch.no_grad():
        model.llm.set_adapter("reference")
        ref_prefix, ref_nodes, ref_anchor = mt._reference_context(
            reference_modules, g_batch, fusion="both"
        )
        ref_lp = model.completion_log_probs(
            g_batch, prompt_t, prompt_m, comp_t, comp_m,
            prefix=ref_prefix, graph_at=graph_at,
            anchors=anchors, node_vectors=ref_nodes, port_anchor_module=ref_anchor,
        )
        model.llm.set_adapter("policy")
        pol_prefix, pol_nodes = model.graph_context(g_batch)
        pol_lp = model.completion_log_probs(
            g_batch, prompt_t, prompt_m, comp_t, comp_m,
            prefix=pol_prefix, graph_at=graph_at,
            anchors=anchors, node_vectors=pol_nodes,
        )

    # Exact zero KL carry-over at step 0 across prefix + port_anchor + LoRA!
    assert (pol_lp - ref_lp).abs().max().item() < 1e-5

    # One backward step updates policy LoRA + graph projector + port_anchor, never reference!
    ref_lora_before = {
        k: v.detach().clone() for k, v in model.llm.named_parameters() if ".reference." in k
    }
    ref_anchor_before = reference_modules[3].alpha.detach().clone()

    model.train()
    model.graph_encoder.eval()
    pol_prefix, pol_nodes = model.graph_context(g_batch)
    pol_lp = model.completion_log_probs(
        g_batch, prompt_t, prompt_m, comp_t, comp_m,
        prefix=pol_prefix, graph_at=graph_at,
        anchors=anchors, node_vectors=pol_nodes,
    )
    loss = -pol_lp.mean()
    loss.backward()

    assert model.port_anchor.alpha.grad is not None
    assert model.graph_to_llm[0].weight.grad is not None
    assert any(p.grad is not None for n, p in model.llm.named_parameters() if ".policy." in n)
    for k, before in ref_lora_before.items():
        current = dict(model.llm.named_parameters())[k]
        assert current.grad is None
        assert torch.equal(before, current)
    assert torch.equal(ref_anchor_before, reference_modules[3].alpha)
