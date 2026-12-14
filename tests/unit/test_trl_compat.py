"""Unit tests for TRL 0.26 / TRL 1.x dual compatibility helpers and 9-tuple rollouts."""

from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

from atpgllm.training import grpo_loss, trl_compat
from atpgllm.training.best_of_n import BestOfNTrainingMixin, select_rollouts


def test_flatten_vllm_logprobs_handles_2d_3d_and_none():
    assert trl_compat.flatten_vllm_logprobs(None) is None
    assert trl_compat.flatten_vllm_logprobs([]) == []
    lp2d = [[-0.1, -0.5], [-1.2]]
    assert trl_compat.flatten_vllm_logprobs(lp2d) == lp2d
    lp3d = [[[-0.1, -2.0], [-0.5]], [[-1.2], [None]]]
    assert trl_compat.flatten_vllm_logprobs(lp3d) == [[-0.1, -0.5], [-1.2, None]]


def test_build_vllm_generate_sampling_params_v0_and_v1(monkeypatch):
    trainer = SimpleNamespace(
        repetition_penalty=1.0,
        temperature=1.0,
        top_p=1.0,
        top_k=None,
        min_p=None,
        guided_decoding_regex=None,
        args=SimpleNamespace(generation_kwargs={"seed": 7}, vllm_structured_outputs_regex="^[01]+$"),
    )
    monkeypatch.setattr(trl_compat, "is_trl_v1", lambda: False)
    p0 = trl_compat.build_vllm_generate_sampling_params(trainer, n=4, max_tokens=256)
    assert "guided_decoding_regex" in p0
    assert "structured_outputs_regex" not in p0
    assert p0["top_k"] == -1

    monkeypatch.setattr(trl_compat, "is_trl_v1", lambda: True)
    p1 = trl_compat.build_vllm_generate_sampling_params(trainer, n=4, max_tokens=256)
    assert "structured_outputs_regex" in p1
    assert "guided_decoding_regex" not in p1
    assert p1["top_k"] == 0


def test_sync_trl_v1_trainer_attrs():
    sentinel_client = object()
    trainer = SimpleNamespace(
        vllm_generation=SimpleNamespace(vllm_client=sentinel_client),
        args=SimpleNamespace(vllm_structured_outputs_regex=None, vllm_tensor_parallel_size=2),
        eos_token_ids=[2, 151645],
        _tokenizer=SimpleNamespace(pad_token_id=0),
        processing_class=SimpleNamespace(eos_token_id=2, pad_token_id=0),
    )
    trl_compat.sync_trl_v1_trainer_attrs(trainer)
    assert trainer.vllm_client is sentinel_client
    assert trainer.guided_decoding_regex is None
    assert trainer.vllm_tensor_parallel_size == 2
    assert trainer.eos_token_id == 2
    assert trainer.pad_token_id == 0


def test_select_rollouts_supports_trl_v1_9_tuple():
    def b9(ids):
        return (
            [[99] for _ in ids],
            [[i, i] for i in ids],
            [[1, 0] for _ in ids],
            [f"traj-{i}" for i in ids],
            [[-float(i), 0.0] for i in ids],
            None,
            {"candidate": list(ids), "turn_ids": [[0, -1] for _ in ids]},
            None,
            [],
        )

    out = select_rollouts([b9(range(0, 4)), b9(range(4, 8))], [6, 1, 4, 2])
    assert len(out) == 9
    assert out[1] == [[6, 6], [1, 1], [4, 4], [2, 2]]
    assert out[4] == [[-6.0, 0.0], [-1.0, 0.0], [-4.0, 0.0], [-2.0, 0.0]]
    assert out[5] is None
    assert out[6]["candidate"] == [6, 1, 4, 2]
    assert out[7] is None
    assert out[8] == []


def test_best_of_n_mixin_9_tuple_roundtrip(monkeypatch):
    monkeypatch.setattr("accelerate.utils.gather_object", lambda rows: rows)

    class Parent:
        def _generate_and_score_completions(self, inputs):
            return self._generate([r["prompt"] for r in inputs])

    class Trainer(BestOfNTrainingMixin, Parent):
        def __init__(self):
            self.train_best_of_n = 4
            self.num_generations = 2
            self.model = SimpleNamespace(training=True)
            self.accelerator = SimpleNamespace(device="cpu", process_index=0)
            self.reward_weights = torch.tensor([1.0])
            self._metrics = {"train": defaultdict(list)}

        def _generate(self, prompts):
            if self._best_of_inputs is not None and not getattr(self, "_ranking_candidates", False):
                return self._generate_best_of_n(prompts)
            ids = list(range(len(prompts)))
            return (
                [[99] for _ in ids],
                [[i] for i in ids],
                [[1] for _ in ids],
                [f"c-{i}" for i in ids],
                [[-float(i)] for i in ids],
                None,
                {"candidate": ids},
                None,
                [],
            )

        def _calculate_rewards(self, inputs, prompts, completions, ids):
            return torch.tensor([[0.0], [3.0], [2.0], [1.0]])

    out = Trainer()._generate_and_score_completions([{"prompt": "p"}] * 2)
    assert len(out) == 9
    assert out[1] == [[1], [0]]
    assert out[4] == [[-1.0], [0.0]]
    assert out[6] == {"candidate": [1, 0]}


def test_generation_batch_loss_mixin_skips_double_scale_on_trl_v1(monkeypatch):
    class Base:
        def _compute_loss(self, model, inputs):
            return torch.tensor(2.0)

    class Dummy(grpo_loss.GenerationBatchLossMixin, Base):
        def __init__(self):
            self.model = SimpleNamespace(training=True)
            self.loss_type = "dapo"
            self.current_gradient_accumulation_steps = 16
            self.args = SimpleNamespace(steps_per_generation=1)
            self._metrics = {"train": defaultdict(list)}

    monkeypatch.setattr(grpo_loss, "is_trl_v1", lambda: True)
    d = Dummy()
    assert d._compute_loss(d.model, {}).item() == pytest.approx(2.0)
    assert "loss/accumulation_scale" not in d._metrics["train"]

    monkeypatch.setattr(grpo_loss, "is_trl_v1", lambda: False)
    assert d._compute_loss(d.model, {}).item() == pytest.approx(2.0 / 16.0)
    assert d._metrics["train"]["loss/accumulation_scale"] == [1.0 / 16.0]


def test_normalize_logged_completions_for_wandb_uniform_schema():
    from collections import deque

    logs = {
        "completion": deque(
            [
                [{"role": "assistant", "content": "plain answer"}],
                [
                    {
                        "role": "assistant",
                        "reasoning_content": "trace gates",
                        "content": "",
                        "tool_calls": [{"function": {"name": "fault_simulation_tool", "arguments": "{}"}}],
                    },
                    {"role": "tool", "name": "fault_simulation_tool", "content": '{"detected": true}'},
                    {"role": "assistant", "content": "detected"},
                ],
            ]
        )
    }
    trl_compat.normalize_logged_completions_for_wandb(logs)
    rows = list(logs["completion"])
    assert len(rows) == 2
    for row in rows:
        for msg in row:
            assert set(msg.keys()) == {"role", "content"}
            assert isinstance(msg["role"], str) and isinstance(msg["content"], str)
    assert "<think>" in rows[1][0]["content"]
    assert "fault_simulation_tool" in rows[1][0]["content"]
    assert rows[1][1]["role"] == "tool:fault_simulation_tool"


def test_export_combined_dual_adapter_exports_active_policy_without_doubling():
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM
    from atpgllm.training.dual_adapter_grpo_trainer import (
        POLICY_ADAPTER_NAME,
        REFERENCE_ADAPTER_NAME,
        export_combined_dual_adapter,
    )

    cfg = LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
    )
    base = LlamaForCausalLM(cfg)
    lora_cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"])
    model = get_peft_model(base, lora_cfg, adapter_name=REFERENCE_ADAPTER_NAME)
    model.add_adapter(POLICY_ADAPTER_NAME, lora_cfg)
    # Initialize policy as exact copy of reference (matching DualAdapterGRPOTrainer tau=1.0)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if f".{REFERENCE_ADAPTER_NAME}." in name:
                param.normal_(0.0, 0.2)
        for name, param in model.named_parameters():
            if f".{POLICY_ADAPTER_NAME}." in name:
                ref_param = dict(model.named_parameters())[
                    name.replace(f".{POLICY_ADAPTER_NAME}.", f".{REFERENCE_ADAPTER_NAME}.")
                ]
                param.copy_(ref_param)
    model.set_adapter(POLICY_ADAPTER_NAME)

    # Default export (active adapters only) and explicit [policy] must both match 1x policy delta.
    for adapter_names in (None, [POLICY_ADAPTER_NAME]):
        exported = export_combined_dual_adapter(
            model, "/tmp/unused_no_write", adapter_names=adapter_names, write_files=False
        )
        assert exported["r"] == 4
        assert exported["adapter_config"]["lora_alpha"] == 4
        sd = exported["state_dict"]
        a_key = next(k for k in sd if k.endswith(".lora_A.weight"))
        b_key = next(k for k in sd if k.endswith(".lora_B.weight"))
        exported_delta = (sd[b_key].float() @ sd[a_key].float()) * (
            exported["adapter_config"]["lora_alpha"] / exported["r"]
        )
        q_mod = model.base_model.model.model.layers[0].self_attn.q_proj
        expected_delta = (
            q_mod.lora_B[POLICY_ADAPTER_NAME].weight.float()
            @ q_mod.lora_A[POLICY_ADAPTER_NAME].weight.float()
        ) * float(q_mod.scaling[POLICY_ADAPTER_NAME])
        torch.testing.assert_close(exported_delta, expected_delta, atol=1e-2, rtol=1e-2)

