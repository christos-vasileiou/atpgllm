"""train_with_grpo applies the Inkling FlexAttention patch on every model-load branch.

Inkling2Loop ships only eager attention. Without the patch the GRPO log-prob
forward builds (1, 24, L, L) tensors per layer and runs out of memory at about
20k tokens (juno 577473 and 577474, 2026-12-11). SFT already patched; GRPO did not.
"""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]


class PatchReached(Exception):
    pass


@pytest.fixture(scope="module")
def training_code():
    spec = importlib.util.spec_from_file_location(
        "training_code_flex_patch", REPO / "scripts/train/training_code.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("branch", ["sft_adapter", "dual_adapter", "fresh"])
def test_every_grpo_load_branch_patches_inkling_attention(training_code, monkeypatch, tmp_path, branch):
    import atpgllm.training.dual_adapter_grpo_trainer as dual
    import atpgllm.training.inkling_kernels as kernels

    model = SimpleNamespace(loaded_by=branch)
    tokenizer = SimpleNamespace(eos_token="</s>", pad_token="</s>")
    loaded = []

    def load(kind):
        def loader(*args, **kwargs):
            loaded.append(kind)
            return model if kind == "fresh" else (model, tokenizer)
        return loader

    monkeypatch.setattr(training_code, "load_model_from_adapter", load("sft_adapter"))
    monkeypatch.setattr(training_code, "load_quantised_model", load("fresh"))
    monkeypatch.setattr(training_code, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer))
    monkeypatch.setattr(training_code, "smart_sync_model_config", lambda m, t: m)
    monkeypatch.setattr(dual, "is_dual_adapter_checkpoint", lambda path: branch == "dual_adapter")
    monkeypatch.setattr(dual, "load_dual_adapter_checkpoint", load("dual_adapter"))

    def patch(m, **kwargs):
        raise PatchReached(m)

    monkeypatch.setattr(kernels, "patch_inkling_flex_attention", patch)

    with pytest.raises(PatchReached) as reached:
        training_code.train_with_grpo(
            model_name="thinkingmachines/TML-d24-varloop-research",
            dataset_path=str(tmp_path / "dataset"),
            output_dir=str(tmp_path / "out"),
            resume_from=None if branch == "fresh" else str(tmp_path / "ckpt"),
            report_to="none",
        )
    assert loaded == [branch]
    assert reached.value.args[0] is model
