"""CPU SFT smoke: program rows -> format_dataset_for_training -> TRL SFTTrainer (assistant-only loss) -> adapter."""
import sys, os
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig
from atpgllm.training.dataset_utils import format_dataset_for_training, TrainingMode
from atpgllm.training.model_utils import patch_chat_template_for_assistant_mask
data_dir, out, steps = sys.argv[1], sys.argv[2], int(sys.argv[3])
from huggingface_hub import snapshot_download
base = snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', local_files_only=True)
tok = AutoTokenizer.from_pretrained(base)
print('patched template:', patch_chat_template_for_assistant_mask(tok))
stream = load_dataset(data_dir, split='train', streaming=True)
rows = list(format_dataset_for_training(stream, tok, TrainingMode.SFT, sft_format='messages',
                                        max_prompt_length=3000, max_model_len=3500))
print('formatted examples', len(rows))
ds = Dataset.from_list([{'messages': r['messages'], 'tools': r['tools']} for r in rows])
model = AutoModelForCausalLM.from_pretrained(base)
cfg = SFTConfig(output_dir=out, max_steps=steps, per_device_train_batch_size=2, learning_rate=1e-3, logging_steps=5,
                save_steps=steps, report_to=[], assistant_only_loss=True, max_length=3500, use_cpu=True, bf16=False,
                lr_scheduler_type='constant')
trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok,
                     peft_config=LoraConfig(r=16, lora_alpha=32, target_modules='all-linear', task_type='CAUSAL_LM'))
batch = trainer.train_dataset[0]
print('assistant tokens in first example:', sum(batch['assistant_masks']), 'of', len(batch['input_ids']))
trainer.train()
trainer.save_model(out)
print('losses', [round(h['loss'], 3) for h in trainer.state.log_history if 'loss' in h])
