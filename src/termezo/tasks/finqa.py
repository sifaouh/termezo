"""FinQA as a supervised fine-tuning task for Qwen3 chat models (non-thinking mode).

Prompt: the full report excerpt + question (finqa_core.build_instruction).
Target: the gold program executed step by step, in <reasoning> / <answer> tags. Every gold
program in train/dev/test reproduces FinQA's exe_ans (checked in finqa_core.gold_response).
Real metric: execution accuracy on the 1147 test questions via lm_eval_tasks/finqa_qwen_chat.yaml.
In-trainer dev/test numbers are the loss only.
"""

from .base import Dataset, Sample
from .finqa_core import build_instruction, gold_response, load_split
from .instruction_response import Qwen3ChatTemplate


class FinQAQwenDataset(Dataset):
    generation = True
    metric_name = "f1"  # dev/test proxy only; the real metric is the lm_eval_task execution accuracy
    # Room encode_prompt() reserves out of --max_len (fine-tuned answers are ~30-80 tokens). With
    # --max_len 2048 this keeps prompts+targets up to 1792 tokens: ~97% of train (longer are skipped).
    max_new_tokens = 256
    lm_eval_task = "finqa_qwen_chat"
    lm_eval_metric_key = "finqa_acc,none"
    lm_eval_apply_chat_template = True
    lm_eval_hflm_kwargs = {"enable_thinking": False}

    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset()

    def load_dataset(self):
        train = [s for s in (self.build_sample(e, i) for i, e in enumerate(load_split("train"))) if s]
        # "valid" is only used for the in-trainer test loss; the dev set for checkpoint selection
        # is carved from train by tasks/loading.get_data (num_dev), as for GSM8K.
        test = [s for s in (self.build_sample(e, i) for i, e in enumerate(load_split("test"))) if s]
        print(f"[FinQA] {len(train)} train / {len(test)} test examples")
        self.samples = {"train": train, "valid": test, "test": test}

    def build_sample(self, example, idx):
        target = gold_response(example)
        if target is None:
            return None
        return Sample(id=idx, data={"instruction": build_instruction(example)},
                      candidates=None, correct_candidate=target)

    def get_template(self, template_version=0):
        return Qwen3ChatTemplate("instruction")
