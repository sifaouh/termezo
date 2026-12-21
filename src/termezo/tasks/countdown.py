"""Countdown as a supervised fine-tuning task.

Given numbers and a target, produce an expression using each number once that
equals the target (the TinyZero-style RL task, included for RL vs SFT comparison).

  * Upstream (Jiayi-Pan/Countdown-Tasks-3to4) has no reference completions, so
    solve_with_trace() synthesizes them via exhaustive DFS.
  * Solutions aren't unique, so correctness is scored by a verifier
    (lm_eval_tasks/countdown_utils.py), not exact match.

Completions use the RL rollout format (<think> then <answer>) so SFT and RL models
can be scored by the same verifier.
"""

from datasets import load_dataset

from .base import Dataset, Sample
from .instruction_response import InstructionResponseTemplate, Qwen3ChatTemplate
from .countdown_core import (
    _HF_DATASET,
    _N_HELDOUT,
    _TRAIN_POOL,
    _TRACE_STYLE,
    build_instruction,
    solve_with_trace,
)


class CountdownDataset(Dataset):
    generation = True
    # Dev/test proxy only: token F1 vs the synthesized trace (penalizes valid alternative
    # solutions). Real correctness comes from lm_eval_task post-training.
    metric_name = "f1"
    # "bounded" targets are ~3x longer (<=276 tokens vs <=87). encode_prompt() reserves
    # max_new_tokens out of max_len, so max_len must exceed max_new_tokens + prompt+target
    # or samples are silently dropped (~295 "solution", ~676 "bounded"; scripts use 768).
    # lm-eval's cap is separate (max_gen_toks in the task yaml).
    max_new_tokens = 320 if _TRACE_STYLE == "bounded" else 128
    lm_eval_task = "countdown_ternary_instruct"
    lm_eval_metric_key = "countdown_solve_rate,none"

    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset()

    def load_dataset(self):
        dataset = load_dataset(_HF_DATASET, split="train")
        n = len(dataset)
        train_examples = dataset.select(range(min(_TRAIN_POOL, n - _N_HELDOUT)))
        valid_examples = dataset.select(range(n - _N_HELDOUT, n))

        train_samples = self._build_samples(train_examples)
        valid_samples = self._build_samples(valid_examples)
        print(f"[Countdown] solved {len(train_samples)}/{len(train_examples)} train, "
              f"{len(valid_samples)}/{len(valid_examples)} held-out instances "
              f"(pool={_TRAIN_POOL}, heldout={_N_HELDOUT}, style={_TRACE_STYLE}, "
              f"max_new_tokens={self.max_new_tokens})")

        self.samples = {"train": train_samples, "valid": valid_samples, "test": valid_samples}

    def _build_samples(self, examples):
        """Drop unsolvable instances; ids are assigned after filtering so they stay contiguous."""
        samples = []
        for example in examples:
            sample = self.build_sample(example, len(samples))
            if sample is not None:
                samples.append(sample)
        return samples

    def build_sample(self, example, idx):
        nums, target = example["nums"], example["target"]
        response, expr = solve_with_trace(nums, target)
        if response is None:
            return None
        return Sample(
            id=idx,
            data={
                "instruction": build_instruction(nums, target),
                "response": response,
                # Kept so a verifier needn't re-parse the prompt.
                "nums": list(nums),
                "target": int(target),
                "expression": expr,
            },
            candidates=None,
            correct_candidate=response,
        )

    def get_template(self, template_version=0):
        return InstructionResponseTemplate("instruction", "response")


class CountdownQwenDataset(CountdownDataset):
    """Countdown for Qwen3 chat models (non-thinking): same problems, traces and verifier.

    Reasoning tags are <reasoning> instead of <think> (a Qwen3 special token that its chat
    template already uses for an empty thinking block), and prompts use the Qwen3 chat
    template, matching lm_eval_tasks/countdown_qwen_chat.yaml.
    """
    lm_eval_task = "countdown_qwen_chat"
    lm_eval_apply_chat_template = True
    lm_eval_hflm_kwargs = {"enable_thinking": False}

    def build_sample(self, example, idx):
        sample = super().build_sample(example, idx)
        if sample is None:
            return None
        nums, target = example["nums"], example["target"]
        response = sample.data["response"].replace("<think>", "<reasoning>").replace("</think>", "</reasoning>")
        sample.data["instruction"] = build_instruction(nums, target, think_tag="reasoning")
        sample.data["response"] = response
        sample.correct_candidate = response
        return sample

    def get_template(self, template_version=0):
        return Qwen3ChatTemplate("instruction")
