"""Single-turn instruction/response generation tasks (GSM8K, OpenCodeInstruct,
Magicoder-Evol-Instruct, OpenHermes), ported from ../../test_ternary/train.py.

Kept separate from benchmarks.py/templates.py for size.
"""

from datasets import load_dataset

from .base import Dataset, Sample
from .templates import Template


class InstructionResponseTemplate(Template):
    """Instruction/response prompt ("Instruction: ...\\nResponse: ") matching
    test_ternary/train.py and the lm_eval_tasks/ configs.
    """

    def __init__(self, instruction_field, response_field):
        self.instruction_field = instruction_field
        self.response_field = response_field

    def encode(self, sample):
        instruction = sample.data[self.instruction_field].strip()
        return f"Instruction: {instruction}\nResponse:"

    def verbalize(self, sample, candidate):
        instruction = sample.data[self.instruction_field].strip()
        answer = candidate[0] if isinstance(candidate, list) else candidate
        return f"Instruction: {instruction}\nResponse: {answer}\n"

    def encode_sfc(self, sample):
        raise NotImplementedError

    def verbalize_sfc(self, sample, candidate):
        raise NotImplementedError


class GSM8KDataset(Dataset):
    generation = True
    metric_name = "exact_match"
    max_new_tokens = 300  # GSM8K answers are a short chain-of-thought ending in "#### <number>"
    lm_eval_task = "gsm8k_ternary_instruct"
    lm_eval_metric_key = "exact_match,flexible-extract"

    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset()

    def load_dataset(self):
        dataset = load_dataset("openai/gsm8k", "main")
        train_examples = dataset["train"]
        # No validation split: "test" serves as valid/test (dev is carved from train, so no leakage).
        test_examples = dataset["test"]

        train_samples = [self.build_sample(example, idx) for idx, example in enumerate(train_examples)]
        valid_samples = [self.build_sample(example, idx) for idx, example in enumerate(test_examples)]

        self.samples = {"train": train_samples, "valid": valid_samples, "test": valid_samples}

    def build_sample(self, example, idx):
        return Sample(
            id=idx,
            data={"question": example["question"], "answer": example["answer"]},
            candidates=None,
            correct_candidate=example["answer"],
        )

    def get_template(self, template_version=0):
        return InstructionResponseTemplate("question", "answer")


class OpenCodeInstructDataset(Dataset):
    generation = True
    metric_name = "f1"  # dev/test proxy only; correctness needs code execution (lm_eval_task)
    max_new_tokens = 512
    lm_eval_task = "humaneval_ternary_instruct"
    lm_eval_metric_key = "pass@1,create_test"

    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset()

    def load_dataset(self):
        # Train split only; carve a held-out valid/test slice (as TOFUDataset).
        dataset = load_dataset("nvidia/OpenCodeInstruct")["train"]
        split = dataset.train_test_split(test_size=0.01, seed=0)
        train_examples, valid_examples = split["train"], split["test"]

        train_samples = [self.build_sample(example, idx) for idx, example in enumerate(train_examples)]
        valid_samples = [self.build_sample(example, idx) for idx, example in enumerate(valid_examples)]

        self.samples = {"train": train_samples, "valid": valid_samples, "test": valid_samples}

    def build_sample(self, example, idx):
        return Sample(
            id=idx,
            data={"input": example["input"], "output": example["output"]},
            candidates=None,
            correct_candidate=example["output"],
        )

    def get_template(self, template_version=0):
        return InstructionResponseTemplate("input", "output")


class MagicoderEvolInstructDataset(Dataset):
    generation = True
    metric_name = "f1"  # see OpenCodeInstructDataset note above
    max_new_tokens = 512
    lm_eval_task = "humaneval_ternary_instruct"
    lm_eval_metric_key = "pass@1,create_test"

    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset()

    def load_dataset(self):
        # Train split only; carve a held-out valid/test slice (as TOFUDataset).
        dataset = load_dataset("ise-uiuc/Magicoder-Evol-Instruct-110K")["train"]
        split = dataset.train_test_split(test_size=0.01, seed=0)
        train_examples, valid_examples = split["train"], split["test"]
        # Use only a quarter of the training data to cut fine-tuning time.
        train_examples = train_examples.select(range(len(train_examples) // 4))

        train_samples = [self.build_sample(example, idx) for idx, example in enumerate(train_examples)]
        valid_samples = [self.build_sample(example, idx) for idx, example in enumerate(valid_examples)]

        self.samples = {"train": train_samples, "valid": valid_samples, "test": valid_samples}

    def build_sample(self, example, idx):
        return Sample(
            id=idx,
            data={"instruction": example["instruction"], "response": example["response"]},
            candidates=None,
            correct_candidate=example["response"],
        )

    def get_template(self, template_version=0):
        return InstructionResponseTemplate("instruction", "response")


class OpenHermesTemplate(Template):
    """Multi-turn chat template ("<|im_start|>{role}\\n{value}<|im_end|>\\n" per turn).

    Only the FINAL gpt turn is supervised (option_len masking covers one answer);
    earlier turns, including gpt replies, are context. (test_ternary trains on all gpt turns.)
    """

    def _render_turns(self, turns):
        return "".join(f"<|im_start|>{m['from']}\n{m['value']}<|im_end|>\n" for m in turns)

    def encode(self, sample):
        return self._render_turns(sample.data["context_turns"])

    def verbalize(self, sample, candidate):
        return self.encode(sample) + self._render_turns([{"from": "gpt", "value": candidate}])

    def encode_sfc(self, sample):
        raise NotImplementedError

    def verbalize_sfc(self, sample, candidate):
        raise NotImplementedError


class OpenHermesDataset(Dataset):
    generation = True
    metric_name = "f1"
    max_new_tokens = 512
    lm_eval_task = None  # no standard benchmark (as in test_ternary/train.py)

    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset()

    def load_dataset(self):
        # Train split only; carve a held-out valid/test slice (as TOFUDataset).
        dataset = load_dataset("teknium/OpenHermes-2.5")["train"]
        split = dataset.train_test_split(test_size=0.01, seed=0)
        train_examples, valid_examples = split["train"], split["test"]

        train_samples = [s for s in (self.build_sample(e, i) for i, e in enumerate(train_examples)) if s is not None]
        valid_samples = [s for s in (self.build_sample(e, i) for i, e in enumerate(valid_examples)) if s is not None]

        self.samples = {"train": train_samples, "valid": valid_samples, "test": valid_samples}

    def build_sample(self, example, idx):
        turns = example["conversations"]
        gpt_indices = [i for i, m in enumerate(turns) if m["from"] == "gpt"]
        if not gpt_indices:
            return None
        last_gpt_idx = gpt_indices[-1]
        return Sample(
            id=idx,
            data={"context_turns": turns[:last_gpt_idx]},
            candidates=None,
            correct_candidate=turns[last_gpt_idx]["value"],
        )

    def get_template(self, template_version=0):
        return OpenHermesTemplate()


class Qwen3ChatTemplate(Template):
    """Single-turn Qwen3 chat in non-thinking mode.

    Byte-identical to tokenizer.apply_chat_template([user], add_generation_prompt=True,
    enable_thinking=False), which is what lm-eval feeds the model for IFEval with
    apply_chat_template=True + enable_thinking=False. verbalize stops at the answer:
    util.encode_prompt appends tokenizer.eos_token_id after the gold answer, and Qwen3's EOS is
    <|im_end|>, so the supervised turn ends exactly like the chat template's (minus its trailing \\n).
    """

    PROMPT = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(self, prompt_field):
        self.prompt_field = prompt_field

    def encode(self, sample):
        return self.PROMPT.format(sample.data[self.prompt_field])

    def verbalize(self, sample, candidate):
        answer = candidate[0] if isinstance(candidate, list) else candidate
        return self.encode(sample) + answer

    def encode_sfc(self, sample):
        raise NotImplementedError

    def verbalize_sfc(self, sample, candidate):
        raise NotImplementedError


class TuluIFDataset(Dataset):
    """Tulu-3 persona instruction-following SFT data (verifiable constraints), evaluated on IFEval.

    Chat-template prompts (Qwen3 non-thinking). Drops examples longer than MAX_CHARS (~1k tokens,
    ~3% of the data) so no answer loses its <|im_end|> to truncation, and any training prompt that
    shares a 13-gram with an IFEval prompt (4/541 IFEval prompts match, all stock constraint phrasing).
    """
    generation = True
    metric_name = "f1"             # dev/test proxy only; the real metric is IFEval (lm_eval_task)
    # Budget for the in-house F1 proxy, reserved out of --max_len when encoding eval prompts.
    # IFEval itself generates up to lm-eval's own max_gen_toks=1280, independent of this.
    max_new_tokens = 512
    lm_eval_task = "ifeval"
    lm_eval_metric_key = "prompt_level_strict_acc,none"
    lm_eval_apply_chat_template = True
    lm_eval_hflm_kwargs = {"enable_thinking": False}
    MAX_CHARS = 3800

    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset()

    @staticmethod
    def _grams(text, n=13):
        import re
        w = re.findall(r"\w+", text.lower())
        return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}

    def load_dataset(self):
        dataset = load_dataset("allenai/tulu-3-sft-personas-instruction-following")["train"]
        ifeval_grams = set()
        for p in load_dataset("google/IFEval")["train"]["prompt"]:
            ifeval_grams |= self._grams(p)
        keep = [i for i, ex in enumerate(dataset)
                if len(ex["messages"][0]["content"]) + len(ex["messages"][1]["content"]) <= self.MAX_CHARS
                and not (self._grams(ex["messages"][0]["content"]) & ifeval_grams)]
        print(f"[TuluIF] kept {len(keep)}/{len(dataset)} examples (length + IFEval 13-gram filter)")
        split = dataset.select(keep).train_test_split(test_size=0.02, seed=0)
        train_samples = [self.build_sample(e, i) for i, e in enumerate(split["train"])]
        valid_samples = [self.build_sample(e, i) for i, e in enumerate(split["test"])]
        self.samples = {"train": train_samples, "valid": valid_samples, "test": valid_samples}

    def build_sample(self, example, idx):
        user, assistant = example["messages"][0]["content"], example["messages"][1]["content"]
        return Sample(id=idx, data={"prompt": user}, candidates=None, correct_candidate=assistant)

    def get_template(self, template_version=0):
        return Qwen3ChatTemplate("prompt")
