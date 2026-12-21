"""Dataset loader, prompt and metric for finqa_qwen_chat.yaml.

Prompts and the answer checker come from src/termezo/tasks/finqa_core.py, so eval and training
cannot drift. Docs are all 1147 FinQA test questions (original release, with exe_ans as gold).
"""

import datasets

from termezo.tasks.finqa_core import (
    REL_TOL,
    REL_TOL_STRICT,
    build_instruction,
    extract_answer,
    gold_answer,
    gold_response,
    is_correct,
    load_split,
)


def load_test_docs(**kwargs):
    """custom_dataset hook: lm-eval passes the yaml metadata as kwargs (unused)."""
    rows = []
    for ex in load_split("test"):
        gold = gold_answer(ex)
        rows.append({
            "id": ex["id"],
            "instruction": build_instruction(ex),
            "gold": gold if isinstance(gold, str) else repr(gold),  # string column (yes/no or float)
            "target": gold_response(ex) or "",
        })
    return datasets.DatasetDict({"test": datasets.Dataset.from_list(rows)})


def _gold(doc):
    g = doc["gold"]
    return g if g in ("yes", "no") else float(g)


def doc_to_text_chat(doc):
    # A bare user turn; run with apply_chat_template=True, enable_thinking=False.
    return doc["instruction"]


def doc_to_target(doc):
    return doc["target"]


def process_results(doc, results):
    completion = results[0] if results else ""
    gold = _gold(doc)
    return {
        "finqa_acc": float(is_correct(completion, gold, REL_TOL)),
        "finqa_acc_strict": float(is_correct(completion, gold, REL_TOL_STRICT)),
        "answer_tag_rate": float(extract_answer(completion) is not None),
    }
