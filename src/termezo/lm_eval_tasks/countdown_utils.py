"""Verifier metric and prompt builders for countdown_ternary_instruct.yaml.

Countdown has many valid solutions, so answers are verified (each number used
exactly once, evaluates to target) rather than exact-matched. Prompts come from
countdown_core.build_instruction() so eval and training prompts cannot drift.
"""

import ast
import re

from termezo.tasks.countdown_core import build_instruction, _N_HELDOUT

_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)

# Only integer arithmetic is admissible (no names, calls, attributes, floats).
_BIN_OPS = {ast.Add: lambda a, b: a + b,
            ast.Sub: lambda a, b: a - b,
            ast.Mult: lambda a, b: a * b}


def take_heldout(dataset):
    """Last _N_HELDOUT rows: CountdownDataset's held-out slice, disjoint from training."""
    n = len(dataset)
    return dataset.select(range(max(0, n - _N_HELDOUT), n))


def doc_to_text(doc):
    return f"Instruction: {build_instruction(doc['nums'], doc['target'])}\nResponse: "


def doc_to_text_chat(doc):
    """User turn for chat models (countdown_qwen_chat.yaml): lm-eval applies the chat template."""
    return build_instruction(doc['nums'], doc['target'], think_tag="reasoning")


def doc_to_target(doc):
    # Unused for scoring (the verifier is), but lm-eval requires a target.
    return str(int(doc["target"]))


def _eval_expr(node):
    """Exact integer evaluation: (value, [operands]), or None if not integer + - * /."""
    if isinstance(node, ast.Expression):
        return _eval_expr(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int):
            return None
        return node.value, [node.value]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _eval_expr(node.operand)
        if inner is None:
            return None
        val, used = inner
        return (-val if isinstance(node.op, ast.USub) else val), used
    if isinstance(node, ast.BinOp):
        left, right = _eval_expr(node.left), _eval_expr(node.right)
        if left is None or right is None:
            return None
        (lv, lu), (rv, ru) = left, right
        if isinstance(node.op, ast.Div):
            # Reject inexact division so a rounded float can't hit the target.
            if rv == 0 or lv % rv != 0:
                return None
            return lv // rv, lu + ru
        fn = _BIN_OPS.get(type(node.op))
        if fn is None:
            return None
        return fn(lv, rv), lu + ru
    return None


def extract_expression(completion):
    """Return the contents of the last <answer> block.

    Unterminated "<answer>" counts, since "</answer>" is a stop sequence and gets
    cut. Falls back to the last non-empty line if tags are missing.
    """
    matches = _ANSWER_RE.findall(completion)
    if matches:
        candidate = matches[-1]
    elif "<answer>" in completion:
        candidate = completion.rsplit("<answer>", 1)[1]
    else:
        lines = [ln.strip() for ln in completion.strip().splitlines() if ln.strip()]
        if not lines:
            return ""
        candidate = lines[-1]
    # Tolerate a trailing "= 98" the model may append to the expression.
    candidate = candidate.split("=")[0]
    return candidate.strip()


def is_correct(completion, nums, target):
    expr = extract_expression(completion)
    if not expr:
        return False
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return False
    result = _eval_expr(tree)
    if result is None:
        return False
    value, used = result
    # Multiset (not set) equality: each supplied number used exactly once.
    return value == int(target) and sorted(used) == sorted(int(n) for n in nums)


def process_results(doc, results):
    completion = results[0] if results else ""
    return {"countdown_solve_rate": float(is_correct(completion, doc["nums"], doc["target"]))}
