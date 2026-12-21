"""Pure Countdown logic: instruction text and the trace-synthesizing solver.

Free of `datasets` / task-class imports so tasks/countdown.py (SFT Dataset)
and lm_eval_tasks/countdown_utils.py (verifier) can share the prompt cheaply.
"""

import os

_HF_DATASET = "Jiayi-Pan/Countdown-Tasks-3to4"

# Held-out: the LAST _N_HELDOUT train rows, so countdown_ternary_instruct.yaml can
# reproduce it positionally without overlapping training (see take_heldout()).
_N_HELDOUT = 5000

# Training pool: the FIRST _TRAIN_POOL rows (capped: every kept instance is solved, upstream has 490k).
# Sets epoch length when --num_train is 0; raise via COUNTDOWN_TRAIN_POOL.
_TRAIN_POOL = int(os.environ.get("COUNTDOWN_TRAIN_POOL", 20000))

# <think> contents:
#   "solution" (default) - winning chain only (len(nums)-1 steps), fully determined.
#   "bounded"  - winning chain + up to COUNTDOWN_MAX_DEAD real dead ends per level;
#                contiguous from the search start, <= depth x (max_dead+1) lines.
#   "search"   - tail of the exhaustive DFS; ~86% get truncated, so the start offset
#                is unpredictable from the prompt. Prefer "bounded" for dead ends.
_TRACE_STYLE = os.environ.get("COUNTDOWN_TRACE_STYLE", "solution")

# Dead ends shown per level of the winning path, for the "bounded" style.
_MAX_DEAD = int(os.environ.get("COUNTDOWN_MAX_DEAD", 3))

# Cap on <think> lines, used by the "search" style only.
_MAX_TRACE_LINES = int(os.environ.get("COUNTDOWN_MAX_TRACE_LINES", 16))

# (symbol, fn, commutative). Division only when exact (standard Countdown rule).
_OPS = (
    ("+", lambda a, b: a + b, True),
    ("*", lambda a, b: a * b, True),
    ("-", lambda a, b: a - b, False),
    ("/", lambda a, b: None if b == 0 or a % b != 0 else a // b, False),
)


def build_instruction(nums, target, think_tag="think"):
    """Instruction text shared by SFT and the lm-eval config so the prompts can't drift.

    think_tag renames the reasoning tags: Qwen3's tokenizer has <think> as a special token
    (its thinking mode), so the CountdownQwen variant uses <reasoning> instead.
    """
    nums_str = ", ".join(str(int(n)) for n in nums)
    return (
        f"Using the numbers {nums_str}, create an equation that equals {int(target)}. "
        "Use each number exactly once, with the operators + - * /. "
        f"Show your reasoning in <{think_tag}> </{think_tag}> tags, then give the final "
        "expression in <answer> </answer> tags."
    )


def _search(items, target, attempts):
    """DFS over pairwise combinations of (value, expression) `items`.

    Logs every combination tried to `attempts`. Returns (expression, winning chain)
    or None. The chain (len(nums)-1 steps) can't be recovered from `attempts`,
    whose tail is just the most recent tries.
    """
    if len(items) == 1:
        return (items[0][1], []) if items[0][0] == target else None

    n = len(items)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            a_val, a_exp = items[i]
            b_val, b_exp = items[j]
            rest = [items[k] for k in range(n) if k != i and k != j]
            for sym, fn, commutative in _OPS:
                # For + and * the operand order is irrelevant, so only visit i<j.
                if commutative and i > j:
                    continue
                val = fn(a_val, b_val)
                if val is None:
                    continue
                new_items = rest + [(val, f"({a_exp} {sym} {b_exp})")]
                step = f"{a_val} {sym} {b_val} = {val}"
                line = step
                if len(new_items) == 1:
                    line += " ✓" if val == target else f", not {target}"
                attempts.append(line)
                got = _search(new_items, target, attempts)
                if got is not None:
                    expr, chain = got
                    return expr, [step] + chain
    return None


def _search_bounded(items, target, max_dead):
    """DFS returning the winning path plus up to `max_dead` abandoned siblings per level.

    Returns (expression, lines) or None. Contiguous from the search start (not a
    truncated tail); at most depth x (max_dead + 1) lines.
    """
    if len(items) == 1:
        return (items[0][1], []) if items[0][0] == target else None

    tried = []          # steps at THIS level whose entire subtree failed
    n = len(items)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            a_val, a_exp = items[i]
            b_val, b_exp = items[j]
            rest = [items[k] for k in range(n) if k != i and k != j]
            for sym, fn, commutative in _OPS:
                if commutative and i > j:
                    continue
                val = fn(a_val, b_val)
                if val is None:
                    continue
                new_items = rest + [(val, f"({a_exp} {sym} {b_exp})")]
                step = f"{a_val} {sym} {b_val} = {val}"
                terminal = len(new_items) == 1
                got = _search_bounded(new_items, target, max_dead)
                if got is not None:
                    expr, deeper = got
                    # Only the max_dead most recent failures (those just before the winner).
                    fails = [f"{s}, not {target}" if terminal else f"{s} -> dead end"
                             for s in tried[-max_dead:]]
                    return expr, fails + [step + (" ✓" if terminal else "")] + deeper
                tried.append(step)
    return None


def _strip_outer_parens(expr):
    if not (expr.startswith("(") and expr.endswith(")")):
        return expr
    depth = 0
    for pos, ch in enumerate(expr):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                # Outermost "(" closes before the end, so it is not a wrapper.
                return expr if pos != len(expr) - 1 else expr[1:-1]
    return expr


def solve_with_trace(nums, target, max_trace_lines=None, style=None):
    """Return (response_text, expression), or (None, None) when unsolvable.

    style: "solution", "bounded" or "search" (see _TRACE_STYLE); defaults to
    COUNTDOWN_TRACE_STYLE. max_trace_lines caps the "search" trace.
    """
    style = style or _TRACE_STYLE
    max_trace_lines = max_trace_lines or _MAX_TRACE_LINES
    items = [(int(n), str(int(n))) for n in nums]

    if style == "bounded":
        got = _search_bounded(items, int(target), _MAX_DEAD)
        if got is None:
            return None, None
        expr, kept = got
    else:
        attempts = []
        got = _search(items, int(target), attempts)
        if got is None:
            return None, None
        expr, chain = got
        if style == "search":
            kept = attempts[-max_trace_lines:]
        else:
            # Mark the final step so every style ends the same way.
            kept = list(chain)
            kept[-1] += " ✓"

    expr = _strip_outer_parens(expr)
    think = "\n".join(kept)
    return f"<think>\n{think}\n</think>\n<answer> {expr} </answer>", expr
