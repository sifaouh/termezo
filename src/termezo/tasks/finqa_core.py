"""FinQA (Chen et al., 2021): numerical reasoning over financial reports (text + one table).

Shared by tasks/finqa.py (training) and lm_eval_tasks/finqa_utils.py (eval) so that
prompts, gold traces and the answer checker cannot drift. No heavy imports: lm-eval loads this
module directly.

* Data: the original release (github.com/czyssrs/FinQA, dataset/{train,dev,test}.json:
  6251 / 883 / 1147). It keeps the gold program; the script-free HF mirrors drop it.
  Downloaded to data/finqa_raw/ (gitignored) on first use; override with FINQA_DATA_DIR.
* Prompt: the full report excerpt (pre_text, table, post_text) + question. This is the
  standard LLM setting, with no retriever and no gold-evidence oracle.
* Training target: the gold program executed step by step, e.g.
      <reasoning>\n14001 / 26302 = 0.53232\n</reasoning>\n<answer> 0.53232 </answer>
* Metric: execution accuracy on the final answer. A number matches the gold exe_ans within a
  relative tolerance, also accepting the x100 / /100 percent-scale variants: FinQA golds
  give "what percentage" answers as either fractions or percents.
"""

import json
import math
import os
import re
import urllib.request

from termezo.paths import REPO_ROOT

_DATA_DIR = os.environ.get("FINQA_DATA_DIR", os.path.join(REPO_ROOT, "data", "finqa_raw"))
_URL = "https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/{}.json"

REL_TOL = 1e-2         # finqa_acc
REL_TOL_STRICT = 1e-3  # finqa_acc_strict


def load_split(split):
    """Raw FinQA examples for split in {"train", "dev", "test"}."""
    path = os.path.join(_DATA_DIR, f"{split}.json")
    if not os.path.exists(path):
        os.makedirs(_DATA_DIR, exist_ok=True)
        tmp = f"{path}.tmp{os.getpid()}"
        urllib.request.urlretrieve(_URL.format(split), tmp)
        os.replace(tmp, path)
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------- prompt

def _clean(sentences):
    # FinQA's text lists contain many "." placeholder lines.
    return [s.strip() for s in sentences if s.strip() not in ("", ".")]


def format_table(table):
    return "\n".join("| " + " | ".join(c.strip() for c in row) + " |" for row in table)


def build_instruction(ex):
    parts = ["\n".join(_clean(ex["pre_text"])), format_table(ex["table"]), "\n".join(_clean(ex["post_text"]))]
    report = "\n\n".join(p for p in parts if p)
    return (
        "Answer the question using the following excerpt from a financial report.\n\n"
        f"{report}\n\n"
        f"Question: {ex['qa']['question'].strip()}\n"
        "Show your calculation in <reasoning> </reasoning> tags, then give the final answer "
        "as a single number (or yes/no) in <answer> </answer> tags."
    )


# ---------------------------------------------------------------- gold program -> trace

_OPS = r"(?:add|subtract|multiply|divide|exp|greater|table_max|table_min|table_sum|table_average)"
_STEP_SPLIT = re.compile(r"\)\s*,\s*(?=" + _OPS + r"\()")
_STEP = re.compile(r"^\s*(" + _OPS + r")\((.*)$", re.DOTALL)
_CONST = re.compile(r"^const_(m?)(\d+(?:\.\d+)?)$")
_ARITH = {
    "add": (lambda a, b: a + b, "+"),
    "subtract": (lambda a, b: a - b, "-"),
    "multiply": (lambda a, b: a * b, "*"),
    "divide": (lambda a, b: a / b, "/"),
    "exp": (lambda a, b: a ** b, "^"),
}


def str_to_num(text):
    """FinQA's number parser: drop commas; 'x%' -> x/100; const_k / const_mk; None if not numeric."""
    text = text.replace(",", "").strip()
    m = _CONST.match(text)
    if m:
        v = float(m.group(2))
        return -v if m.group(1) else v
    try:
        return float(text)
    except ValueError:
        if text.endswith("%"):
            try:
                return float(text[:-1]) / 100.0
            except ValueError:
                return None
        return None


def _row_values(cells):
    # FinQA's process_row: strip "$", keep the text before "(", parse; any bad cell -> None.
    out = []
    for c in cells:
        v = str_to_num(c.replace("$", "").strip().split("(")[0].strip())
        if v is None:
            return None
        out.append(v)
    return out


def fmt(x):
    if isinstance(x, str):
        return x
    if x == int(x) and abs(x) < 1e15:
        return str(int(x))
    if abs(x) < 1e-4:  # plain decimal with 3 significant digits (no scientific notation)
        return f"{x:.{2 - math.floor(math.log10(abs(x)))}f}".rstrip("0").rstrip(".")
    return f"{x:.5f}".rstrip("0").rstrip(".")


def _parse_program(program):
    program = program.strip()
    if program.endswith(")"):
        program = program[:-1]
    steps = []
    for chunk in _STEP_SPLIT.split(program):  # "op(a, b" (closing parens already removed)
        m = _STEP.match(chunk)
        if not m:
            return None
        args = [a.strip() for a in m.group(2).rsplit(",", 1)]
        if len(args) != 2:
            return None
        steps.append((m.group(1), args[0], args[1]))
    return steps


def run_program(program, table):
    """Execute a FinQA program. Returns (trace_lines, result) or None if it does not execute."""
    steps = _parse_program(program)
    if not steps:
        return None
    rows = {r[0].strip(): r[1:] for r in table if r}
    res, lines = [], []

    def arg(a):
        if a.startswith("#"):
            k = int(a[1:])
            return res[k] if k < len(res) and not isinstance(res[k], str) else None
        return str_to_num(a)

    for op, a, b in steps:
        if op in _ARITH or op == "greater":
            x, y = arg(a), arg(b)
            if x is None or y is None:
                return None
            if op == "greater":
                r = "yes" if x > y else "no"
                lines.append(f"{fmt(x)} > {fmt(y)}? {r}")
            else:
                fn, sym = _ARITH[op]
                try:
                    r = fn(x, y)
                except (ZeroDivisionError, OverflowError):
                    return None
                if isinstance(r, complex) or math.isnan(r) or math.isinf(r):
                    return None
                lines.append(f"{fmt(x)} {sym} {fmt(y)} = {fmt(r)}")
        else:  # table_* over the row named a
            vals = _row_values(rows[a]) if a in rows else None
            if not vals:
                return None
            kind, shown = op[len("table_"):], [fmt(v) for v in vals]
            if kind == "sum":
                r = sum(vals)
                lines.append(f"sum of {a}: {' + '.join(shown)} = {fmt(r)}")
            elif kind == "average":
                r = sum(vals) / len(vals)
                lines.append(f"average of {a}: ({' + '.join(shown)}) / {len(vals)} = {fmt(r)}")
            else:
                r = max(vals) if kind == "max" else min(vals)
                lines.append(f"{kind} of {a}: {kind}({', '.join(shown)}) = {fmt(r)}")
        res.append(r)
    return lines, res[-1]


def gold_answer(ex):
    """Gold exe_ans: float, or "yes"/"no"."""
    a = ex["qa"]["exe_ans"]
    return a.strip().lower() if isinstance(a, str) else float(a)


def gold_response(ex):
    """SFT target from the gold program, or None if the program does not reproduce exe_ans."""
    out = run_program(ex["qa"]["program"], ex["table"])
    if out is None:
        return None
    lines, result = out
    gold = gold_answer(ex)
    if isinstance(gold, str) or isinstance(result, str):
        if result != gold:
            return None
    elif not math.isclose(result, gold, rel_tol=1e-4, abs_tol=1e-5):
        return None
    return "<reasoning>\n" + "\n".join(lines) + "\n</reasoning>\n<answer> " + fmt(result) + " </answer>"


# ---------------------------------------------------------------- answer checking

_NUM = re.compile(r"-?(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?(\s*%)?")
_YESNO = re.compile(r"\b(yes|no)\b", re.IGNORECASE)


def extract_answer(completion):
    """Text inside the last <answer> tag (lm-eval strips the "</answer>" stop string), or None."""
    i = completion.rfind("<answer>")
    if i < 0:
        return None
    return completion[i + len("<answer>"):].split("</answer>")[0].strip()


def _first_number(text):
    m = _NUM.search(text.replace("−", "-").replace("$", ""))
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", "").replace("%", "").strip())
    except ValueError:
        return None


def _last_number(text):
    nums = list(_NUM.finditer(text.replace("−", "-").replace("$", "")))
    if not nums:
        return None
    try:
        return float(nums[-1].group(0).replace(",", "").replace("%", "").strip())
    except ValueError:
        return None


def is_correct(completion, gold, rel_tol=REL_TOL):
    """gold: float or "yes"/"no". Uses the <answer> tag if present, else the last number/yes-no."""
    ans = extract_answer(completion)
    text = ans if ans is not None else completion
    if isinstance(gold, str):
        hits = _YESNO.findall(text)
        if not hits:
            return False
        return (hits[0] if ans is not None else hits[-1]).lower() == gold
    v = _first_number(text) if ans is not None else _last_number(text)
    if v is None:
        return False
    # Within rel_tol, or equal at 5 decimals (FinQA's own criterion: exe_ans is stored rounded).
    return any(math.isclose(c, gold, rel_tol=rel_tol, abs_tol=1e-6) or round(c, 5) == round(gold, 5)
               for c in (v, v / 100.0, v * 100.0))
