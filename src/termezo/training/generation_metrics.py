import re
import string
from collections import Counter


def normalize_answer(s):
    s = s.lower()
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    # Punctuation -> spaces so hyphens don't fuse tokens
    s = s.translate(str.maketrans(string.punctuation, ' ' * len(string.punctuation)))
    return ' '.join(s.split())


def token_f1(pred, golds):
    pred_tokens = normalize_answer(pred).split()
    if not pred_tokens:
        return 0.0
    best = 0.0
    for gold in golds:
        gold_tokens = normalize_answer(gold).split()
        if not gold_tokens:
            continue
        common = Counter(pred_tokens) & Counter(gold_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        p = num_same / len(pred_tokens)
        r = num_same / len(gold_tokens)
        best = max(best, 2 * p * r / (p + r))
    return best


def extract_final_number(text):
    # Like lm-eval's gsm8k flexible-extract: number after "####", else last number.
    m = re.search(r'####\s*(-?[\d,]+(?:\.\d+)?)', text)
    if not m:
        matches = re.findall(r'-?[\d,]+(?:\.\d+)?', text)
        if not matches:
            return None
        m_str = matches[-1]
    else:
        m_str = m.group(1)
    return m_str.replace(',', '').rstrip('.')


def exact_match(pred, golds):
    pred_answer = extract_final_number(pred)
    if pred_answer is None:
        return 0.0
    return 1.0 if any(extract_final_number(gold) == pred_answer for gold in golds) else 0.0
