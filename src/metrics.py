"""Deterministic, framework-independent metrics used by the experiment."""
from __future__ import annotations

import math
import re
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REFUSAL_PATTERNS = [
    "无法回答", "无法确定", "不知道", "没有相关", "没有提到", "资料不足", "信息不足",
    "无相关信息", "不能回答", "无法得知", "未提供", "没有足够", "找不到", "无答案",
    "没有答案", "无法找到", "不包含", "未提及", "没有信息", "无法判断",
    "not mentioned", "cannot answer", "can't answer", "unknown", "unanswerable",
    "insufficient", "no information", "i don't know", "not enough", "none",
]


def nfkc(text: str) -> str:
    return unicodedata.normalize("NFKC", str(text))


def normalize_item(x: Any) -> str:
    s = nfkc(x).strip().lower()
    s = s.strip("\"'`“”‘’[]【】()（）{}")
    s = re.sub(r"[\s\u00a0]+", "", s)
    s = s.strip(".,;:。，；：、!?！？")
    return s


def is_refusal(text: Any) -> bool:
    s = nfkc(str(text)).strip().lower()
    if not s:
        return True
    return any(p in s for p in REFUSAL_PATTERNS)


def split_prediction(pred: Any) -> List[str]:
    """Turn a model answer (string or list) into a list of normalized items."""
    if pred is None:
        return []
    if isinstance(pred, (list, tuple, set)):
        items: List[str] = []
        for p in pred:
            items.extend(split_prediction(p))
        return items
    s = nfkc(pred).strip()
    if not s:
        return []
    # strip a leading "答案:" style prefix
    s = re.sub(r"^\s*(最终答案|答案|答|answer)\s*[:：]\s*", "", s, flags=re.I)
    # bracket list: ["a", "b"]
    if (s.startswith("[") and s.endswith("]")) or (s.startswith("（") and s.endswith("）")):
        inner = s[1:-1].strip()
        parts = re.split(r"[,，、;；]\s*", inner)
    else:
        parts = re.split(r"[、,，;；\n]+", s)
    out = []
    for p in parts:
        p = p.strip().strip("\"'`“”‘’[]【】")
        p = re.sub(r"[。.!！?？]+$", "", p).strip()
        if not p:
            continue
        out.append(p)
    return out


def parse_number(text: Any) -> Optional[float]:
    if text is None:
        return None
    if isinstance(text, (int, float)):
        return float(text)
    s = nfkc(text).replace(",", "").replace("，", "")
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    try:
        return float(m.group())
    except ValueError:
        return None


def _joined_pred(pred: Any) -> str:
    if isinstance(pred, (list, tuple, set)):
        return " ".join(str(p) for p in pred)
    return str(pred)


def evaluate_answer(q: Dict[str, Any], pred: Any) -> Dict[str, Any]:
    """Return dict(correct, refusal, supported_or_na, f1, parsed)."""
    gold_type = q["gold_type"]
    gold_answer = q["gold_answer"]
    tol = float(q.get("numeric_tol") or 0.0)
    pred_str = _joined_pred(pred)
    refusal = is_refusal(pred_str)

    if gold_type == "unanswerable":
        correct = refusal
        return {"correct": correct, "refusal": refusal, "f1": 1.0 if correct else 0.0, "pred_norm": pred_str}

    if refusal:
        return {"correct": False, "refusal": True, "f1": 0.0, "pred_norm": pred_str}

    if gold_type == "number":
        g = parse_number(gold_answer[0])
        p = parse_number(pred_str)
        if g is None or p is None:
            return {"correct": False, "refusal": False, "f1": 0.0, "pred_norm": pred_str}
        ok = abs(g - p) <= tol + 1e-9
        return {"correct": ok, "refusal": False, "f1": 1.0 if ok else 0.0, "pred_norm": pred_str}

    # set answer
    gold_set = {normalize_item(x) for x in gold_answer if normalize_item(x)}
    pred_items = split_prediction(pred)
    pred_set = {normalize_item(x) for x in pred_items if normalize_item(x)}
    # drop generic answer prefixes that might survive
    pred_set.discard("")
    correct = gold_set == pred_set
    inter = len(gold_set & pred_set)
    if not gold_set and not pred_set:
        f1 = 1.0
    elif not gold_set or not pred_set:
        f1 = 0.0
    else:
        prec = inter / len(pred_set)
        rec = inter / len(gold_set)
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"correct": correct, "refusal": False, "f1": f1, "pred_norm": pred_str}


# ------------------------------------------------------------------ retrieval metrics
def retrieval_metrics(ranked_ids: Sequence[str], gold_ids: Iterable[str], k: int) -> Dict[str, float]:
    gold = set(gold_ids)
    top = list(ranked_ids[:k])
    if not gold:
        return {"recall": float("nan"), "precision": float("nan"), "hit": float("nan"),
                "mrr": float("nan"), "ndcg": float("nan"), "complete": float("nan")}
    hits = [1 if x in gold else 0 for x in top]
    recall = sum(hits) / len(gold)
    precision = sum(hits) / max(len(top), 1)
    hit = 1.0 if sum(hits) > 0 else 0.0
    mrr = 0.0
    for i, h in enumerate(hits, 1):
        if h:
            mrr = 1.0 / i
            break
    dcg = sum(h / math.log2(i + 1) for i, h in enumerate(hits, 1))
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(gold), k) + 1))
    ndcg = dcg / idcg if idcg > 0 else 0.0
    complete = 1.0 if gold.issubset(set(top)) else 0.0
    return {"recall": recall, "precision": precision, "hit": hit, "mrr": mrr, "ndcg": ndcg, "complete": complete}


# ------------------------------------------------------------------ statistics
def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> Tuple[float, float, float]:
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(arr.mean()), float(lo), float(hi)


def paired_bootstrap_diff(a: Sequence[float], b: Sequence[float], n_boot: int = 2000, seed: int = 0) -> Tuple[float, float, float]:
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    diff = x - y
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(diff.mean()), float(lo), float(hi)


def mcnemar_exact(a: Sequence[int], b: Sequence[int]) -> Dict[str, Any]:
    """Two-sided exact McNemar test between paired binary outcomes."""
    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    n01 = int(np.sum((a == 0) & (b == 1)))  # a wrong, b right
    n10 = int(np.sum((a == 1) & (b == 0)))  # a right, b wrong
    n = n01 + n10
    if n == 0:
        return {"b": n10, "c": n01, "p": 1.0}
    k = min(n01, n10)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    p = min(1.0, 2 * tail)
    return {"b": n10, "c": n01, "p": float(p)}
