"""Analyze the few-shot demonstration count ablation for TrustUQA-LLM."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METHODS = [("TrustUQA-LLM", "8 个示例"), ("TrustUQA-LLM-d2", "2 个示例"), ("TrustUQA-LLM-d1", "1 个示例")]


def load(raw: Path, tag: str, method: str) -> Dict[str, Dict]:
    p = raw / f"predictions_{tag}_{method}.jsonl"
    if not p.exists():
        return {}
    return {r["qid"]: r for r in (json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip())}


def ci(vals: Sequence[float], n_boot=4000):
    a = np.asarray(vals, float)
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    m = a[idx].mean(1)
    return float(a.mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975))


def mcnemar(a, b):
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n = n10 + n01
    if n == 0:
        return n10, n01, 1.0
    k = min(n10, n01)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return n10, n01, min(1.0, 2 * tail)


def paired_diff(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(d), size=(4000, len(d)))
    means = d[idx].mean(1)
    return float(d.mean()), float(np.quantile(means, .025)), float(np.quantile(means, .975))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results_demo")
    ap.add_argument("--tag", default="deepseek-v4.1-flash")
    args = ap.parse_args()
    raw = ROOT / args.results_dir / "raw"
    questions = json.loads((ROOT / "data" / "benchmark" / "questions.json").read_text(encoding="utf-8"))
    qids = [q["id"] for q in questions]
    answerable = [q for q in questions if q["answerable"]]
    unans = [q for q in questions if not q["answerable"]]

    preds = {m: load(raw, args.tag, m) for m, _ in METHODS}
    if not preds["TrustUQA-LLM"]:
        print("missing full-demo predictions")
        return 1

    rows = []
    summary = {}
    for m, label in METHODS:
        pm = preds[m]
        if not pm:
            continue
        correct = [1 if pm[qid]["correct"] else 0 for qid in qids]
        acc, lo, hi = ci(correct)
        pt = [pm[qid].get("prompt_tokens", 0) for qid in qids]
        ct = [pm[qid].get("completion_tokens", 0) for qid in qids]
        lat = [pm[qid].get("llm_latency", 0.0) for qid in qids]
        calls = [pm[qid].get("llm_calls", 0) for qid in qids]
        status = {}
        for qid in qids:
            s = pm[qid].get("status") or "n/a"
            status[s] = status.get(s, 0) + 1
        entry = {
            "label": label, "accuracy": (acc, lo, hi),
            "answerable_acc": float(np.mean([1 if pm[q["id"]]["correct"] else 0 for q in answerable])),
            "unanswerable_acc": float(np.mean([1 if pm[q["id"]]["correct"] else 0 for q in unans])),
            "prompt_tokens_per_q": float(np.mean(pt)),
            "completion_tokens_per_q": float(np.mean(ct)),
            "tokens_per_q": float(np.mean(np.array(pt) + np.array(ct))),
            "latency_per_q": float(np.mean(lat)),
            "latency_p95": float(np.percentile(lat, 95)),
            "calls_per_q": float(np.mean(calls)),
            "status": status,
        }
        summary[m] = entry
        rows.append((m, label, acc, lo, hi, entry))

    # paired tests vs full 8
    base = [1 if preds["TrustUQA-LLM"][qid]["correct"] else 0 for qid in qids]
    paired = {}
    for m, label in METHODS[1:]:
        if not preds[m]:
            continue
        arr = [1 if preds[m][qid]["correct"] else 0 for qid in qids]
        d, lo, hi = paired_diff(base, arr)
        b, c, p = mcnemar(base, arr)
        paired[m] = {"diff": d, "ci": (lo, hi), "b": b, "c": c, "p": p}

    lines = ["# 少样本示例数量消融：8 / 2 / 1 个示例\n",
             "- 模型：OpenCode Go `deepseek-v4.1-flash` + 本地 `bge-m3`；同一 65 题；每个数据源均构造 8 条示例，测试时截取前 N 条。\n",
             "| 方法 | 准确率 | 95% CI | 可回答 | 不可回答 | 每题 prompt tokens | 每题 completion tokens | 每题总 tokens | LLM耗时/题 | p95 | 每题调用 |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m, label, acc, lo, hi, e in rows:
        lines.append(f"| {label} | {acc:.3f} | [{lo:.3f}, {hi:.3f}] | {e['answerable_acc']:.3f} | {e['unanswerable_acc']:.3f} | "
                     f"{e['prompt_tokens_per_q']:.0f} | {e['completion_tokens_per_q']:.0f} | {e['tokens_per_q']:.0f} | "
                     f"{e['latency_per_q']:.2f} | {e['latency_p95']:.2f} | {e['calls_per_q']:.2f} |")
    lines.append("\n## 配对比较（vs 8 个示例）\n")
    lines.append("| 方法 | 准确率差 | 配对 95% CI | McNemar b/c | p |")
    lines.append("|---|---:|---|---:|---:|")
    for m, v in paired.items():
        lines.append(f"| {m} | {v['diff']:+.3f} | [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] | {v['b']}/{v['c']} | {v['p']:.4f} |")
    lines.append("\n## 状态分布\n")
    for m, label, _, _, _, e in rows:
        lines.append(f"- {label}: {e['status']}")
    lines.append("\n## 解读\n")
    lines.append("示例数量主要影响 **prompt tokens**。如果 2 个示例与 8 个示例准确率接近（CI 重叠、McNemar 不显著），"
                 "而 tokens 明显下降，则“减少示例”是划算的；如果 1 个示例导致准确率显著下降，说明最少示例数不能低于 2。")
    (ROOT / args.results_dir / "DEMO_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (ROOT / args.results_dir / "demo_summary.json").write_text(json.dumps({"methods": summary, "paired_vs_full": paired}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
