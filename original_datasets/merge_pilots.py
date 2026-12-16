"""Merge round-1 (pilot25, 100 questions) and round-2 (pilot50, 200 new questions)
into a combined 300-question (75 per dataset) result file and summary.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_pilot as rp  # noqa: E402

D = rp.OUT_DIR
DATASETS = ["WTQ", "WebQSP", "MetaQA", "CronQuestion"]
METHODS = ["LLM-Direct", "RAG-Balanced", "TrustUQA-LLM"]
ROUNDS = [("pilot25", "r1"), ("pilot50", "r2")]


def load_preds(tag: str, prefix: str):
    recs = []
    for line in (D / f"predictions_{tag}.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        r["round"] = tag
        r["orig_qid"] = r["qid"]
        r["qid"] = f"{prefix}_{r['qid']}"
        recs.append(r)
    return recs


def summary_cell(rs):
    n = len(rs)
    hits = sum(1 for r in rs if r["hit"])
    exacts = sum(1 for r in rs if r["exact"])
    corrects = sum(1 for r in rs if r["correct"])
    rng = np.random.default_rng(rp.SEED)
    arr = np.array([1 if r["correct"] else 0 for r in rs], dtype=float)
    boots = arr[rng.integers(0, n, size=(3000, n))].mean(axis=1)
    lat = sorted(r["latency"] for r in rs)
    p95 = lat[min(len(lat) - 1, int(0.95 * (len(lat) - 1)))]
    toks = [r["prompt_tokens"] + r["completion_tokens"] for r in rs]
    return {
        "n": n, "hit_rate": round(hits / n, 4), "correct_rate": round(corrects / n, 4),
        "hit_ci95": [round(float(np.quantile(boots, .025)), 4), round(float(np.quantile(boots, .975)), 4)],
        "exact_rate": round(exacts / n, 4),
        "status_counts": dict(Counter(r["status"] for r in rs)),
        "avg_tokens_per_q": round(float(np.mean(toks)), 1),
        "prompt_tokens_per_q": round(float(np.mean([r["prompt_tokens"] for r in rs])), 1),
        "completion_tokens_per_q": round(float(np.mean([r["completion_tokens"] for r in rs])), 1),
        "tokens_per_correct": round(float(np.sum(toks) / max(1, hits)), 1),
        "avg_latency_s": round(float(np.mean(lat)), 2),
        "p95_latency_s": round(float(p95), 2),
    }


def main():
    recs = []
    by_round = {}
    for tag, prefix in ROUNDS:
        rs = load_preds(tag, prefix)
        by_round[tag] = rs
        recs.extend(rs)
    print("loaded", {tag: len(rs) for tag, rs in by_round.items()}, "total", len(recs))

    # unique-question checks using stable keys per round
    keys = set()
    for r in recs:
        keys.add((r["dataset"], rp.stable_key(r["dataset"], r["meta"])))
    print("unique questions:", len(keys), {ds: sum(1 for d, _ in keys if d == ds) for ds in DATASETS})
    assert len(keys) == 300, len(keys)
    assert all(sum(1 for k in keys if k[0] == ds) == 75 for ds in DATASETS)

    recs.sort(key=lambda r: (DATASETS.index(r["dataset"]), r["round"], r["orig_qid"], METHODS.index(r["method"])))
    (D / "predictions_combined300.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")

    summary = {
        "tag": "combined300", "model": rp.MODEL, "base_url": rp.BASE_URL,
        "n_questions": len(keys), "rounds": {"pilot25": 100, "pilot50": 200},
        "datasets": {}, "methods": {}, "by_round": {},
        "note": "pilot25 (seed=42, 25/dataset) + pilot50 (seed=43, 50 new/dataset excluding pilot25); combined 75/dataset.",
    }
    for ds in DATASETS:
        summary["datasets"][ds] = {}
        for m in METHODS:
            rs = [r for r in recs if r["dataset"] == ds and r["method"] == m]
            assert len(rs) == 75, (ds, m, len(rs))
            summary["datasets"][ds][m] = summary_cell(rs)
    for m in METHODS:
        rs = [r for r in recs if r["method"] == m]
        summary["methods"][m] = summary_cell(rs)
    for tag, rs_all in by_round.items():
        summary["by_round"][tag] = {"n_questions": len(rs_all) // len(METHODS), "methods": {}, "datasets": {}}
        for m in METHODS:
            summary["by_round"][tag]["methods"][m] = summary_cell([r for r in rs_all if r["method"] == m])
        for ds in DATASETS:
            summary["by_round"][tag]["datasets"][ds] = {}
            for m in METHODS:
                summary["by_round"][tag]["datasets"][ds][m] = summary_cell(
                    [r for r in rs_all if r["dataset"] == ds and r["method"] == m])
    (D / "summary_combined300.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# 原始数据集云端正对照实验：两轮汇总（300 题）", "",
             f"- 模型：`{summary['model']}`（OpenCode Go）；温度 0；同一 prompt/执行器设置",
             "- 第一轮 pilot25：seed=42，每数据集 25 题，共 100 题；第二轮 pilot50：seed=43，每数据集 50 道新题（排除第一轮），共 200 题；",
             "- 汇总：每数据集 75 题，共 300 道不重复题；WTQ 按指代准确率（精确匹配），其余按答案命中率（Hit）。",
             "", "## 汇总主结果（每数据集 n=75）", "",
             "| 数据集 | 方法 | n | 正确率/Hit | 95% CI | exact | tokens/题 | tokens/正确题 | 耗时/题(s) | p95(s) | 状态 |",
             "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|"]
    for ds in DATASETS:
        for m in METHODS:
            e = summary["datasets"][ds][m]
            lines.append(f"| {ds} | {m} | {e['n']} | {e['correct_rate']:.1%} | [{e['hit_ci95'][0]:.1%}, {e['hit_ci95'][1]:.1%}] | {e['exact_rate']:.1%} | {e['avg_tokens_per_q']:.0f} | {e['tokens_per_correct']:.0f} | {e['avg_latency_s']:.1f} | {e['p95_latency_s']:.1f} | {e['status_counts']} |")
    lines += ["", "## 总体（n=300）", "", "| 方法 | n | 正确率 | 95% CI | 平均 tokens/题 | 平均耗时(s) |", "|---|---:|---:|---|---:|---:|"]
    for m in METHODS:
        e = summary["methods"][m]
        lines.append(f"| {m} | {e['n']} | {e['correct_rate']:.1%} | [{e['hit_ci95'][0]:.1%}, {e['hit_ci95'][1]:.1%}] | {e['avg_tokens_per_q']:.0f} | {e['avg_latency_s']:.1f} |")
    lines += ["", "## 分轮次总体正确率", "", "| 方法 | 第一轮（100 题） | 第二轮（200 题） | 两轮合并（300 题） |", "|---|---:|---:|---:|"]
    for m in METHODS:
        a = summary["by_round"]["pilot25"]["methods"][m]["correct_rate"]
        b = summary["by_round"]["pilot50"]["methods"][m]["correct_rate"]
        c = summary["methods"][m]["correct_rate"]
        lines.append(f"| {m} | {a:.1%} | {b:.1%} | {c:.1%} |")
    lines += ["", "## 分轮次分数据集正确率（%）：第一轮(n=25) → 第二轮(n=50) → 合并(n=75)", "",
              "| 数据集 | 方法 | 第一轮 | 第二轮 | 合并 |", "|---|---|---:|---:|---:|"]
    for ds in DATASETS:
        for m in METHODS:
            a = summary["by_round"]["pilot25"]["datasets"][ds][m]["correct_rate"]
            b = summary["by_round"]["pilot50"]["datasets"][ds][m]["correct_rate"]
            c = summary["datasets"][ds][m]["correct_rate"]
            lines.append(f"| {ds} | {m} | {a:.1%} | {b:.1%} | {c:.1%} |")
    (D / "COMBINED_REPORT_300.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("combined report written")
    for ds in DATASETS:
        print(ds, {m: f"{summary['datasets'][ds][m]['correct_rate']:.2f}" for m in METHODS})
    print("overall", {m: f"{summary['methods'][m]['correct_rate']:.2f}" for m in METHODS})


if __name__ == "__main__":
    main()
