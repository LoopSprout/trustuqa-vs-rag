"""Rigorous analysis of the reduced-method controlled experiment.

Adds: bootstrap CI, answer F1, unanswerable false-answer rate, per-source,
evidence coverage, prompt/completion token split, p50/p95 latency,
tokens/correct and latency/correct, paired tests, replication check, Pareto front.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METHODS = [
    "Hybrid-RAG",
    "Hybrid-RAG-k12",
    "TableStruct-RAG",
    "Rerank-RAG",
    "RAG-Balanced",
    "RAG-Pro-v2",
    "RAG-OracleContext",
    "TrustUQA-LLM",
    "TrustUQA-OracleQuery",
]
TABLE_NAMES = {"books", "employees", "movies"}


def load_predictions(raw: Path, tag: str, method: str) -> Dict[str, Dict[str, Any]]:
    p = raw / f"predictions_{tag}_{method}.jsonl"
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["qid"]] = r
    return out


def bootstrap_mean(vals: Sequence[float], n_boot: int = 4000, seed: int = 42) -> Tuple[float, float, float]:
    arr = np.asarray(list(vals), dtype=float)
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(arr.mean()), float(lo), float(hi)


def paired_diff(a: Sequence[int], b: Sequence[int], n_boot: int = 4000, seed: int = 42) -> Tuple[float, float, float]:
    diff = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(diff.mean()), float(lo), float(hi)


def mcnemar(a: Sequence[int], b: Sequence[int]) -> Tuple[int, int, float]:
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n = n10 + n01
    if n == 0:
        return n10, n01, 1.0
    k = min(n10, n01)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return n10, n01, min(1.0, 2 * tail)


def full_table_ids(uid: str) -> Set[str]:
    # table:books:full -> 12 row ids
    parts = uid.split(":")
    if len(parts) == 3 and parts[0] == "table" and parts[2] == "full" and parts[1] in TABLE_NAMES:
        return {f"table:{parts[1]}:row:{i}" for i in range(1, 13)}
    return {uid}


def expand_context(ids: Iterable[str]) -> Set[str]:
    out: Set[str] = set()
    for uid in ids:
        out |= full_table_ids(uid)
    return out


def pctl(vals: Sequence[float], q: float) -> float:
    if not vals:
        return float("nan")
    return float(np.percentile(np.asarray(vals, dtype=float), q))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results_rigorous")
    ap.add_argument("--tag", default="deepseek-v4.1-flash")
    ap.add_argument("--baseline-dir", default="results_cloud")
    args = ap.parse_args()
    out_dir = ROOT / args.results_dir
    raw = out_dir / "raw"
    questions = json.loads((ROOT / "data" / "benchmark" / "questions.json").read_text(encoding="utf-8"))
    qmap = {q["id"]: q for q in questions}
    qids = [q["id"] for q in questions]
    answerable = [q for q in questions if q["answerable"]]
    unanswerable = [q for q in questions if not q["answerable"]]

    preds = {m: load_predictions(raw, args.tag, m) for m in METHODS}
    preds = {m: p for m, p in preds.items() if p}
    if "TrustUQA-LLM" not in preds:
        print("missing TrustUQA-LLM predictions")
        return 1

    summary: Dict[str, Any] = {"methods": {}, "paired_vs_trustuqa": {}, "paired_vs_hybrid": {}, "replication": {}}

    for m, pm in preds.items():
        correct = [1 if pm[qid]["correct"] else 0 for qid in qids]
        f1s = [float(pm[qid].get("f1", 0.0)) for qid in qids]
        ans_ok = [1 if pm[q["id"]]["correct"] else 0 for q in answerable]
        unans_ok = [1 if pm[q["id"]]["correct"] else 0 for q in unanswerable]
        refusal_ans = sum(1 for q in answerable if pm[q["id"]].get("refusal"))
        calls = [int(pm[qid].get("llm_calls", 0)) for qid in qids]
        pt = [int(pm[qid].get("prompt_tokens", 0)) for qid in qids]
        ct = [int(pm[qid].get("completion_tokens", 0)) for qid in qids]
        lat = [float(pm[qid].get("llm_latency", 0.0) or 0.0) for qid in qids]
        wall = [float(pm[qid].get("elapsed", 0.0) or 0.0) for qid in qids]

        # evidence coverage (only for methods that actually expose retrieved evidence;
        # TrustUQA never puts raw evidence into a RAG context, so mark it N/A)
        comp_vals, rec_vals, prec_vals = [], [], []
        cv_complete, cv_incomplete = [], []
        has_retrieval = any(pm[qid].get("retrieved_ids") for qid in qids)
        if has_retrieval:
            for q in answerable:
                if not q["gold_evidence"]:
                    continue
                gold = set(q["gold_evidence"])
                ctx = expand_context(pm[q["id"]].get("retrieved_ids", []))
                inter = len(gold & ctx)
                rec = inter / len(gold)
                prec = inter / len(ctx) if ctx else 0.0
                comp = 1.0 if gold.issubset(ctx) else 0.0
                rec_vals.append(rec)
                prec_vals.append(prec)
                comp_vals.append(comp)
                (cv_complete if comp else cv_incomplete).append(1 if pm[q["id"]]["correct"] else 0)

        total_tokens = sum(pt) + sum(ct)
        n_correct = sum(correct)
        entry = {
            "n": len(qids),
            "accuracy": bootstrap_mean(correct),
            "f1": float(np.mean(f1s)) if f1s else 0.0,
            "answerable_accuracy": bootstrap_mean(ans_ok),
            "unanswerable_accuracy": bootstrap_mean(unans_ok),
            "false_answer_rate_unanswerable": 1 - float(np.mean(unans_ok)) if unans_ok else None,
            "refusal_rate_answerable": refusal_ans / len(answerable),
            "avg_calls": float(np.mean(calls)),
            "prompt_tokens_total": int(sum(pt)),
            "completion_tokens_total": int(sum(ct)),
            "total_tokens": int(total_tokens),
            "prompt_tokens_per_q": float(np.mean(pt)),
            "completion_tokens_per_q": float(np.mean(ct)),
            "tokens_per_q": float(np.mean([a + b for a, b in zip(pt, ct)])),
            "latency_per_q": float(np.mean(lat)),
            "latency_p50": pctl(lat, 50),
            "latency_p95": pctl(lat, 95),
            "wall_per_q": float(np.mean(wall)),
            "wall_p95": pctl(wall, 95),
            "llm_latency_total": float(sum(lat)),
            "tokens_per_correct": (total_tokens / n_correct) if n_correct else None,
            "latency_per_correct": (sum(lat) / n_correct) if n_correct else None,
            "correct_count": n_correct,
            "evidence_complete_rate": float(np.mean(comp_vals)) if comp_vals else None,
            "evidence_recall": float(np.mean(rec_vals)) if rec_vals else None,
            "evidence_precision": float(np.mean(prec_vals)) if prec_vals else None,
            "accuracy_given_complete_evidence": float(np.mean(cv_complete)) if cv_complete else None,
            "accuracy_given_incomplete_evidence": float(np.mean(cv_incomplete)) if cv_incomplete else None,
            "status_counts": dict((s, sum(1 for q in qids if pm[q].get("status") == s)) for s in set(pm[q].get("status") for q in qids)),
        }
        # per source / category
        entry["by_source"] = {}
        entry["by_category"] = {}
        for src in ["table", "kg", "tkg"]:
            vals = [1 if pm[q["id"]]["correct"] else 0 for q in questions if q["source"] == src]
            entry["by_source"][src] = float(np.mean(vals)) if vals else None
        for cat in sorted({q["category"] for q in questions}):
            vals = [1 if pm[q["id"]]["correct"] else 0 for q in questions if q["category"] == cat]
            entry["by_category"][cat] = float(np.mean(vals)) if vals else None
        summary["methods"][m] = entry

    # paired tests
    ref = [1 if preds["TrustUQA-LLM"][qid]["correct"] else 0 for qid in qids]
    hybrid = preds.get("Hybrid-RAG")
    for m in preds:
        if m == "TrustUQA-LLM":
            continue
        arr = [1 if preds[m][qid]["correct"] else 0 for qid in qids]
        d, lo, hi = paired_diff(ref, arr)
        n10, n01, p = mcnemar(ref, arr)
        summary["paired_vs_trustuqa"][m] = {"diff": d, "ci": [lo, hi], "b": n10, "c": n01, "p": p}
        if hybrid:
            harr = [1 if hybrid[qid]["correct"] else 0 for qid in qids]
            d2, lo2, hi2 = paired_diff(harr, arr)
            n102, n012, p2 = mcnemar(harr, arr)
            summary["paired_vs_hybrid"][m] = {"diff": d2, "ci": [lo2, hi2], "b": n102, "c": n012, "p": p2}

    # replication vs previous run (same methods/config, different run)
    base_raw = ROOT / args.baseline_dir / "raw"
    for m in preds:
        old = load_predictions(base_raw, args.tag, m)
        if not old:
            continue
        same = 0
        total = 0
        for qid in qids:
            if qid in preds[m] and qid in old:
                total += 1
                same += int(preds[m][qid]["correct"] == old[qid]["correct"])
        summary["replication"][m] = {"agreement": same / total if total else None, "n": total}

    # Pareto frontier (accuracy max, tokens/q min, latency/q min)
    pts = []
    for m, e in summary["methods"].items():
        if m in ("RAG-OracleContext", "TrustUQA-OracleQuery"):
            continue
        pts.append((m, e["accuracy"][0], e["tokens_per_q"], e["latency_per_q"]))
    frontier = []
    for m, a, t, l in pts:
        dominated = any((a2 >= a and t2 <= t and l2 <= l and (a2 > a or t2 < t or l2 < l)) for m2, a2, t2, l2 in pts if m2 != m)
        if not dominated:
            frontier.append(m)
    summary["pareto_frontier"] = frontier

    (out_dir / "rigorous_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # markdown report
    L = []
    L.append("# 严谨版 RAG 对照实验：准确率 / token / 时间 / 可信指标\n")
    L.append(f"- 结果目录：`{args.results_dir}`；模型：`{args.tag}`（OpenCode Go deepseek-v4.1-flash）\n- 题集：65 题，含 8 道不可回答；同一题集、同一提示、同一 embedding（本地 bge-m3）\n")
    L.append("## 1. 主结果\n")
    L.append("| 方法 | 准确率 | 95% CI | F1 | 可回答 | 不可回答 | 误答率 | 每题调用 | tokens/题 | 耗时/题(s) | p95 耗时(s) | 每正确题 tokens | 每正确题耗时(s) |")
    L.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in METHODS:
        if m not in summary["methods"]:
            continue
        e = summary["methods"][m]
        tpc = f"{e['tokens_per_correct']:.0f}" if e["tokens_per_correct"] is not None else "—"
        lpc = f"{e['latency_per_correct']:.2f}" if e["latency_per_correct"] is not None else "—"
        L.append(f"| {m} | {e['accuracy'][0]:.3f} | [{e['accuracy'][1]:.3f}, {e['accuracy'][2]:.3f}] | {e['f1']:.3f} | "
                 f"{e['answerable_accuracy'][0]:.3f} | {e['unanswerable_accuracy'][0]:.3f} | {e['false_answer_rate_unanswerable']:.3f} | "
                 f"{e['avg_calls']:.2f} | {e['tokens_per_q']:.0f} | {e['latency_per_q']:.2f} | {e['latency_p95']:.2f} | {tpc} | {lpc} |")
    L.append("\n## 2. 分数据源\n")
    L.append("| 方法 | 表格 (27) | KG (21) | 时序 KG (17) |")
    L.append("|---|---:|---:|---:|")
    for m in METHODS:
        e = summary["methods"].get(m)
        if not e:
            continue
        b = e["by_source"]
        L.append(f"| {m} | {b['table']:.3f} | {b['kg']:.3f} | {b['tkg']:.3f} |")
    L.append("\n## 3. 检索证据与阅读能力\n")
    L.append("| 方法 | 证据完整率 | Recall | Precision | 完整时准确率 | 不完整时准确率 |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for m in METHODS:
        e = summary["methods"].get(m)
        if not e or e.get("evidence_complete_rate") is None:
            continue
        L.append(f"| {m} | {e['evidence_complete_rate']:.3f} | {e['evidence_recall']:.3f} | {e['evidence_precision']:.3f} | "
                 f"{(e['accuracy_given_complete_evidence'] or 0):.3f} | {(e['accuracy_given_incomplete_evidence'] or 0):.3f} |")
    L.append("\n> 说明：TrustUQA-LLM 与 TrustUQA-OracleQuery 不把原始证据放进 RAG 上下文，因此“证据完整率”标为 N/A，而不是 0；"
             "整表结构化的 Precision 偏低是因为有意把整张表的 12 行都放进去，主要应看 Recall / Complete-Evidence。\n")
    L.append("\n## 4. token 与时间拆分\n")
    L.append("| 方法 | prompt tokens/题 | completion tokens/题 | 总 tokens/题 | 平均耗时 | p50 | p95 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for m in METHODS:
        e = summary["methods"].get(m)
        if not e:
            continue
        L.append(f"| {m} | {e['prompt_tokens_per_q']:.0f} | {e['completion_tokens_per_q']:.0f} | {e['tokens_per_q']:.0f} | {e['latency_per_q']:.2f} | {e['latency_p50']:.2f} | {e['latency_p95']:.2f} |")
    L.append("\n## 5. 配对检验\n")
    L.append("### 5.1 相对 TrustUQA-LLM\n")
    L.append("| 方法 | 准确率差 | 配对 95% CI | McNemar b/c | p |")
    L.append("|---|---:|---|---:|---:|")
    for m, v in summary["paired_vs_trustuqa"].items():
        L.append(f"| {m} | {v['diff']:+.3f} | [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] | {v['b']}/{v['c']} | {v['p']:.4f} |")
    L.append("\n### 5.2 相对 Hybrid-RAG（原基线）\n")
    L.append("| 方法 | 准确率差 | 配对 95% CI | McNemar b/c | p |")
    L.append("|---|---:|---|---:|---:|")
    for m, v in summary["paired_vs_hybrid"].items():
        L.append(f"| {m} | {v['diff']:+.3f} | [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] | {v['b']}/{v['c']} | {v['p']:.4f} |")
    L.append("\n## 6. 与上一轮实验的复现一致性\n")
    L.append("| 方法 | 两次运行同一题判定一致率 | 比较题数 |")
    L.append("|---|---:|---:|")
    for m, v in summary["replication"].items():
        if v["agreement"] is not None:
            L.append(f"| {m} | {v['agreement']:.3f} | {v['n']} |")
    L.append(f"\n**Pareto 前沿**（准确率越高、tokens/耗时越低越好）：{', '.join(summary['pareto_frontier'])}\n")
    L.append("\n## 7. 结论要点\n")
    L.append("1. 结果首先看 **准确率 + 95% CI**，再看 **每正确题 tokens / 每正确题耗时**；单看每题平均会奖励“答错也便宜”的方法。")
    L.append("2. **证据完整率**用来解释 RAG 的失败来源；**完整时准确率** 接近 100% 说明主要瓶颈在检索，而不是阅读。")
    L.append("3. **误答率**（不可回答题给出非拒答）和 **弃答率** 是可信性的直接指标；它们与准确率同等重要。")
    L.append("4. 时间使用 **LLM 调用累计延迟** 的 p50/p95，避免受并发调度影响；wall time 受线程数影响，仅作参考。")
    L.append("5. 只有同时满足“准确率高、每正确题代价低、误答率低”的方法才适合生产；其余方法应按场景（成本优先/可信优先）选择。")
    (out_dir / "RIGOROUS_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", out_dir / "RIGOROUS_REPORT.md")
    print("\n".join(L[:30]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
