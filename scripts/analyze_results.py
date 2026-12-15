"""Analyze predictions: accuracy, retrieval quality, trust metrics, statistics, figures."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import (  # noqa: E402
    bootstrap_ci,
    evaluate_answer,
    is_refusal,
    mcnemar_exact,
    paired_bootstrap_diff,
    retrieval_metrics,
)

METHOD_ORDER = [
    "LLM-Direct",
    "BM25-RAG",
    "Dense-RAG",
    "Hybrid-RAG",
    "Iterative-RAG",
    "Hybrid-RAG-k12",
    "Rerank-RAG",
    "Decomp-RAG",
    "TableStruct-RAG",
    "RAG-Pro",
    "RAG-Balanced",
    "RAG-Pro-v2",
    "RAG-OracleContext",
    "TrustUQA-LLM",
    "TrustUQA-OracleQuery",
]


def model_tag(model: str) -> str:
    import re
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model)


def load_predictions(raw_dir: Path, tag: str, method: str) -> Dict[str, Dict[str, Any]]:
    p = raw_dir / f"predictions_{tag}_{method}.jsonl"
    out: Dict[str, Dict[str, Any]] = {}
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["qid"]] = r
    return out


def mean_ci(vals: List[float]) -> Dict[str, Any]:
    m, lo, hi = bootstrap_ci(vals, n_boot=2000, seed=42)
    return {"mean": round(m, 4), "ci95": [round(lo, 4), round(hi, 4)], "n": len(vals)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:3b-instruct")
    ap.add_argument("--tag", default="")
    ap.add_argument("--results-dir", default=str(ROOT / "results"))
    ap.add_argument("--primary", action="store_true", help="also write the generic summary.md/json/figures")
    args = ap.parse_args()
    tag = args.tag or model_tag(args.model)
    results_dir = Path(args.results_dir)
    raw_dir = results_dir / "raw"
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_prefix = "" if args.primary else f"{tag}_"

    questions = json.loads((ROOT / "data" / "benchmark" / "questions.json").read_text(encoding="utf-8"))
    q_by_id = {q["id"]: q for q in questions}
    qids = [q["id"] for q in questions]
    answerable = [q for q in questions if q["answerable"]]
    unanswerable = [q for q in questions if not q["answerable"]]

    preds: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for m in METHOD_ORDER:
        preds[m] = load_predictions(raw_dir, tag, m)

    summary: Dict[str, Any] = {
        "model": args.model,
        "n_questions": len(questions),
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "methods": {},
        "retrieval": {},
        "paired_vs_trustuqa_llm": {},
    }

    # ------------------------------------------------------------------ per method
    for m in METHOD_ORDER:
        pm = preds[m]
        if not pm:
            continue
        correct = [1 if pm[qid]["correct"] else 0 for qid in qids]
        evals = {qid: evaluate_answer(q_by_id[qid], pm[qid]["prediction"]) for qid in qids}
        by_source = {}
        for src in ["table", "kg", "tkg"]:
            ids = [q["id"] for q in questions if q["source"] == src]
            by_source[src] = mean_ci([correct[qids.index(i)] for i in ids])
        by_category = {}
        for cat in sorted({q["category"] for q in questions}):
            ids = [q["id"] for q in questions if q["category"] == cat]
            vals = [correct[qids.index(i)] for i in ids]
            by_category[cat] = {"n": len(vals), "acc": round(float(np.mean(vals)), 4)}
        ans = [1 if pm[q["id"]]["correct"] else 0 for q in answerable]
        unans = [1 if pm[q["id"]]["correct"] else 0 for q in unanswerable]
        refusal_ans = sum(1 for q in answerable if is_refusal(pm[q["id"]]["prediction"]))
        refusal_unans = sum(1 for q in unanswerable if is_refusal(pm[q["id"]]["prediction"]))
        calls = [int(pm[qid].get("llm_calls", 0)) for qid in qids]
        ptoks = [int(pm[qid].get("prompt_tokens", 0)) for qid in qids]
        ctoks = [int(pm[qid].get("completion_tokens", 0)) for qid in qids]
        lats = [float(pm[qid].get("llm_latency", pm[qid].get("latency", 0.0)) or 0.0) for qid in qids]

        status_counts = Counter(pm[qid].get("status", "n/a") for qid in qids)
        query_success = None
        if m in ("TrustUQA-LLM", "TrustUQA-OracleQuery"):
            query_success = {
                "answerable_ok": int(sum(1 for q in answerable if pm[q["id"]].get("status") == "ok")),
                "answerable_total": len(answerable),
                "fallback_calls": int(status_counts.get("fallback", 0)),
                "empty_calls": int(status_counts.get("empty", 0)),
                "error_calls": int(status_counts.get("error", 0)),
                "refusal_calls": int(status_counts.get("refusal", 0)),
                "status_counts": dict(status_counts),
            }
        total_tokens = int(sum(ptoks) + sum(ctoks))
        total_latency = float(sum(lats))
        n_correct = int(sum(correct))
        entry: Dict[str, Any] = {
            "accuracy": mean_ci(correct),
            "accuracy_answerable": mean_ci(ans),
            "accuracy_unanswerable": mean_ci(unans),
            "false_answer_rate_on_unanswerable": round(1 - float(np.mean(unans)), 4),
            "refusal_rate_on_answerable": round(refusal_ans / len(answerable), 4),
            "refusal_rate_on_unanswerable": round(refusal_unans / len(unanswerable), 4),
            "by_source": by_source,
            "by_category": by_category,
            "llm_calls_total": int(sum(calls)),
            "llm_calls_per_question": round(float(np.mean(calls)), 3),
            "prompt_tokens_total": int(sum(ptoks)),
            "completion_tokens_total": int(sum(ctoks)),
            "total_tokens": total_tokens,
            "tokens_per_question": round(float(np.mean([a + b for a, b in zip(ptoks, ctoks)])), 1),
            "llm_latency_total": round(total_latency, 2),
            "latency_per_question": round(float(np.mean(lats)), 3),
            "correct_count": n_correct,
            "tokens_per_correct": round(total_tokens / n_correct, 1) if n_correct else None,
            "latency_per_correct": round(total_latency / n_correct, 3) if n_correct else None,
            "status_counts": dict(status_counts),
        }
        if query_success:
            entry["execution"] = query_success
        # evidence sufficiency for retrieval-based methods
        if m in ("BM25-RAG", "Dense-RAG", "Hybrid-RAG", "Iterative-RAG", "RAG-OracleContext"):
            suff = []
            acc_when_suff = []
            acc_when_unsuff = []
            for q in answerable:
                r = pm[q["id"]]
                gold = set(q["gold_evidence"])
                ret = set(r.get("retrieved_ids", []))
                s = gold.issubset(ret)
                suff.append(1 if s else 0)
                (acc_when_suff if s else acc_when_unsuff).append(1 if r["correct"] else 0)
            entry["evidence_complete_rate"] = mean_ci(suff)
            entry["accuracy_given_complete_evidence"] = mean_ci(acc_when_suff) if acc_when_suff else None
            entry["accuracy_given_incomplete_evidence"] = mean_ci(acc_when_unsuff) if acc_when_unsuff else None
            # unsupported correct: correct but gold evidence not retrieved
            unsupported = sum(1 for q in answerable if pm[q["id"]]["correct"] and
                              not set(q["gold_evidence"]).issubset(set(pm[q["id"]].get("retrieved_ids", []))))
            entry["correct_without_complete_evidence"] = int(unsupported)
            # top-5 context sufficiency too (for Iterative-RAG compare)
            suff5 = [1 if set(q["gold_evidence"]).issubset(set(pm[q["id"]].get("retrieved_ids", [])[:5])) else 0
                     for q in answerable]
            entry["evidence_complete_rate_top5"] = mean_ci(suff5)
        summary["methods"][m] = entry

    # ------------------------------------------------------------------ retrieval curves
    rank_path = raw_dir / f"retrieval_rankings_{tag}.jsonl"
    if rank_path.exists() and answerable:
        rankings = {}
        for line in rank_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rankings[r["qid"]] = r
        for rname in ["BM25", "Dense", "Hybrid"]:
            curve = {}
            for k in [1, 3, 5, 8]:
                vals = defaultdict(list)
                for q in answerable:
                    if q["id"] not in rankings:
                        continue
                    met = retrieval_metrics(rankings[q["id"]][rname], q["gold_evidence"], k)
                    for key, v in met.items():
                        if not (isinstance(v, float) and math.isnan(v)):
                            vals[key].append(v)
                curve[str(k)] = {key: round(float(np.mean(v)), 4) for key, v in vals.items()}
            summary["retrieval"][rname] = curve

    # ------------------------------------------------------------------ paired tests vs TrustUQA-LLM
    ref = preds.get("TrustUQA-LLM", {})
    if ref:
        ref_arr = [1 if ref[qid]["correct"] else 0 for qid in qids]
        for m in METHOD_ORDER:
            if m == "TrustUQA-LLM" or not preds.get(m):
                continue
            arr = [1 if preds[m][qid]["correct"] else 0 for qid in qids]
            diff, lo, hi = paired_bootstrap_diff(ref_arr, arr, n_boot=2000, seed=42)
            mc = mcnemar_exact(ref_arr, arr)
            summary["paired_vs_trustuqa_llm"][m] = {
                "accuracy_diff": round(diff, 4),
                "diff_ci95": [round(lo, 4), round(hi, 4)],
                "mcnemar_b": mc["b"],  # TrustUQA right, baseline wrong
                "mcnemar_c": mc["c"],  # TrustUQA wrong, baseline right
                "mcnemar_p": round(mc["p"], 6),
            }

    # ------------------------------------------------------------------ error samples
    error_samples: Dict[str, List[Dict[str, Any]]] = {}
    for m in METHOD_ORDER:
        pm = preds.get(m)
        if not pm:
            continue
        errs = []
        for q in questions:
            r = pm[q["id"]]
            if not r["correct"]:
                errs.append({
                    "qid": q["id"],
                    "source": q["source"],
                    "category": q["category"],
                    "question": q["question"],
                    "gold": q["gold_answer"],
                    "prediction": r["prediction"],
                    "status": r.get("status"),
                    "queries": r.get("queries"),
                    "retrieved_ids": r.get("retrieved_ids"),
                    "gold_evidence": q["gold_evidence"],
                    "extra_queries": r.get("extra_queries"),
                })
        error_samples[m] = errs
    summary["error_counts"] = {m: len(v) for m, v in error_samples.items()}

    summary["tag"] = tag
    (results_dir / f"summary_{tag}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (results_dir / f"error_samples_{tag}.json").write_text(json.dumps(error_samples, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.primary:
        (results_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        (results_dir / "error_samples.json").write_text(json.dumps(error_samples, ensure_ascii=False, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------ markdown summary
    lines: List[str] = []
    lines.append(f"# 结果汇总（model={args.model}）\n")
    lines.append("## 1. 总体结果\n")
    lines.append("| 方法 | 准确率 | 95% CI | 可回答题准确率 | 不可回答题正确率 | LLM 调用/题 | tokens/题 | LLM耗时/题(s) |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|")
    for m in METHOD_ORDER:
        if m not in summary["methods"]:
            continue
        e = summary["methods"][m]
        lines.append(
            f"| {m} | {e['accuracy']['mean']:.3f} | [{e['accuracy']['ci95'][0]:.3f}, {e['accuracy']['ci95'][1]:.3f}] | "
            f"{e['accuracy_answerable']['mean']:.3f} | {e['accuracy_unanswerable']['mean']:.3f} | "
            f"{e['llm_calls_per_question']:.2f} | {e['tokens_per_question']:.0f} | {e['latency_per_question']:.2f} |"
        )
    lines.append("\n## 1b. 时间 / tokens / 正确率 综合效率\n")
    lines.append("| 方法 | 准确率 | 每题 tokens | 每题 LLM 耗时(s) | 每正确题 tokens | 每正确题 LLM 耗时(s) | 总 tokens | LLM 总耗时(s) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for m in METHOD_ORDER:
        if m not in summary["methods"]:
            continue
        e = summary["methods"][m]
        tpc = f"{e['tokens_per_correct']:.0f}" if e.get("tokens_per_correct") is not None else "—"
        lpc = f"{e['latency_per_correct']:.2f}" if e.get("latency_per_correct") is not None else "—"
        lines.append(
            f"| {m} | {e['accuracy']['mean']:.3f} | {e['tokens_per_question']:.0f} | {e['latency_per_question']:.2f} | "
            f"{tpc} | {lpc} | {e['total_tokens']} | {e['llm_latency_total']:.1f} |"
        )
    lines.append("\n## 2. 分数据源准确率\n")
    lines.append("| 方法 | 表格 (27) | 知识图谱 (21) | 时序图谱 (17) |")
    lines.append("|---|---:|---:|---:|")
    for m in METHOD_ORDER:
        if m not in summary["methods"]:
            continue
        b = summary["methods"][m]["by_source"]
        lines.append(f"| {m} | {b['table']['mean']:.3f} | {b['kg']['mean']:.3f} | {b['tkg']['mean']:.3f} |")
    lines.append("\n## 3. 分题型准确率\n")
    cats = sorted({q["category"] for q in questions})
    lines.append("| 方法 | " + " | ".join(cats) + " |")
    lines.append("|---|" + "---:|" * len(cats))
    for m in METHOD_ORDER:
        if m not in summary["methods"]:
            continue
        bc = summary["methods"][m]["by_category"]
        lines.append("| " + m + " | " + " | ".join(f"{bc[c]['acc']:.2f}" for c in cats) + " |")
    lines.append("\n## 4. 检索质量（可回答题，gold evidence）\n")
    lines.append("| 检索器 | k | Recall@k | Complete@k | Precision@k | MRR | nDCG@k |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for rname in ["BM25", "Dense", "Hybrid"]:
        if rname not in summary["retrieval"]:
            continue
        for k in ["1", "3", "5", "8"]:
            c = summary["retrieval"][rname][k]
            lines.append(f"| {rname} | {k} | {c.get('recall', float('nan')):.3f} | {c.get('complete', float('nan')):.3f} | "
                         f"{c.get('precision', float('nan')):.3f} | {c.get('mrr', float('nan')):.3f} | {c.get('ndcg', float('nan')):.3f} |")
    lines.append("\n## 5. 配对比较（vs TrustUQA-LLM）\n")
    lines.append("| 方法 | 准确率差 | 配对 bootstrap 95% CI | McNemar b/c | p 值 |")
    lines.append("|---|---:|---|---|---:|")
    for m, v in summary["paired_vs_trustuqa_llm"].items():
        lines.append(f"| {m} | {v['accuracy_diff']:+.3f} | [{v['diff_ci95'][0]:+.3f}, {v['diff_ci95'][1]:+.3f}] | "
                     f"{v['mcnemar_b']}/{v['mcnemar_c']} | {v['mcnemar_p']:.4f} |")
    lines.append("\n## 6. 证据充分性 / 阅读差距\n")
    lines.append("| 方法 | 检索完整率 | 证据完整时准确率 | 证据不完整时准确率 | 正确但证据不完整题数 |")
    lines.append("|---|---:|---:|---:|---:|")
    for m in METHOD_ORDER:
        if m not in summary["methods"]:
            continue
        e = summary["methods"][m]
        if "evidence_complete_rate" not in e:
            continue
        a = e.get("accuracy_given_complete_evidence")
        b = e.get("accuracy_given_incomplete_evidence")
        lines.append(f"| {m} | {e['evidence_complete_rate']['mean']:.3f} | "
                     f"{(a['mean'] if a else float('nan')):.3f} | {(b['mean'] if b else float('nan')):.3f} | {e['correct_without_complete_evidence']} |")
    lines.append("\n## 7. TrustUQA 执行状态\n")
    for m in ["TrustUQA-LLM", "TrustUQA-OracleQuery"]:
        if m in summary["methods"] and "status_counts" in summary["methods"][m]:
            lines.append(f"- {m}: {summary['methods'][m]['status_counts']}；execution: {summary['methods'][m].get('execution')}")
    (results_dir / f"summary_{tag}.md").write_text("\n".join(lines), encoding="utf-8")
    if args.primary:
        (results_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    # ------------------------------------------------------------------ figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False

        methods_avail = [m for m in METHOD_ORDER if m in summary["methods"]]
        accs = [summary["methods"][m]["accuracy"]["mean"] for m in methods_avail]
        los = [summary["methods"][m]["accuracy"]["ci95"][0] for m in methods_avail]
        his = [summary["methods"][m]["accuracy"]["ci95"][1] for m in methods_avail]
        errs = [[a - l for a, l in zip(accs, los)], [h - a for a, h in zip(accs, his)]]
        fig, ax = plt.subplots(figsize=(9, 4.5))
        colors = ["#9aa5b1"] * len(methods_avail)
        for i, m in enumerate(methods_avail):
            if m == "TrustUQA-LLM":
                colors[i] = "#d1495b"
            elif m == "TrustUQA-OracleQuery":
                colors[i] = "#f4a261"
            elif m.startswith("RAG") or m.startswith("BM25") or m.startswith("Dense") or m.startswith("Hybrid") or m.startswith("Iter"):
                colors[i] = "#2a9d8f"
        bars = ax.bar(range(len(methods_avail)), accs, color=colors, yerr=errs, capsize=3)
        ax.set_xticks(range(len(methods_avail)))
        ax.set_xticklabels(methods_avail, rotation=25, ha="right", fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Accuracy")
        ax.set_title(f"Overall accuracy (n={len(questions)}, 95% bootstrap CI)")
        for i, v in enumerate(accs):
            ax.text(i, min(1.02, v + 0.03), f"{v:.2f}", ha="center", fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / f"{fig_prefix}fig_accuracy.png", dpi=160)
        plt.close(fig)

        # by source grouped bars
        srcs = ["table", "kg", "tkg"]
        x = np.arange(len(srcs))
        width = 0.8 / max(len(methods_avail), 1)
        fig, ax = plt.subplots(figsize=(10, 4.8))
        for i, m in enumerate(methods_avail):
            vals = [summary["methods"][m]["by_source"][s]["mean"] for s in srcs]
            ax.bar(x + (i - (len(methods_avail) - 1) / 2) * width, vals, width, label=m)
        ax.set_xticks(x)
        ax.set_xticklabels(["Table (n=27)", "KG (n=21)", "Temporal KG (n=17)"])
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Accuracy")
        ax.set_title("Accuracy by data source")
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(fig_dir / f"{fig_prefix}fig_by_source.png", dpi=160)
        plt.close(fig)

        # retrieval curve
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for rname, marker in [("BM25", "o"), ("Dense", "s"), ("Hybrid", "^")]:
            if rname not in summary["retrieval"]:
                continue
            ks = ["1", "3", "5", "8"]
            rec = [summary["retrieval"][rname][k]["recall"] for k in ks]
            comp = [summary["retrieval"][rname][k]["complete"] for k in ks]
            axes[0].plot([int(k) for k in ks], rec, marker=marker, label=rname)
            axes[1].plot([int(k) for k in ks], comp, marker=marker, label=rname)
        for ax, title in zip(axes, ["Evidence Recall@k", "Complete-Evidence@k"]):
            ax.set_xlabel("k")
            ax.set_ylim(0, 1.02)
            ax.set_title(title)
            ax.grid(alpha=0.3)
            ax.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / f"{fig_prefix}fig_retrieval_curves.png", dpi=160)
        plt.close(fig)

        # cost vs accuracy
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        for m in methods_avail:
            e = summary["methods"][m]
            ax.scatter(e["tokens_per_question"], e["accuracy"]["mean"], s=60)
            ax.annotate(m, (e["tokens_per_question"], e["accuracy"]["mean"]),
                        textcoords="offset points", xytext=(4, 4), fontsize=8)
        ax.set_xlabel("LLM tokens per question (prompt + completion)")
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0, 1.05)
        ax.set_title("Accuracy vs. token cost")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_dir / f"{fig_prefix}fig_cost_accuracy.png", dpi=160)
        plt.close(fig)
    except Exception as e:  # pragma: no cover
        print("figure generation failed:", repr(e))

    print((results_dir / f"summary_{tag}.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
