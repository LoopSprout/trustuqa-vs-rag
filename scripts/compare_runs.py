"""Compare local (1.5B / 3B) and cloud runs on accuracy / time / tokens."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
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


def load_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(v, nd=2, pct=False):
    if v is None:
        return "—"
    if isinstance(v, (int, float)):
        return (f"{v * 100:.1f}%" if pct else f"{v:.{nd}f}")
    return str(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-dir", default=str(ROOT / "results"))
    ap.add_argument("--cloud-dir", default=str(ROOT / "results_cloud"))
    ap.add_argument("--cloud-tag", default="deepseek-v4.1-flash")
    args = ap.parse_args()
    local_dir = Path(args.local_dir)
    cloud_dir = Path(args.cloud_dir)
    summaries = {
        "1.5B": load_json(local_dir / "summary_qwen2.5_1.5b-instruct.json"),
        "3B": load_json(local_dir / "summary_qwen2.5_3b-instruct.json"),
        "Cloud": load_json(cloud_dir / f"summary_{args.cloud_tag}.json"),
    }
    cloud = summaries["Cloud"]
    if not cloud:
        print("cloud summary not found:", cloud_dir / f"summary_{args.cloud_tag}.json")
        return 1

    lines = []
    lines.append(f"# 跨模型 / 跨方案对比（cloud tag = {args.cloud_tag}）\n")

    # ---------------- accuracy across models
    lines.append("## 1. 三模型准确率对比（n=65）\n")
    lines.append("| 方法 | 1.5B 本地 | 3B 本地 | Cloud (deepseek-v4.1-flash) |")
    lines.append("|---|---:|---:|---:|")
    for m in METHOD_ORDER:
        row = [m]
        for key in ["1.5B", "3B", "Cloud"]:
            s = summaries[key]
            if s and m in s.get("methods", {}):
                row.append(fmt(s["methods"][m]["accuracy"]["mean"], pct=True))
            else:
                row.append("—")
        lines.append("| " + " | ".join(row) + " |")

    # ---------------- cloud efficiency
    lines.append("\n## 2. 云端模型下的综合评估（正确率 / 时间 / token）\n")
    lines.append("| 方法 | 准确率 | 95% CI | 可回答 | 不可回答 | 调用/题 | tokens/题 | LLM耗时/题(s) | 每正确题 tokens | 每正确题耗时(s) | 总 tokens | LLM总耗时(s) |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in METHOD_ORDER:
        if m not in cloud["methods"]:
            continue
        e = cloud["methods"][m]
        lines.append(
            f"| {m} | {e['accuracy']['mean']:.3f} | [{e['accuracy']['ci95'][0]:.3f}, {e['accuracy']['ci95'][1]:.3f}] | "
            f"{e['accuracy_answerable']['mean']:.3f} | {e['accuracy_unanswerable']['mean']:.3f} | "
            f"{e['llm_calls_per_question']:.2f} | {e['tokens_per_question']:.0f} | {e['latency_per_question']:.2f} | "
            f"{fmt(e.get('tokens_per_correct'), 0)} | {fmt(e.get('latency_per_correct'), 2)} | "
            f"{e['total_tokens']} | {e['llm_latency_total']:.1f} |"
        )

    # ---------------- cloud vs 3B deltas
    s3 = summaries["3B"]
    if s3:
        lines.append("\n## 3. Cloud 相对 3B 本地模型的变化\n")
        lines.append("| 方法 | Δ准确率(pp) | Cloud tokens/题 | 3B tokens/题 | Cloud 耗时/题(s) | 3B 耗时/题(s) |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for m in METHOD_ORDER:
            if m not in cloud["methods"] or m not in s3.get("methods", {}):
                continue
            c = cloud["methods"][m]
            l = s3["methods"][m]
            lines.append(
                f"| {m} | {(c['accuracy']['mean'] - l['accuracy']['mean']) * 100:+.1f} | "
                f"{c['tokens_per_question']:.0f} | {l['tokens_per_question']:.0f} | "
                f"{c['latency_per_question']:.2f} | {l['latency_per_question']:.2f} |"
            )

    # ---------------- per-source & categories & retrieval
    lines.append("\n## 4. 云端模型分数据源准确率\n")
    lines.append("| 方法 | 表格 (27) | 知识图谱 (21) | 时序图谱 (17) |")
    lines.append("|---|---:|---:|---:|")
    for m in METHOD_ORDER:
        if m not in cloud["methods"]:
            continue
        b = cloud["methods"][m]["by_source"]
        lines.append(f"| {m} | {b['table']['mean']:.3f} | {b['kg']['mean']:.3f} | {b['tkg']['mean']:.3f} |")

    lines.append("\n## 5. 云端模型分题型准确率\n")
    cats = sorted({c for m in cloud["methods"].values() for c in m.get("by_category", {})})
    lines.append("| 方法 | " + " | ".join(cats) + " |")
    lines.append("|---|" + "---:|" * len(cats))
    for m in METHOD_ORDER:
        if m not in cloud["methods"]:
            continue
        bc = cloud["methods"][m]["by_category"]
        lines.append("| " + m + " | " + " | ".join(f"{bc[c]['acc']:.2f}" if c in bc else "—" for c in cats) + " |")

    if cloud.get("retrieval"):
        lines.append("\n## 6. 检索质量（云端运行，bge-m3 本地 embedding）\n")
        lines.append("| 检索器 | k | Recall@k | Complete@k | Precision@k | MRR | nDCG@k |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for rname in ["BM25", "Dense", "Hybrid"]:
            if rname not in cloud["retrieval"]:
                continue
            for k in ["1", "3", "5", "8"]:
                c = cloud["retrieval"][rname][k]
                lines.append(f"| {rname} | {k} | {c.get('recall', 0):.3f} | {c.get('complete', 0):.3f} | "
                             f"{c.get('precision', 0):.3f} | {c.get('mrr', 0):.3f} | {c.get('ndcg', 0):.3f} |")

    lines.append("\n## 7. 证据充分性 / 阅读差距（云端模型）\n")
    lines.append("| 方法 | 检索完整率 | 证据完整时准确率 | 证据不完整时准确率 | 正确但证据不完整题数 |")
    lines.append("|---|---:|---:|---:|---:|")
    for m in METHOD_ORDER:
        e = cloud["methods"].get(m)
        if not e or "evidence_complete_rate" not in e:
            continue
        a = e.get("accuracy_given_complete_evidence")
        b = e.get("accuracy_given_incomplete_evidence")
        lines.append(f"| {m} | {e['evidence_complete_rate']['mean']:.3f} | "
                     f"{(a['mean'] if a else float('nan')):.3f} | {(b['mean'] if b else float('nan')):.3f} | "
                     f"{e['correct_without_complete_evidence']} |")

    if cloud.get("paired_vs_trustuqa_llm"):
        lines.append("\n## 8. 配对检验（云端，vs TrustUQA-LLM）\n")
        lines.append("| 方法 | 准确率差 | 配对 bootstrap 95% CI | McNemar b/c | p 值 |")
        lines.append("|---|---:|---|---|---:|")
        for m, v in cloud["paired_vs_trustuqa_llm"].items():
            lines.append(f"| {m} | {v['accuracy_diff']:+.3f} | [{v['diff_ci95'][0]:+.3f}, {v['diff_ci95'][1]:+.3f}] | "
                         f"{v['mcnemar_b']}/{v['mcnemar_c']} | {v['mcnemar_p']:.4f} |")

    out = cloud_dir / "compare_models.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", out)
    print("\n".join(lines[:70]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
