"""Export predictions into a RAGAS / DeepEval friendly JSONL format.

RAGAS SingleTurnSample fields used here:
    user_input, retrieved_contexts, response, reference, reference_contexts
DeepEval's LLMTestCase needs:
    input (= user_input), actual_output (= response), expected_output (= reference), retrieval_context (= retrieved_contexts)

This script does not call any external evaluation API; it only prepares the
data so that RAGAS / DeepEval / Promptfoo (or an LLM judge) can be run on top.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rag import build_corpus  # noqa: E402


def tag_of(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:3b-instruct")
    ap.add_argument("--results-dir", default=str(ROOT / "results"))
    ap.add_argument("--methods", default="BM25-RAG,Dense-RAG,Hybrid-RAG,Iterative-RAG,RAG-OracleContext,TrustUQA-LLM,LLM-Direct")
    args = ap.parse_args()
    tag = tag_of(args.model)
    raw_dir = Path(args.results_dir) / "raw"
    out_dir = Path(args.results_dir) / "ragas_inputs" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = json.loads((ROOT / "data" / "benchmark" / "questions.json").read_text(encoding="utf-8"))
    q_by_id = {q["id"]: q for q in questions}
    text_by_id = {u.id: u.text for u in build_corpus()}
    for method in [m.strip() for m in args.methods.split(",") if m.strip()]:
        p = raw_dir / f"predictions_{tag}_{method}.jsonl"
        if not p.exists():
            continue
        rows = []
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            q = q_by_id[r["qid"]]
            pred = r["prediction"]
            response = "、".join(map(str, pred)) if isinstance(pred, list) else str(pred)
            rows.append({
                "qid": r["qid"],
                "user_input": q["question"],
                "retrieved_contexts": [text_by_id[i] for i in r.get("retrieved_ids", []) if i in text_by_id],
                "response": response,
                "reference": "、".join(q["gold_answer"]),
                "reference_contexts": [text_by_id[i] for i in q["gold_evidence"] if i in text_by_id],
                "metadata": {"source": q["source"], "category": q["category"], "gold_type": q["gold_type"]},
            })
        out = out_dir / f"{method}.jsonl"
        out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows), encoding="utf-8")
        print(f"wrote {out} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
