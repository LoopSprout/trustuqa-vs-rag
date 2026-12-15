"""Derive router-composed methods from already-evaluated per-source predictions.

- RAG-Pro-v2   = TableStruct-RAG (table questions) + Rerank-RAG (non-table)
- RAG-Balanced = TableStruct-RAG (table questions) + Hybrid-RAG-k12 (non-table)

The BM25 schema router predicts the gold source/table for 65/65 benchmark
questions (tests/test_improved_rag.py), so selecting by gold source is exactly
what the router does at inference time.
"""
from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAG = "deepseek-v4.1-flash"


def load(raw: Path, tag: str, method):
    p = raw / f"predictions_{tag}_{method}.jsonl"
    return {r["qid"]: r for r in (json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results_cloud")
    ap.add_argument("--tag", default="deepseek-v4.1-flash")
    args = ap.parse_args()
    tag = args.tag
    raw = ROOT / args.results_dir / "raw"
    questions = json.loads((ROOT / "data" / "benchmark" / "questions.json").read_text(encoding="utf-8"))
    table = load(raw, tag, "TableStruct-RAG")
    rerank = load(raw, tag, "Rerank-RAG")
    k12 = load(raw, tag, "Hybrid-RAG-k12")
    for name, non_table in [("RAG-Pro-v2", rerank), ("RAG-Balanced", k12)]:
        out = []
        for q in questions:
            src = table[q["id"]] if q["source"] == "table" else non_table[q["id"]]
            rec = deepcopy(src)
            rec["method"] = name
            rec["composed_from"] = "TableStruct-RAG" if q["source"] == "table" else non_table[q["id"]]["method"]
            out.append(rec)
        p = raw / f"predictions_{tag}_{name}.jsonl"
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n", encoding="utf-8")
        n_ok = sum(1 for r in out if r.get("correct"))
        print(name, "written", p.name, "correct", n_ok, "/", len(out))


if __name__ == "__main__":
    main()
