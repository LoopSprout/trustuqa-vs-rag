"""Smoke test on a handful of questions across sources/types."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.llm_client import OllamaClient  # noqa: E402
from src.metrics import evaluate_answer  # noqa: E402
from src.pipelines import iterative_rag_predict, rag_predict  # noqa: E402
from src.rag import Retriever, build_corpus  # noqa: E402
from src.trustuqa_adapter import TrustUQAAdapter, get_relations  # noqa: E402
from src.trustuqa_agent import TrustUQAAgent  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:3b-instruct")
    ap.add_argument("--qids", default="tab_books_01,tab_books_04,tab_books_07,tab_books_09,kg_05,kg_11,tkg_01,tkg_09,tkg_16")
    ap.add_argument("--methods", default="TrustUQA-LLM,Hybrid-RAG,Iterative-RAG")
    args = ap.parse_args()
    qids = [x.strip() for x in args.qids.split(",") if x.strip()]
    methods = [x.strip() for x in args.methods.split(",")]
    questions = json.loads((ROOT / "data" / "benchmark" / "questions.json").read_text(encoding="utf-8"))
    qs = [q for q in questions if q["id"] in qids]

    client = OllamaClient(model=args.model, embed_model="bge-m3",
                          log_path=str(ROOT / "results" / "raw" / f"smoke_calls_{args.model.replace(':','_')}.jsonl"),
                          embed_cache_path=str(ROOT / "results" / "raw" / f"smoke_embed_bge-m3.json"))
    units = build_corpus()
    text_by_id = {u.id: u.text for u in units}
    retriever = Retriever(units)
    adapter = TrustUQAAdapter(ROOT / "vendor" / "trustuqa_core")
    cgs = {}
    for name in ["books", "employees", "movies"]:
        cgs[f"table:{name}"] = adapter.build_table_cg(ROOT / "data" / "sources" / "tables" / f"{name}.tsv")
    cgs["kg"] = adapter.build_kg_cg(ROOT / "data" / "sources" / "kg.txt")
    cgs["tkg"] = adapter.build_tkg_cg(ROOT / "data" / "sources" / "tkg.txt")
    agent = TrustUQAAgent(adapter, client, max_attempts=2)
    agent.prepare(ROOT / "data" / "sources" / "tables", get_relations(cgs["kg"]), get_relations(cgs["tkg"]))

    if any(m in methods for m in ["Hybrid-RAG", "Iterative-RAG"]):
        t0 = time.time(); retriever.prepare_dense(client); print(f"dense ready {time.time()-t0:.1f}s")

    for m in methods:
        print(f"\n########## {m} ##########", flush=True)
        for q in qs:
            t0 = time.time()
            if m == "TrustUQA-LLM":
                out = agent.answer(q, cgs, return_trace=True)
                pred = out["answer"]
                print(f"{q['id']} [{q['question']}] status={out['status']} pred={pred} gold={q['gold_answer']} "
                      f"calls={out['llm_calls']} attempts={out['attempts']} t={time.time()-t0:.1f}s")
                print("  queries:", out.get("queries"), "| target_type:", out.get("target_type"))
                if not evaluate_answer(q, pred)["correct"]:
                    for tr in out.get("trace", []):
                        print("  RAW:", tr["raw"].replace("\n", " | ")[:600])
            else:
                rec = iterative_rag_predict(client, retriever, text_by_id, q) if m == "Iterative-RAG" else rag_predict(client, retriever, text_by_id, q, m)
                ev = evaluate_answer(q, rec["prediction"])
                print(f"{q['id']} [{q['question']}] pred={rec['prediction']!r} gold={q['gold_answer']} ok={ev['correct']} "
                      f"retrieved={rec['retrieved_ids']} calls={rec['llm_calls']} t={time.time()-t0:.1f}s")
                if m == "Iterative-RAG":
                    print("  extra_queries:", rec.get("extra_queries"))


if __name__ == "__main__":
    main()
