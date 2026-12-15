"""Run the controlled comparison between TrustUQA and retrieval-based baselines.

Usage examples:
    python scripts/run_experiment.py --model qwen2.5:3b-instruct
    python scripts/run_experiment.py --methods Hybrid-RAG,TrustUQA-LLM --limit 10
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_gen import generate_all  # noqa: E402
from src.llm_client import OllamaClient  # noqa: E402
from src.metrics import evaluate_answer  # noqa: E402
from src.pipelines import (  # noqa: E402
    direct_llm_predict,
    iterative_rag_predict,
    merge_usage,
    oracle_context_predict,
    rag_predict,
)
from src.rag import Retriever, build_corpus  # noqa: E402
from src.trustuqa_adapter import TrustUQAAdapter, get_relations  # noqa: E402
from src.trustuqa_agent import TrustUQAAgent  # noqa: E402

DEFAULT_METHODS = [
    "BM25-RAG",
    "Dense-RAG",
    "Hybrid-RAG",
    "Iterative-RAG",
    "RAG-OracleContext",
    "LLM-Direct",
    "TrustUQA-OracleQuery",
    "TrustUQA-LLM",
]


def model_tag(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:3b-instruct")
    ap.add_argument("--embed-model", default="bge-m3")
    ap.add_argument("--base-url", default="http://127.0.0.1:11434")
    ap.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    ap.add_argument("--limit", type=int, default=0, help="only run first N questions (0 = all)")
    ap.add_argument("--qids", default="", help="comma-separated question ids to run (optional)")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--max-attempts", type=int, default=2)
    ap.add_argument("--results-dir", default=str(ROOT / "results"))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    tag = model_tag(args.model)
    results_dir = Path(args.results_dir)
    raw_dir = results_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ data
    if not (ROOT / "data" / "benchmark" / "questions.json").exists():
        generate_all(ROOT)
    questions = json.loads((ROOT / "data" / "benchmark" / "questions.json").read_text(encoding="utf-8"))
    if args.qids.strip():
        wanted = {x.strip() for x in args.qids.split(",") if x.strip()}
        questions = [q for q in questions if q["id"] in wanted]
    if args.limit > 0:
        questions = questions[: args.limit]

    units = build_corpus()
    text_by_id = {u.id: u.text for u in units}
    retriever = Retriever(units)

    adapter = TrustUQAAdapter(ROOT / "vendor" / "trustuqa_core")
    cgs: Dict[str, Any] = {}
    for name in ["books", "employees", "movies"]:
        cgs[f"table:{name}"] = adapter.build_table_cg(ROOT / "data" / "sources" / "tables" / f"{name}.tsv")
    cgs["kg"] = adapter.build_kg_cg(ROOT / "data" / "sources" / "kg.txt")
    cgs["tkg"] = adapter.build_tkg_cg(ROOT / "data" / "sources" / "tkg.txt")

    agent = TrustUQAAgent(adapter, client=None, max_attempts=args.max_attempts)  # type: ignore[arg-type]
    agent.prepare(
        ROOT / "data" / "sources" / "tables",
        kg_relations=get_relations(cgs["kg"]),
        tkg_relations=get_relations(cgs["tkg"]),
    )

    log_path = raw_dir / f"llm_calls_{tag}.jsonl"
    embed_tag = model_tag(args.embed_model)
    cache_path = raw_dir / f"embedding_cache_{embed_tag}.json"
    if args.overwrite and log_path.exists():
        log_path.unlink()
    client = OllamaClient(
        model=args.model, embed_model=args.embed_model, base_url=args.base_url,
        log_path=str(log_path), embed_cache_path=str(cache_path)
    )
    agent.client = client

    # dense embeddings (needed for Dense-RAG / Hybrid-RAG / Iterative-RAG / retrieval metrics)
    need_dense = any(m in methods for m in ["Dense-RAG", "Hybrid-RAG", "Iterative-RAG", "TrustUQA-OracleQuery"])
    if any(m in methods for m in ["Dense-RAG", "Hybrid-RAG", "Iterative-RAG"]):
        t0 = time.time()
        retriever.prepare_dense(client)
        print(f"[dense] corpus embeddings ready in {time.time() - t0:.1f}s", flush=True)

    # retrieval-only rankings @8 (for Recall@k / complete-evidence@k curves)
    rank_path = raw_dir / f"retrieval_rankings_{tag}.jsonl"
    if args.overwrite and rank_path.exists():
        rank_path.unlink()
    existing_rank = {r["qid"] for r in load_jsonl(rank_path)}
    if "Dense-RAG" in methods or "Hybrid-RAG" in methods:
        with open(rank_path, "a", encoding="utf-8") as fr:
            for q in questions:
                if q["id"] in existing_rank:
                    continue
                rec = {
                    "qid": q["id"],
                    "BM25": [uid for uid, _ in retriever.bm25_rank(q["question"], k=8)],
                    "Dense": [uid for uid, _ in retriever.dense_rank(q["question"], k=8)],
                    "Hybrid": [uid for uid, _ in retriever.hybrid_rank(q["question"], k=8)],
                }
                fr.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fr.flush()

    t_start = time.time()
    for method in methods:
        out_path = raw_dir / f"predictions_{tag}_{method}.jsonl"
        if args.overwrite and out_path.exists():
            out_path.unlink()
        done = {r["qid"] for r in load_jsonl(out_path)}
        print(f"\n=== method: {method} ({len(done)} already done) ===", flush=True)
        with open(out_path, "a", encoding="utf-8") as fout:
            for qi, q in enumerate(questions):
                if q["id"] in done:
                    continue
                t0 = time.time()
                if method in ("TrustUQA-OracleQuery", "TrustUQA-LLM") and not q["answerable"]:
                    if method == "TrustUQA-OracleQuery":
                        rec = {
                            "qid": q["id"], "method": method, "prediction": ["无法回答"],
                            "status": "unanswerable_oracle", "retrieved_ids": [], "llm_calls": 0,
                            "prompt_tokens": 0, "completion_tokens": 0, "llm_latency": 0.0,
                            "queries": [], "attempts": 0, "target_type": None,
                        }
                    else:
                        out = agent.answer(q, cgs)
                        rec = {
                            "qid": q["id"], "method": method, "prediction": out["answer"],
                            "status": out["status"], "retrieved_ids": [],
                            "queries": out.get("queries", []), "target_type": out.get("target_type"),
                            "attempts": out.get("attempts", 0),
                            "llm_calls": out.get("llm_calls", 0),
                            "prompt_tokens": out.get("prompt_tokens", 0),
                            "completion_tokens": out.get("completion_tokens", 0),
                            "llm_latency": out.get("latency", 0.0),
                        }
                elif method == "TrustUQA-OracleQuery":
                    cg_key = f"table:{q['source_id']}" if q["source"] == "table" else q["source"]
                    try:
                        res = adapter.execute(cgs[cg_key], q["gold_queries"], target_type=q["target_type"],
                                              question=q["question"])
                        rec = {
                            "qid": q["id"], "method": method, "prediction": res["answer"],
                            "status": "ok", "retrieved_ids": [], "llm_calls": 0, "prompt_tokens": 0,
                            "completion_tokens": 0, "llm_latency": 0.0,
                            "queries": q["gold_queries"], "target_type": q["target_type"], "attempts": 0,
                        }
                    except Exception as e:
                        rec = {
                            "qid": q["id"], "method": method, "prediction": ["无法回答"],
                            "status": f"error:{e!r}", "retrieved_ids": [], "llm_calls": 0,
                            "prompt_tokens": 0, "completion_tokens": 0, "llm_latency": 0.0,
                            "queries": q["gold_queries"], "target_type": q["target_type"], "attempts": 0,
                        }
                elif method == "TrustUQA-LLM":
                    out = agent.answer(q, cgs)
                    rec = {
                        "qid": q["id"], "method": method, "prediction": out["answer"],
                        "status": out["status"], "retrieved_ids": [],
                        "queries": out.get("queries", []), "target_type": out.get("target_type"),
                        "attempts": out.get("attempts", 0),
                        "llm_calls": out.get("llm_calls", 0),
                        "prompt_tokens": out.get("prompt_tokens", 0),
                        "completion_tokens": out.get("completion_tokens", 0),
                        "llm_latency": out.get("latency", 0.0),
                    }
                elif method == "LLM-Direct":
                    rec = direct_llm_predict(client, q)
                elif method == "RAG-OracleContext":
                    rec = oracle_context_predict(client, text_by_id, q)
                elif method == "Iterative-RAG":
                    rec = iterative_rag_predict(client, retriever, text_by_id, q, k=args.k)
                elif method in ("BM25-RAG", "Dense-RAG", "Hybrid-RAG"):
                    rec = rag_predict(client, retriever, text_by_id, q, method, k=args.k)
                else:
                    raise ValueError(f"unknown method {method}")
                ev = evaluate_answer(q, rec["prediction"])
                rec["correct"] = bool(ev["correct"])
                rec["f1"] = float(ev["f1"])
                rec["refusal"] = bool(ev["refusal"])
                rec["elapsed"] = round(time.time() - t0, 3)
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                print(
                    f"[{qi + 1}/{len(questions)}] {q['id']} pred={rec['prediction']} "
                    f"gold={q['gold_answer']} ok={rec['correct']} calls={rec.get('llm_calls')} "
                    f"t={rec['elapsed']}s", flush=True,
                )

    meta = {
        "model": args.model,
        "embed_model": args.embed_model,
        "methods": methods,
        "n_questions": len(questions),
        "limit": args.limit,
        "k": args.k,
        "max_attempts": args.max_attempts,
        "elapsed_sec": round(time.time() - t_start, 1),
        "client_stats": client.stats,
    }
    (raw_dir / f"run_meta_{tag}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nrun finished:", json.dumps(meta, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
