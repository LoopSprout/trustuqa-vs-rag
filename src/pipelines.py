"""Pipeline implementations for RAG-style baselines and TrustUQA."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from .rag import (
    Retriever,
    build_direct_messages,
    build_iter_rewrite_messages,
    build_rag_messages,
    parse_rewrite_queries,
)


def _usage(record: Dict[str, Any], r: Dict[str, Any], llm_calls: int = 1) -> None:
    record["llm_calls"] = record.get("llm_calls", 0) + llm_calls
    record["prompt_tokens"] = record.get("prompt_tokens", 0) + int(r.get("prompt_tokens", 0))
    record["completion_tokens"] = record.get("completion_tokens", 0) + int(r.get("completion_tokens", 0))
    record["llm_latency"] = record.get("llm_latency", 0.0) + float(r.get("latency", 0.0))


def rag_predict(
    client,
    retriever: Retriever,
    text_by_id: Dict[str, str],
    q: Dict[str, Any],
    method: str,
    k: int = 5,
) -> Dict[str, Any]:
    """BM25-RAG / Dense-RAG / Hybrid-RAG: retrieve top-k then let the LLM answer."""
    if method == "BM25-RAG":
        ranked = retriever.bm25_rank(q["question"], k=k)
    elif method == "Dense-RAG":
        ranked = retriever.dense_rank(q["question"], k=k)
    elif method == "Hybrid-RAG":
        ranked = retriever.hybrid_rank(q["question"], k=k)
    else:
        raise ValueError(method)
    ids = [uid for uid, _ in ranked]
    ctx = [text_by_id[uid] for uid in ids]
    messages = build_rag_messages(q["question"], ctx)
    r = client.chat(messages, max_tokens=64, purpose=f"rag_answer:{method}", meta={"qid": q["id"]})
    rec: Dict[str, Any] = {
        "qid": q["id"],
        "method": method,
        "prediction": r["text"].strip(),
        "retrieved_ids": ids,
        "retrieval_scores": {uid: round(s, 4) for uid, s in ranked},
    }
    _usage(rec, r)
    return rec


def iterative_rag_predict(
    client,
    retriever: Retriever,
    text_by_id: Dict[str, str],
    q: Dict[str, Any],
    k: int = 5,
    max_extra_queries: int = 2,
    max_context: int = 10,
) -> Dict[str, Any]:
    """Iterative-RAG: round-1 hybrid retrieval, LLM proposes follow-up keywords,
    round-2 retrieval, then the LLM answers from the merged context."""
    
    qid = q["id"]
    round1 = retriever.hybrid_rank(q["question"], k=k)
    ids = [uid for uid, _ in round1]
    ctx1 = [text_by_id[uid] for uid in ids]
    rw = client.chat(
        build_iter_rewrite_messages(q["question"], ctx1),
        max_tokens=64,
        purpose="rag_iter_rewrite",
        meta={"qid": qid},
    )
    extra_queries = parse_rewrite_queries(rw["text"])[:max_extra_queries]
    added: List[str] = []
    for eq in extra_queries:
        ranked = retriever.hybrid_rank(eq, k=k)
        for uid, _ in ranked:
            if uid not in ids and uid not in added:
                added.append(uid)
    all_ids = (ids + added)[:max_context]
    ctx_all = [text_by_id[uid] for uid in all_ids]
    r = client.chat(
        build_rag_messages(q["question"], ctx_all),
        max_tokens=64,
        purpose="rag_answer:Iterative-RAG",
        meta={"qid": qid},
    )
    rec: Dict[str, Any] = {
        "qid": qid,
        "method": "Iterative-RAG",
        "prediction": r["text"].strip(),
        "retrieved_ids": all_ids,
        "round1_ids": ids,
        "extra_queries": extra_queries,
        "rewrite_raw": rw["text"],
    }
    _usage(rec, rw)
    _usage(rec, r)
    return rec


def direct_llm_predict(client, q: Dict[str, Any]) -> Dict[str, Any]:
    messages = build_direct_messages(q["question"])
    r = client.chat(messages, max_tokens=64, purpose="llm_direct", meta={"qid": q["id"]})
    rec: Dict[str, Any] = {"qid": q["id"], "method": "LLM-Direct", "prediction": r["text"].strip(), "retrieved_ids": []}
    _usage(rec, r)
    return rec


def oracle_context_predict(
    client, text_by_id: Dict[str, str], q: Dict[str, Any]
) -> Dict[str, Any]:
    """Diagnostic ceiling: give the RAG reader the *gold* evidence units."""
    ctx = [text_by_id[uid] for uid in q.get("gold_evidence", [])]
    messages = build_rag_messages(q["question"], ctx)
    r = client.chat(messages, max_tokens=64, purpose="rag_answer:OracleContext", meta={"qid": q["id"]})
    rec: Dict[str, Any] = {
        "qid": q["id"],
        "method": "RAG-OracleContext",
        "prediction": r["text"].strip(),
        "retrieved_ids": list(q.get("gold_evidence", [])),
    }
    _usage(rec, r)
    return rec


def merge_usage(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """Used by the runner to merge TrustUQA agent output into a result record."""
    return {
        "llm_calls": int(a.get("llm_calls", 0)) + int(b.get("llm_calls", 0)),
        "prompt_tokens": int(a.get("prompt_tokens", 0)) + int(b.get("prompt_tokens", 0)),
        "completion_tokens": int(a.get("completion_tokens", 0)) + int(b.get("completion_tokens", 0)),
        "llm_latency": float(a.get("llm_latency", 0.0)) + float(b.get("latency", 0.0)),
    }
