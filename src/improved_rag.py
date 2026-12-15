"""Improved RAG baselines targeting the failure modes found in the cloud run.

Levers implemented (each as a separate method plus one combined "RAG-Pro"):

1. Hybrid-RAG-k12  : larger top-k (12 instead of 5)
2. Rerank-RAG      : hybrid top-20 candidate pool -> LLM listwise rerank -> answer
3. Decomp-RAG      : LLM query decomposition into <=3 sub-queries -> retrieve per
                     sub-query -> merged context -> answer
4. TableStruct-RAG : schema-based source/table router; for table questions put the
                     WHOLE table (all rows, Markdown structured) into the context;
                     non-table questions fall back to Hybrid-RAG (k=5)
5. RAG-Pro         : all levers combined (whole structured table for table
                     questions; for non-table: decomposition + larger candidate
                     pool per sub-query + LLM listwise rerank + answer)
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .data_gen import TABLES
from .rag import BM25, RAG_ANSWER_SYSTEM, Retriever, build_rag_messages

TABLE_TITLES = {"books": "书籍表", "employees": "员工表", "movies": "电影表"}


# --------------------------------------------------------------------------- router
class SourceRouter:
    """BM25 over schema/table/KG descriptors -> (source, table_name)."""

    def __init__(self, project_root: str | Path):
        root = Path(project_root)
        docs: Dict[str, str] = {}
        for name, title in TABLE_TITLES.items():
            cols = TABLES[name]["cols"]
            vals = [v for row in TABLES[name]["rows"] for v in row]
            docs[f"table:{name}"] = " ".join([title, *cols, *vals])
        kg_lines = (root / "data" / "sources" / "kg.txt").read_text(encoding="utf-8")
        tkg_lines = (root / "data" / "sources" / "tkg.txt").read_text(encoding="utf-8")
        docs["kg"] = "知识图谱 " + kg_lines.replace("\t", " ").replace("\n", " ")
        docs["tkg"] = "时序知识图谱 担任 任期 " + tkg_lines.replace("\t", " ").replace("\n", " ")
        self.keys = list(docs.keys())
        self._docs = docs
        self.bm25 = BM25([docs[k] for k in self.keys])

    def route(self, question: str) -> Tuple[str, Optional[str]]:
        scores = self.bm25.scores(question)
        best = self.keys[int(scores.argmax())]
        if best.startswith("table:"):
            return "table", best.split(":", 1)[1]
        return best, None


# --------------------------------------------------------------------------- structured table
def render_table_markdown(table_name: str) -> str:
    cols = TABLES[table_name]["cols"]
    rows = TABLES[table_name]["rows"]
    title = TABLE_TITLES.get(table_name, table_name)
    lines = [
        f"完整的{title}（共 {len(rows)} 行数据，包含所有行，请逐行核对）：",
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- prompts
RERANK_SYSTEM = (
    "你是一个检索重排助手。给定问题和一组候选资料（用 [1]、[2]… 编号），"
    "请选出与问题相关、最可能包含答案线索的资料，并按相关性从高到低排序，最多输出 8 个编号。"
    "只要资料提到了问题中的实体/主题或与问题直接相关，就应入选；不要因为资料看起来不完整就拒绝选择。"
    "只输出编号，用英文逗号分隔，例如：3, 7, 1。不要解释，不要输出其他内容。"
    "只有在所有候选资料都与问题完全无关时，才输出：无。"
)

DECOMP_SYSTEM = (
    "你是一个检索查询分解助手。请把用户问题拆成 1 到 3 个简短、可直接用于检索的子查询，"
    "每行一个，不要编号，不要解释。如果问题本身已经很直接，只输出原问题。"
    "只输出子查询文本本身。"
)


def build_rerank_messages(question: str, cand_texts: Sequence[str]) -> List[Dict[str, str]]:
    blocks = [f"[{i}] {t}" for i, t in enumerate(cand_texts, 1)]
    user = f"问题：{question}\n\n候选资料：\n" + "\n".join(blocks) + "\n\n请输出最相关的编号（最多 8 个，按重要性排序）；都不相关就输出：无。"
    return [
        {"role": "system", "content": RERANK_SYSTEM},
        {"role": "user", "content": user},
    ]


def parse_rerank_selection(text: str, n_candidates: int, max_m: int = 8) -> Tuple[List[int], str]:
    """Return (selected 1-based indices, status) where status in ok/none/fail."""
    t = str(text or "").strip()
    if not t:
        return [], "fail"
    if re.search(r"(^|\n)\s*无\s*[。.]?\s*($|\n)", t) or re.fullmatch(r"\s*无\s*[。.]?\s*", t):
        return [], "none"
    nums: List[int] = []
    for m in re.finditer(r"\d+", t):
        k = int(m.group())
        if 1 <= k <= n_candidates and k not in nums:
            nums.append(k)
    if not nums:
        if "无法" in t or "无" in t:
            return [], "none"
        return [], "fail"
    return nums[:max_m], "ok"


def build_decomp_messages(question: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": DECOMP_SYSTEM},
        {"role": "user", "content": f"问题：{question}\n请输出 1–3 个子查询（每行一个）："},
    ]


def parse_subqueries(text: str, original: str, max_n: int = 3) -> List[str]:
    out: List[str] = []
    meta_markers = ["不需要拆分", "无需拆分", "不用拆分", "问题本身", "子查询文本", "子查询本身", "以下是子查询", "子查询如下"]
    for line in str(text or "").splitlines():
        s = line.strip().strip("\"'`")
        s = re.sub(r"^(?:子查询\s*\d*\s*[:：]|[-*•]\s*|\d+[\.、\)]\s*)", "", s).strip()
        s = re.sub(r"^(?:问题是|问题为|问题)\s*[:：]\s*", "", s).strip()
        if not s or len(s) > 80:
            continue
        if s in ("子查询", "查询") or any(k in s for k in meta_markers):
            continue
        if s not in out:
            out.append(s)
    if not out:
        return [original]
    return out[:max_n]


# --------------------------------------------------------------------------- usage helper
def _add_usage(rec: Dict[str, Any], r: Dict[str, Any], llm_calls: int = 1) -> None:
    rec["llm_calls"] = rec.get("llm_calls", 0) + llm_calls
    rec["prompt_tokens"] = rec.get("prompt_tokens", 0) + int(r.get("prompt_tokens", 0))
    rec["completion_tokens"] = rec.get("completion_tokens", 0) + int(r.get("completion_tokens", 0))
    rec["llm_latency"] = rec.get("llm_latency", 0.0) + float(r.get("latency", 0.0))


def _finalize_answer(client, q: Dict[str, Any], ctx_texts: List[str], rec: Dict[str, Any], purpose: str) -> Dict[str, Any]:
    r = client.chat(build_rag_messages(q["question"], ctx_texts), max_tokens=64, purpose=purpose, meta={"qid": q["id"]})
    _add_usage(rec, r)
    rec["prediction"] = r["text"].strip()
    return rec


def _finalize_table_answer(client, q: Dict[str, Any], md: str, rec: Dict[str, Any], purpose: str) -> Dict[str, Any]:
    user = (
        "请根据下面这张完整的表格回答问题。表中包含全部数据行，请逐行核对；"
        "如果是筛选/计数/补集/平均/最大/最小类问题，请对全部行精确计算。"
        "若表中没有所需信息，请回答“无法回答”。只输出最终答案，不要解释；多个答案用顿号分隔，数字只写数字。\n\n"
        f"{md}\n\n问题：{q['question']}\n答案："
    )
    messages = [
        {"role": "system", "content": RAG_ANSWER_SYSTEM},
        {"role": "user", "content": user},
    ]
    r = client.chat(messages, max_tokens=64, purpose=purpose, meta={"qid": q["id"]})
    _add_usage(rec, r)
    rec["prediction"] = r["text"].strip()
    return rec


# --------------------------------------------------------------------------- methods
def hybrid_k12_predict(client, retriever: Retriever, text_by_id: Dict[str, str], q: Dict[str, Any]) -> Dict[str, Any]:
    from .pipelines import rag_predict
    rec = rag_predict(client, retriever, text_by_id, q, "Hybrid-RAG", k=12)
    rec["method"] = "Hybrid-RAG-k12"
    return rec


def rerank_rag_predict(
    client, retriever: Retriever, text_by_id: Dict[str, str], q: Dict[str, Any],
    pool_k: int = 20, top_m: int = 8,
) -> Dict[str, Any]:
    qid = q["id"]
    ranked = retriever.hybrid_rank(q["question"], k=pool_k)
    cand_ids = [uid for uid, _ in ranked]
    cand_texts = [text_by_id[uid] for uid in cand_ids]
    rec: Dict[str, Any] = {"qid": qid, "method": "Rerank-RAG", "prediction": "", "candidate_ids": cand_ids, "llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "llm_latency": 0.0}
    rr = client.chat(build_rerank_messages(q["question"], cand_texts), max_tokens=96, purpose="rag_rerank", meta={"qid": qid})
    _add_usage(rec, rr)
    rec["rerank_raw"] = rr["text"].strip()
    sel, status = parse_rerank_selection(rr["text"], len(cand_ids), max_m=top_m)
    rec["rerank_status"] = status
    if status in ("fail", "none"):
        # defensive fallback: a 3B reranker sometimes declines everything; keep top-m
        sel = list(range(1, min(top_m, len(cand_ids)) + 1))
        rec["rerank_status"] = f"fallback_{status}"
    selected_ids = [cand_ids[i - 1] for i in sel]
    rec["retrieved_ids"] = selected_ids
    ctx = [text_by_id[uid] for uid in selected_ids]
    return _finalize_answer(client, q, ctx, rec, "rag_answer:Rerank-RAG")


def decomp_rag_predict(
    client, retriever: Retriever, text_by_id: Dict[str, str], q: Dict[str, Any],
    sub_k: int = 5, max_context: int = 12,
) -> Dict[str, Any]:
    qid = q["id"]
    rec: Dict[str, Any] = {"qid": qid, "method": "Decomp-RAG", "prediction": "", "retrieved_ids": [], "llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "llm_latency": 0.0}
    dr = client.chat(build_decomp_messages(q["question"]), max_tokens=96, purpose="rag_decomp", meta={"qid": qid})
    _add_usage(rec, dr)
    rec["decomp_raw"] = dr["text"].strip()
    subs = parse_subqueries(dr["text"], q["question"], max_n=3)
    rec["sub_queries"] = subs
    ids: List[str] = []
    for sq in subs:
        for uid, _ in retriever.hybrid_rank(sq, k=sub_k):
            if uid not in ids:
                ids.append(uid)
            if len(ids) >= max_context:
                break
        if len(ids) >= max_context:
            break
    rec["retrieved_ids"] = ids
    ctx = [text_by_id[uid] for uid in ids]
    return _finalize_answer(client, q, ctx, rec, "rag_answer:Decomp-RAG")


def _whole_table_context(router: SourceRouter, question: str) -> Tuple[Optional[str], Optional[str]]:
    source, table_name = router.route(question)
    if source == "table" and table_name:
        return render_table_markdown(table_name), table_name
    return None, None


def table_struct_rag_predict(
    client, router: SourceRouter, retriever: Retriever, text_by_id: Dict[str, str], q: Dict[str, Any],
    fallback_k: int = 5,
) -> Dict[str, Any]:
    qid = q["id"]
    md, table_name = _whole_table_context(router, q["question"])
    rec: Dict[str, Any] = {"qid": qid, "method": "TableStruct-RAG", "prediction": "", "retrieved_ids": [], "llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "llm_latency": 0.0}
    if md is not None:
        rec["route"] = f"table:{table_name}"
        rec["retrieved_ids"] = [f"table:{table_name}:full"]
        return _finalize_table_answer(client, q, md, rec, "rag_answer:TableStruct-RAG")
    source, _ = router.route(q["question"])
    rec["route"] = source
    ranked = retriever.hybrid_rank(q["question"], k=fallback_k)
    ids = [uid for uid, _ in ranked]
    rec["retrieved_ids"] = ids
    ctx = [text_by_id[uid] for uid in ids]
    return _finalize_answer(client, q, ctx, rec, "rag_answer:TableStruct-RAG")


def rag_pro_predict(
    client, router: SourceRouter, retriever: Retriever, text_by_id: Dict[str, str], q: Dict[str, Any],
    sub_k: int = 8, max_pool: int = 20, top_m: int = 8,
) -> Dict[str, Any]:
    qid = q["id"]
    md, table_name = _whole_table_context(router, q["question"])
    rec: Dict[str, Any] = {"qid": qid, "method": "RAG-Pro", "prediction": "", "retrieved_ids": [], "llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "llm_latency": 0.0}
    if md is not None:
        rec["route"] = f"table:{table_name}"
        rec["retrieved_ids"] = [f"table:{table_name}:full"]
        return _finalize_table_answer(client, q, md, rec, "rag_answer:RAG-Pro")
    source, _ = router.route(q["question"])
    rec["route"] = source

    # 1) query decomposition
    dr = client.chat(build_decomp_messages(q["question"]), max_tokens=96, purpose="rag_decomp", meta={"qid": qid})
    _add_usage(rec, dr)
    rec["decomp_raw"] = dr["text"].strip()
    subs = parse_subqueries(dr["text"], q["question"], max_n=3)
    rec["sub_queries"] = subs

    # 2) larger-k retrieval per sub-query, merged candidate pool
    pool: List[str] = []
    for sq in subs:
        for uid, _ in retriever.hybrid_rank(sq, k=sub_k):
            if uid not in pool:
                pool.append(uid)
            if len(pool) >= max_pool:
                break
        if len(pool) >= max_pool:
            break
    rec["candidate_ids"] = pool
    cand_texts = [text_by_id[uid] for uid in pool]

    # 3) LLM listwise rerank
    rr = client.chat(build_rerank_messages(q["question"], cand_texts), max_tokens=96, purpose="rag_rerank", meta={"qid": qid})
    _add_usage(rec, rr)
    rec["rerank_raw"] = rr["text"].strip()
    sel, status = parse_rerank_selection(rr["text"], len(pool), max_m=top_m)
    rec["rerank_status"] = status
    if status in ("fail", "none"):
        sel = list(range(1, min(top_m, len(pool)) + 1))
        rec["rerank_status"] = f"fallback_{status}"
    selected_ids = [pool[i - 1] for i in sel]
    rec["retrieved_ids"] = selected_ids
    ctx = [text_by_id[uid] for uid in selected_ids]

    # 4) answer
    return _finalize_answer(client, q, ctx, rec, "rag_answer:RAG-Pro")
