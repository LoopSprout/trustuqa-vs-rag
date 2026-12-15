"""Mainstream retrieval baselines: BM25, dense (Ollama embeddings), hybrid RRF,
iterative query-expansion RAG, and the LLM answer-generation prompts.

All methods share the same evidence corpus built from the raw synthetic sources
(one unit per table row / KG triple / temporal KG quintuple).
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .data_gen import KG_TRIPLES, TABLES, TKG_FACTS


# --------------------------------------------------------------------- corpus
@dataclass
class EvidenceUnit:
    id: str
    source: str  # table | kg | tkg
    text: str
    meta: Dict[str, Any] = field(default_factory=dict)


def _year_range_text(start: int, end: int) -> str:
    years = " ".join(str(y) for y in range(start, end + 1))
    return f"任期从 {start} 年到 {end} 年，涵盖年份 {years}"


def build_corpus() -> List[EvidenceUnit]:
    units: List[EvidenceUnit] = []
    table_titles = {"books": "书籍表", "employees": "员工表", "movies": "电影表"}
    for tname, t in TABLES.items():
        cols, rows = t["cols"], t["rows"]
        for i, row in enumerate(rows):
            fields = "；".join(f"{c}：{v}" for c, v in zip(cols, row))
            text = f"{table_titles[tname]} 第{i + 1}行：{fields}"
            units.append(EvidenceUnit(
                id=f"table:{tname}:row:{i + 1}", source="table", text=text,
                meta={"table": tname, "row": i + 1},
            ))
    for i, (h, r, t) in enumerate(KG_TRIPLES):
        units.append(EvidenceUnit(
            id=f"kg:t:{i}", source="kg",
            text=f"知识图谱事实：{h} 的“{r}”是 {t}",
            meta={"h": h, "r": r, "t": t},
        ))
    for i, (h, r, t, s, e) in enumerate(TKG_FACTS):
        units.append(EvidenceUnit(
            id=f"tkg:{i}", source="tkg",
            text=f"时序知识图谱事实：{h} 于 {s} 年至 {e} 年担任 {t}；{_year_range_text(s, e)}",
            meta={"h": h, "r": r, "t": t, "start": s, "end": e},
        ))
    return units


# --------------------------------------------------------------------- tokenizer
_ASCII_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize(text: str) -> List[str]:
    s = unicodedata.normalize("NFKC", str(text)).lower()
    tokens: List[str] = []
    for m in _ASCII_RE.finditer(s):
        tokens.append(m.group())
    for m in _CJK_RE.finditer(s):
        run = m.group()
        for i in range(len(run)):
            tokens.append(run[i])
            if i + 1 < len(run):
                tokens.append(run[i : i + 2])
    return tokens


# --------------------------------------------------------------------- BM25
class BM25:
    def __init__(self, docs: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(d) for d in docs]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.avgdl = sum(self.doc_len) / max(len(self.doc_len), 1)
        self.df: Counter = Counter()
        for toks in self.doc_tokens:
            for tok in set(toks):
                self.df[tok] += 1
        self.N = len(self.doc_tokens)
        self.tf = [Counter(t) for t in self.doc_tokens]

    def idf(self, term: str) -> float:
        n = self.df.get(term, 0)
        return math.log(1 + (self.N - n + 0.5) / (n + 0.5))

    def scores(self, query: str) -> np.ndarray:
        q_tokens = tokenize(query)
        out = np.zeros(self.N, dtype=float)
        for i in range(self.N):
            dl = self.doc_len[i]
            s = 0.0
            for term in q_tokens:
                f = self.tf[i].get(term, 0)
                if f == 0:
                    continue
                s += self.idf(term) * (f * (self.k1 + 1)) / (f + self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1e-9)))
            out[i] = s
        return out


# --------------------------------------------------------------------- retrievers
class Retriever:
    def __init__(self, units: List[EvidenceUnit]):
        self.units = units
        self.ids = [u.id for u in units]
        self.texts = [u.text for u in units]
        self.bm25 = BM25(self.texts)
        self._dense_vecs: Optional[np.ndarray] = None
        self.embedder = None

    # ---------------- sparse
    def bm25_rank(self, query: str, k: int = 8) -> List[Tuple[str, float]]:
        scores = self.bm25.scores(query)
        order = np.argsort(-scores, kind="stable")
        return [(self.ids[i], float(scores[i])) for i in order[:k]]

    # ---------------- dense
    def prepare_dense(self, client) -> None:
        if self._dense_vecs is not None:
            return
        vecs = np.asarray(client.embed(self.texts, purpose="corpus_embedding"), dtype=float)
        self._dense_vecs = _l2_normalize(vecs)
        self.embedder = client

    def dense_rank(self, query: str, k: int = 8) -> List[Tuple[str, float]]:
        if self._dense_vecs is None:
            raise RuntimeError("call prepare_dense(client) before dense_rank")
        qv = np.asarray(self.embedder.embed([query], purpose="query_embedding")[0], dtype=float)
        qv = _l2_normalize(qv.reshape(1, -1))[0]
        scores = self._dense_vecs @ qv
        order = np.argsort(-scores, kind="stable")
        return [(self.ids[i], float(scores[i])) for i in order[:k]]

    # ---------------- hybrid RRF
    def hybrid_rank(self, query: str, k: int = 8, pool: int = 20, c: int = 60) -> List[Tuple[str, float]]:
        b = self.bm25_rank(query, k=pool)
        d = self.dense_rank(query, k=pool)
        fused: Dict[str, float] = {}
        for rank, (uid, _) in enumerate(b, 1):
            fused[uid] = fused.get(uid, 0.0) + 1.0 / (c + rank)
        for rank, (uid, _) in enumerate(d, 1):
            fused[uid] = fused.get(uid, 0.0) + 1.0 / (c + rank)
        # deterministic tie-break by id
        order = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
        return order[:k]


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


# --------------------------------------------------------------------- prompts
RAG_ANSWER_SYSTEM = (
    "你是一个严谨的问答助手。你只能根据用户提供的资料回答问题；"
    "如果资料不足以确定答案，就只回答“无法回答”。"
    "只输出最终答案，不要解释，不要输出推理过程。"
    "如果有多个答案，用顿号“、”分隔；如果答案是数字，只写数字。"
)


def format_context(unit_texts: Sequence[str]) -> str:
    lines = []
    for i, t in enumerate(unit_texts, 1):
        lines.append(f"[{i}] {t}")
    return "\n".join(lines)


def build_rag_messages(question: str, context_texts: Sequence[str]) -> List[Dict[str, str]]:
    if context_texts:
        ctx = format_context(context_texts)
        user = (
            "请根据以下资料回答问题。\n\n"
            f"资料：\n{ctx}\n\n"
            f"问题：{question}\n"
            "答案："
        )
    else:
        user = (
            "没有任何可用资料。\n\n"
            f"问题：{question}\n"
            "如果无法回答，请回答“无法回答”。\n答案："
        )
    return [
        {"role": "system", "content": RAG_ANSWER_SYSTEM},
        {"role": "user", "content": user},
    ]


DIRECT_SYSTEM = (
    "你是一个知识问答助手。请直接回答用户的问题；如果不确定，就只回答“无法回答”。"
    "只输出最终答案，不要解释。如果有多个答案，用顿号“、”分隔；如果答案是数字，只写数字。"
)


def build_direct_messages(question: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": DIRECT_SYSTEM},
        {"role": "user", "content": f"问题：{question}\n答案："},
    ]


ITER_REWRITE_SYSTEM = (
    "你是一个检索助手。给定问题和已检索到的资料，判断资料是否足以回答。"
    "如果已经足够，只输出：足够。"
    "如果不足，请输出最多 2 行补充检索关键词，每行以“搜索：”开头，不要输出其他内容。"
)


def build_iter_rewrite_messages(question: str, context_texts: Sequence[str]) -> List[Dict[str, str]]:
    ctx = format_context(context_texts)
    user = (
        f"问题：{question}\n\n已检索资料：\n{ctx}\n\n"
        "请判断资料是否足够回答该问题；不足时给出最多 2 个补充检索关键词。"
    )
    return [
        {"role": "system", "content": ITER_REWRITE_SYSTEM},
        {"role": "user", "content": user},
    ]


def parse_rewrite_queries(text: str) -> List[str]:
    raw = unicodedata.normalize("NFKC", str(text))
    queries: List[str] = []
    # explicit "搜索：xxx" / "search: xxx" markers (may appear several times in one line)
    for m in re.finditer(r"(?:搜索|search)\s*[:：]\s*([^\n;；]+)", raw, flags=re.I):
        cand = m.group(1).strip().strip("`-• \"'")
        if cand:
            queries.append(cand)
    if not queries:
        for line in raw.splitlines():
            line = line.strip().strip("`-• ")
            if not line or line in ("足够", "足够。", "足够回答", "足够回答。"):
                continue
            if "不足" in line or "关键词" in line or line.startswith("如果"):
                continue
            if len(line) <= 50:
                queries.append(line)
    # dedupe, drop meta phrases
    out: List[str] = []
    for q in queries:
        q = re.sub(r"^(不足[^：:]*[:：]\s*)", "", q).strip()
        if not q or "不足" in q or "关键词" in q:
            continue
        if q not in out:
            out.append(q)
    return out[:2]
