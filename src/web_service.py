"""Backend service for the simple cloud-API web demo.

The web UI (web/index.html) talks to scripts/web_app.py, which delegates all
pipeline logic here.  This keeps the HTTP layer tiny and lets the same logic be
unit-tested without starting a server.
"""
from __future__ import annotations

import json
import re
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional

from .llm_client import OllamaClient  # noqa: F401  (type hint / fallback reference)
from .metrics import evaluate_answer
from .openai_compat_client import OpenAICompatClient, normalize_base_url
from .pipelines import (
    direct_llm_predict,
    iterative_rag_predict,
    oracle_context_predict,
    rag_predict,
)
from .improved_rag import (
    SourceRouter,
    decomp_rag_predict,
    hybrid_k12_predict,
    rag_pro_predict,
    rerank_rag_predict,
    table_struct_rag_predict,
)
from .rag import Retriever, build_corpus
from .trustuqa_adapter import TrustUQAAdapter, get_relations
from .trustuqa_agent import TrustUQAAgent

NEW_RAG_METHODS = ["Hybrid-RAG-k12", "Rerank-RAG", "Decomp-RAG", "TableStruct-RAG", "RAG-Pro"]
SUPPORTED_METHODS = [
    "TrustUQA-LLM",
    "TrustUQA-LLM-d1",
    "TrustUQA-LLM-d2",
    "TrustUQA-OracleQuery",
    "BM25-RAG",
    "Dense-RAG",
    "Hybrid-RAG",
    "Iterative-RAG",
    "RAG-OracleContext",
    "LLM-Direct",
    *NEW_RAG_METHODS,
]
DENSE_METHODS = {"Dense-RAG", "Hybrid-RAG", "Iterative-RAG", *NEW_RAG_METHODS}
RAG_METHODS = {"BM25-RAG", "Dense-RAG", "Hybrid-RAG", "Iterative-RAG", "RAG-OracleContext", "LLM-Direct", *NEW_RAG_METHODS}
SOURCE_LABELS = {"table": "表格", "kg": "知识图谱", "tkg": "时序知识图谱"}


class DemoService:
    def __init__(self, project_root: str | Path):
        self.root = Path(project_root)
        self.adapter = TrustUQAAdapter(self.root / "vendor" / "trustuqa_core")
        self.cgs: Dict[str, Any] = {}
        for name in ["books", "employees", "movies"]:
            self.cgs[f"table:{name}"] = self.adapter.build_table_cg(
                self.root / "data" / "sources" / "tables" / f"{name}.tsv"
            )
        self.cgs["kg"] = self.adapter.build_kg_cg(self.root / "data" / "sources" / "kg.txt")
        self.cgs["tkg"] = self.adapter.build_tkg_cg(self.root / "data" / "sources" / "tkg.txt")
        self.table_dir = self.root / "data" / "sources" / "tables"
        self.kg_relations = get_relations(self.cgs["kg"])
        self.tkg_relations = get_relations(self.cgs["tkg"])
        self.questions: List[Dict[str, Any]] = json.loads(
            (self.root / "data" / "benchmark" / "questions.json").read_text(encoding="utf-8")
        )
        self.q_by_id: Dict[str, Dict[str, Any]] = {q["id"]: q for q in self.questions}
        self.units = build_corpus()
        self.text_by_id = {u.id: u.text for u in self.units}

        self.embed_cache_lock = threading.Lock()
        cache_path = self.root / "results" / "raw" / "web_embed_cache.json"
        self.embed_cache_path = cache_path
        self.embed_cache: Dict[str, List[float]] = {}
        if cache_path.exists():
            try:
                self.embed_cache = json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception:
                self.embed_cache = {}
        self.router = SourceRouter(self.root)
        self.job_lock = threading.Lock()
        self.job: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------ public data
    def public_questions(self) -> List[Dict[str, Any]]:
        out = []
        for q in self.questions:
            out.append({
                "id": q["id"],
                "source": q["source"],
                "source_label": SOURCE_LABELS.get(q["source"], q["source"]),
                "source_id": q["source_id"],
                "category": q["category"],
                "question": q["question"],
                "answerable": q["answerable"],
            })
        return out

    # ------------------------------------------------------------------ client
    def _make_client(self, cfg: Dict[str, Any]) -> OpenAICompatClient:
        base_url = str(cfg.get("base_url") or "").strip()
        api_key = str(cfg.get("api_key") or "").strip()
        model = str(cfg.get("model") or "").strip()
        embed_model = str(cfg.get("embed_model") or "").strip() or None
        embed_base_url = str(cfg.get("embed_base_url") or "").strip() or None
        embed_api_key = str(cfg.get("embed_api_key") or "").strip() or None
        temperature = float(cfg.get("temperature", 0.0) or 0.0)
        if not base_url:
            raise ValueError("请填写 Base URL，例如 https://api.openai.com/v1")
        if not normalize_base_url(base_url):
            raise ValueError("Base URL 格式不正确")
        if not api_key:
            raise ValueError("请填写 API Key")
        if not model:
            raise ValueError("请填写对话模型名称，例如 gpt-4o-mini / deepseek-chat")
        log_path = self.root / "results" / "raw" / "web_api_calls.jsonl"
        return OpenAICompatClient(
            api_key=api_key,
            model=model,
            base_url=base_url,
            embed_model=embed_model,
            embed_base_url=embed_base_url,
            embed_api_key=embed_api_key,
            temperature=temperature,
            timeout=120,
            log_path=str(log_path),
            embed_cache=self.embed_cache,
            embed_cache_path=str(self.embed_cache_path),
            session_id=str(cfg.get("session_id") or "").strip() or None,
        )

    # ------------------------------------------------------------------ test
    def test_connection(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        try:
            client = self._make_client(payload)
            r = client.chat(
                [
                    {"role": "system", "content": "你是一个连接测试助手。"},
                    {"role": "user", "content": "请只回复四个字：连接成功"},
                ],
                max_tokens=16,
                temperature=0.0,
                purpose="web_connection_test",
            )
            out: Dict[str, Any] = {
                "ok": True,
                "reply": r["text"].strip(),
                "latency": round(r["latency"], 2),
                "prompt_tokens": r["prompt_tokens"],
                "completion_tokens": r["completion_tokens"],
                "model": client.model,
                "chat_url": client.chat_url,
                "embed_model": client.embed_model,
                "embed_url": client.embed_url,
            }
            if client.embed_model:
                try:
                    vec = client.embed(["连接测试"], purpose="web_connection_test")
                    out["embed_ok"] = True
                    out["embed_dim"] = len(vec[0]) if vec else 0
                except Exception as e:
                    out["embed_ok"] = False
                    out["embed_error"] = str(e)
            return out
        except Exception as e:
            return {"ok": False, "error": str(e)}

    # ------------------------------------------------------------------ question resolve
    @staticmethod
    def _resolve_question(payload: Dict[str, Any], q_by_id: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        qid = str(payload.get("question_id") or "").strip()
        if qid:
            if qid not in q_by_id:
                raise ValueError(f"未知题目 id：{qid}")
            q = deepcopy(q_by_id[qid])
            q["_benchmark"] = True
            return q
        text = str(payload.get("custom_question") or "").strip()
        if not text:
            raise ValueError("请选择一道基准题，或填写自定义问题")
        source = str(payload.get("custom_source") or "table").strip()
        if source not in ("table", "kg", "tkg"):
            raise ValueError("自定义问题的数据源必须是 table / kg / tkg")
        source_id = str(payload.get("custom_source_id") or "books").strip()
        if source == "table" and source_id not in ("books", "employees", "movies"):
            raise ValueError("表格题请选择 books / employees / movies")
        if source != "table":
            source_id = source
        return {
            "id": "custom",
            "source": source,
            "source_id": source_id,
            "category": "custom",
            "question": text,
            "answerable": None,
            "gold_answer": None,
            "gold_type": "custom",
            "gold_evidence": [],
            "gold_queries": [],
            "target_type": None,
            "numeric_tol": 0.0,
            "_benchmark": False,
        }

    # ------------------------------------------------------------------ run one method
    def _run_method(
        self,
        method: str,
        q: Dict[str, Any],
        client: OpenAICompatClient,
        retriever: Optional[Retriever],
        k: int,
        dense_error: Optional[str],
    ) -> Dict[str, Any]:
        t0 = time.time()
        try:
            base: Dict[str, Any] = {
                "method": method,
                "prediction": "",
                "prediction_items": [],
                "correct": None,
                "status": None,
                "error": None,
                "llm_calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "latency_sec": 0.0,
                "queries": [],
                "target_type": None,
                "attempts": 0,
                "raw": None,
                "retrieved": [],
                "extra_queries": [],
            }
            if method == "TrustUQA-LLM" or method.startswith("TrustUQA-LLM-d"):
                demo_count = None
                m = re.fullmatch(r"TrustUQA-LLM-d(\d+)", method)
                if m:
                    demo_count = int(m.group(1))
                agent = TrustUQAAgent(self.adapter, client, max_attempts=2, demo_count=demo_count)
                agent.prepare(self.table_dir, self.kg_relations, self.tkg_relations)
                out = agent.answer(q, self.cgs, return_trace=True)
                raw = out.get("trace", [{}])[-1].get("raw") if out.get("trace") else None
                base.update({
                    "prediction_items": list(out.get("answer") or []),
                    "prediction": "、".join(map(str, out.get("answer") or [])),
                    "status": out.get("status"),
                    "llm_calls": out.get("llm_calls", 0),
                    "prompt_tokens": out.get("prompt_tokens", 0),
                    "completion_tokens": out.get("completion_tokens", 0),
                    "queries": out.get("queries") or [],
                    "target_type": out.get("target_type"),
                    "attempts": out.get("attempts", 0),
                    "raw": (raw or "")[:1200],
                })
            elif method == "TrustUQA-OracleQuery":
                if not q.get("_benchmark"):
                    raise ValueError("TrustUQA-OracleQuery 仅适用于基准题目（需要 gold query）")
                if not q.get("answerable"):
                    base.update({"prediction": "无法回答", "prediction_items": ["无法回答"], "status": "unanswerable_oracle"})
                else:
                    cg_key = f"table:{q['source_id']}" if q["source"] == "table" else q["source"]
                    res = self.adapter.execute(
                        self.cgs[cg_key], q["gold_queries"], target_type=q.get("target_type"), question=q["question"]
                    )
                    base.update({
                        "prediction_items": list(res["answer"]),
                        "prediction": "、".join(map(str, res["answer"])),
                        "status": "ok",
                        "queries": q["gold_queries"],
                        "target_type": res.get("target_type"),
                    })
            elif method == "LLM-Direct":
                rec = direct_llm_predict(client, q)
                base.update({
                    "prediction": str(rec["prediction"]).strip(),
                    "prediction_items": [str(rec["prediction"]).strip()],
                    "llm_calls": rec.get("llm_calls", 1),
                    "prompt_tokens": rec.get("prompt_tokens", 0),
                    "completion_tokens": rec.get("completion_tokens", 0),
                })
            elif method == "RAG-OracleContext":
                if not q.get("_benchmark"):
                    raise ValueError("RAG-OracleContext 仅适用于基准题目（需要 gold evidence）")
                rec = oracle_context_predict(client, self.text_by_id, q)
                pred = str(rec.get("prediction", "")).strip()
                base.update({
                    "prediction": pred,
                    "prediction_items": [pred],
                    "llm_calls": rec.get("llm_calls", 1),
                    "prompt_tokens": rec.get("prompt_tokens", 0),
                    "completion_tokens": rec.get("completion_tokens", 0),
                    "retrieved": [
                        {"id": uid, "text": self.text_by_id.get(uid, "")}
                        for uid in rec.get("retrieved_ids", [])
                    ],
                })
            elif method in NEW_RAG_METHODS:
                rec = self._run_improved_rag(method, q, client, retriever, dense_error)
                pred = str(rec.get("prediction", "")).strip()
                base.update({
                    "prediction": pred,
                    "prediction_items": [pred],
                    "llm_calls": rec.get("llm_calls", 1),
                    "prompt_tokens": rec.get("prompt_tokens", 0),
                    "completion_tokens": rec.get("completion_tokens", 0),
                    "retrieved": [
                        {"id": uid, "text": self.text_by_id.get(uid, f"（完整表格：{uid}）")}
                        for uid in rec.get("retrieved_ids", [])
                    ],
                    "extra_queries": rec.get("sub_queries", []),
                    "route": rec.get("route"),
                    "rerank_status": rec.get("rerank_status"),
                })
            elif method in RAG_METHODS:
                if method in DENSE_METHODS:
                    if dense_error:
                        raise RuntimeError(dense_error)
                    if retriever is None:
                        retriever = Retriever(self.units)
                    if retriever._dense_vecs is None:
                        retriever.prepare_dense(client)
                if retriever is None:
                    retriever = Retriever(self.units)
                if method == "Iterative-RAG":
                    rec = iterative_rag_predict(client, retriever, self.text_by_id, q, k=k)
                else:
                    rec = rag_predict(client, retriever, self.text_by_id, q, method, k=k)
                pred = str(rec.get("prediction", "")).strip()
                base.update({
                    "prediction": pred,
                    "prediction_items": [pred],
                    "llm_calls": rec.get("llm_calls", 1),
                    "prompt_tokens": rec.get("prompt_tokens", 0),
                    "completion_tokens": rec.get("completion_tokens", 0),
                    "retrieved": [
                        {"id": uid, "text": self.text_by_id.get(uid, "")}
                        for uid in rec.get("retrieved_ids", [])
                    ],
                    "extra_queries": rec.get("extra_queries", []),
                })
            else:
                raise ValueError(f"不支持的方法：{method}")

            base["tokens"] = base["prompt_tokens"] + base["completion_tokens"]
            base["latency_sec"] = round(float(base["latency_sec"]) + time.time() - t0, 2)
            if q.get("_benchmark"):
                ev = evaluate_answer(q, base["prediction_items"] if base["prediction_items"] else base["prediction"])
                base["correct"] = bool(ev["correct"])
                base["f1"] = float(ev["f1"])
                base["refusal"] = bool(ev["refusal"])
            return base
        except Exception as e:
            return {
                "method": method,
                "prediction": "",
                "prediction_items": [],
                "correct": None,
                "error": str(e),
                "llm_calls": 0,
                "tokens": 0,
                "latency_sec": round(time.time() - t0, 2),
                "retrieved": [],
                "queries": [],
                "extra_queries": [],
            }

    def _run_improved_rag(
        self,
        method: str,
        q: Dict[str, Any],
        client: OpenAICompatClient,
        retriever: Optional[Retriever],
        dense_error: Optional[str],
    ) -> Dict[str, Any]:
        if retriever is None:
            retriever = Retriever(self.units)
        if method in ("TableStruct-RAG", "RAG-Pro"):
            src, _ = self.router.route(q["question"])
            if src == "table":
                if method == "TableStruct-RAG":
                    return table_struct_rag_predict(client, self.router, retriever, self.text_by_id, q)
                return rag_pro_predict(client, self.router, retriever, self.text_by_id, q)
        if retriever._dense_vecs is None:
            if dense_error:
                raise RuntimeError(dense_error)
            retriever.prepare_dense(client)
        if method == "Hybrid-RAG-k12":
            return hybrid_k12_predict(client, retriever, self.text_by_id, q)
        if method == "Rerank-RAG":
            return rerank_rag_predict(client, retriever, self.text_by_id, q)
        if method == "Decomp-RAG":
            return decomp_rag_predict(client, retriever, self.text_by_id, q)
        if method == "TableStruct-RAG":
            return table_struct_rag_predict(client, self.router, retriever, self.text_by_id, q)
        if method == "RAG-Pro":
            return rag_pro_predict(client, self.router, retriever, self.text_by_id, q)
        raise ValueError(f"不支持的方法：{method}")

    @staticmethod
    def _public_q(q: Dict[str, Any]) -> Dict[str, Any]:
        keys = [
            "id", "source", "source_id", "category", "question", "answerable",
            "gold_answer", "gold_type", "gold_queries", "target_type",
        ]
        out = {k: q.get(k) for k in keys if k in q}
        out["source_label"] = SOURCE_LABELS.get(q.get("source", ""), q.get("source", ""))
        ev = q.get("gold_evidence") or []
        out["gold_evidence_count"] = len(ev)
        return out

    # ------------------------------------------------------------------ single run
    def run_single(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        try:
            methods = [m for m in (payload.get("methods") or []) if m in SUPPORTED_METHODS]
            if not methods:
                raise ValueError("请至少选择一种方法")
            k = int(payload.get("k") or 5)
            q = self._resolve_question(payload, self.q_by_id)
            client = self._make_client(payload)

            need_retriever = any(m in RAG_METHODS for m in methods)
            need_dense = any(m in DENSE_METHODS for m in methods)
            retriever = Retriever(self.units) if need_retriever else None
            dense_error: Optional[str] = None
            if need_dense and retriever is not None:
                try:
                    with self.embed_cache_lock:
                        retriever.prepare_dense(client)
                except Exception as e:
                    dense_error = str(e)

            results = []
            for method in methods:
                res = self._run_method(method, q, client, retriever, k, dense_error)
                results.append(res)
            return {"ok": True, "question": self._public_q(q), "results": results}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    # ------------------------------------------------------------------ smoke eval
    def _select_smoke_questions(self, limit: int, source: str) -> List[Dict[str, Any]]:
        pool = [q for q in self.questions if source == "all" or q["source"] == source]
        if not pool:
            return []
        sources = ["table", "kg", "tkg"] if source == "all" else [source]
        # per source -> per category queues (round robin inside each source)
        queues: Dict[str, List[Dict[str, Any]]] = {}
        for s in sources:
            qs = [q for q in pool if q["source"] == s]
            cats: Dict[str, List[Dict[str, Any]]] = {}
            for q in qs:
                cats.setdefault(q["category"], []).append(q)
            order = list(cats.keys())
            rr: List[Dict[str, Any]] = []
            while any(cats[c] for c in order):
                for c in order:
                    if cats[c]:
                        rr.append(cats[c].pop(0))
            queues[s] = rr
        selected: List[Dict[str, Any]] = []
        while len(selected) < limit and any(queues[s] for s in sources):
            for s in sources:
                if queues[s] and len(selected) < limit:
                    selected.append(queues[s].pop(0))
        return selected

    def run_smoke_eval(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        try:
            methods = [m for m in (payload.get("methods") or []) if m in SUPPORTED_METHODS]
            if not methods:
                raise ValueError("请至少选择一种方法")
            limit = int(payload.get("limit") or 10)
            limit = max(1, min(25, limit))
            source = str(payload.get("source") or "all")
            if source not in ("all", "table", "kg", "tkg"):
                raise ValueError("数据源筛选参数不正确")
            k = int(payload.get("k") or 5)
            client = self._make_client(payload)
            qs = [deepcopy(q) for q in self._select_smoke_questions(limit, source)]
            for q in qs:
                q["_benchmark"] = True

            need_retriever = any(m in RAG_METHODS for m in methods)
            need_dense = any(m in DENSE_METHODS for m in methods)
            retriever = Retriever(self.units) if need_retriever else None
            dense_error: Optional[str] = None
            if need_dense and retriever is not None:
                try:
                    with self.embed_cache_lock:
                        retriever.prepare_dense(client)
                except Exception as e:
                    dense_error = str(e)

            t0 = time.time()
            rows = []
            agg: Dict[str, Dict[str, Any]] = {
                m: {
                    "method": m, "correct": 0, "total": 0,
                    "answerable_correct": 0, "answerable_total": 0,
                    "unanswerable_correct": 0, "unanswerable_total": 0,
                    "llm_calls": 0, "tokens": 0, "errors": 0,
                }
                for m in methods
            }
            for q in qs:
                per_method: Dict[str, Any] = {}
                for method in methods:
                    res = self._run_method(method, q, client, retriever, k, dense_error)
                    per_method[method] = {
                        "prediction": res.get("prediction", ""),
                        "correct": res.get("correct"),
                        "status": res.get("status"),
                        "error": res.get("error"),
                        "queries": res.get("queries", []) if method == "TrustUQA-LLM" else [],
                        "llm_calls": res.get("llm_calls", 0),
                        "tokens": res.get("tokens", 0),
                    }
                    a = agg[method]
                    a["total"] += 1
                    if res.get("error"):
                        a["errors"] += 1
                    if res.get("correct"):
                        a["correct"] += 1
                        if q["answerable"]:
                            a["answerable_correct"] += 1
                        else:
                            a["unanswerable_correct"] += 1
                    if not res.get("error"):
                        if q["answerable"]:
                            a["answerable_total"] += 1
                        else:
                            a["unanswerable_total"] += 1
                        a["llm_calls"] += int(res.get("llm_calls", 0) or 0)
                        a["tokens"] += int(res.get("tokens", 0) or 0)
                rows.append({
                    "qid": q["id"],
                    "question": q["question"],
                    "source": q["source"],
                    "source_label": SOURCE_LABELS.get(q["source"], q["source"]),
                    "category": q["category"],
                    "answerable": q["answerable"],
                    "gold_answer": q["gold_answer"],
                    "results": per_method,
                })

            summary = []
            for m in methods:
                a = agg[m]
                n_ok = a["total"] - a["errors"]
                summary.append({
                    "method": m,
                    "correct": a["correct"],
                    "total": a["total"],
                    "accuracy": round(a["correct"] / a["total"], 4) if a["total"] else 0.0,
                    "answerable_correct": a["answerable_correct"],
                    "answerable_total": a["answerable_total"],
                    "unanswerable_correct": a["unanswerable_correct"],
                    "unanswerable_total": a["unanswerable_total"],
                    "avg_llm_calls": round(a["llm_calls"] / n_ok, 2) if n_ok else 0.0,
                    "avg_tokens": round(a["tokens"] / n_ok, 1) if n_ok else 0.0,
                    "errors": a["errors"],
                })
            return {
                "ok": True,
                "n_questions": len(qs),
                "elapsed_sec": round(time.time() - t0, 1),
                "dense_error": dense_error,
                "summary": summary,
                "rows": rows,
            }
        except Exception as e:
            return {"ok": False, "error": str(e)}

    # ------------------------------------------------------------------ full 65-question job
    def start_full_eval(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        try:
            methods = [m for m in (payload.get("methods") or []) if m in SUPPORTED_METHODS]
            if not methods:
                raise ValueError("请至少勾选一种方法")
            with self.job_lock:
                if self.job and self.job.get("status") == "running":
                    return {"ok": False, "error": "已有一个完整评测正在运行，请等待完成"}
                self._make_client(payload)  # validate config now (raises ValueError with message)
                job_id = uuid.uuid4().hex[:8]
                job: Dict[str, Any] = {
                    "job_id": job_id,
                    "status": "running",
                    "methods": methods,
                    "n_questions": len(self.questions),
                    "total": len(self.questions) * len(methods),
                    "completed": 0,
                    "current": "",
                    "started_at": time.time(),
                    "errors": [],
                }
                self.job = job
            t = threading.Thread(target=self._run_full_job, args=(job_id, payload, methods), daemon=True)
            t.start()
            return {"ok": True, "job_id": job_id, "total": job["total"], "methods": methods}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def job_status(self) -> Dict[str, Any]:
        with self.job_lock:
            if not self.job:
                return {"ok": True, "status": "idle"}
            j = deepcopy(self.job)
        j["ok"] = True
        if "started_at" in j:
            end = j.get("finished_at") or time.time()
            j["elapsed_sec"] = round(end - j["started_at"], 1)
        return j

    def _run_full_job(self, job_id: str, payload: Dict[str, Any], methods: List[str]) -> None:
        results_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(payload.get("results_dir_name") or "results_cloud"))
        results_dir = self.root / results_name
        raw_dir = results_dir / "raw"
        t_start = time.time()

        def update(**kw):
            with self.job_lock:
                if self.job and self.job.get("job_id") == job_id:
                    self.job.update(kw)

        try:
            client = self._make_client(payload)
            tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", client.model)
            shutil.rmtree(raw_dir, ignore_errors=True)
            raw_dir.mkdir(parents=True, exist_ok=True)
            k = 5
            questions = self.questions

            retriever = Retriever(self.units)
            dense_error: Optional[str] = None
            try:
                with self.embed_cache_lock:
                    retriever.prepare_dense(client)
            except Exception as e:
                dense_error = str(e)

            def task(q: Dict[str, Any], method: str) -> Dict[str, Any]:
                t0 = time.time()
                try:
                    base = {
                        "qid": q["id"], "method": method, "prediction": "", "status": None,
                        "error": None, "retrieved_ids": [], "queries": [], "target_type": None,
                        "attempts": 0, "llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                        "llm_latency": 0.0,
                    }
                    if method == "TrustUQA-OracleQuery":
                        if not q["answerable"]:
                            base.update({"prediction": ["无法回答"], "status": "unanswerable_oracle"})
                        else:
                            cg_key = f"table:{q['source_id']}" if q["source"] == "table" else q["source"]
                            res = self.adapter.execute(
                                self.cgs[cg_key], q["gold_queries"],
                                target_type=q.get("target_type"), question=q["question"],
                            )
                            base.update({
                                "prediction": res["answer"], "status": "ok",
                                "queries": q["gold_queries"], "target_type": q.get("target_type"),
                            })
                    elif method == "TrustUQA-LLM" or method.startswith("TrustUQA-LLM-d"):
                        demo_count = None
                        m = re.fullmatch(r"TrustUQA-LLM-d(\d+)", method)
                        if m:
                            demo_count = int(m.group(1))
                        agent = TrustUQAAgent(self.adapter, client, max_attempts=2, demo_count=demo_count)
                        agent.prepare(self.table_dir, self.kg_relations, self.tkg_relations)
                        out = agent.answer(q, self.cgs)
                        base.update({
                            "prediction": out.get("answer") or ["无法回答"],
                            "status": out.get("status"),
                            "queries": out.get("queries") or [],
                            "target_type": out.get("target_type"),
                            "attempts": out.get("attempts", 0),
                            "llm_calls": out.get("llm_calls", 0),
                            "prompt_tokens": out.get("prompt_tokens", 0),
                            "completion_tokens": out.get("completion_tokens", 0),
                            "llm_latency": out.get("latency", 0.0),
                        })
                    elif method == "LLM-Direct":
                        rec = direct_llm_predict(client, q)
                        base.update({
                            "prediction": rec["prediction"], "llm_calls": rec.get("llm_calls", 1),
                            "prompt_tokens": rec.get("prompt_tokens", 0),
                            "completion_tokens": rec.get("completion_tokens", 0),
                            "llm_latency": rec.get("llm_latency", 0.0),
                        })
                    elif method == "RAG-OracleContext":
                        rec = oracle_context_predict(client, self.text_by_id, q)
                        base.update({
                            "prediction": rec["prediction"], "retrieved_ids": rec.get("retrieved_ids", []),
                            "llm_calls": rec.get("llm_calls", 1),
                            "prompt_tokens": rec.get("prompt_tokens", 0),
                            "completion_tokens": rec.get("completion_tokens", 0),
                            "llm_latency": rec.get("llm_latency", 0.0),
                        })
                    elif method == "Iterative-RAG":
                        if dense_error:
                            raise RuntimeError(dense_error)
                        rec = iterative_rag_predict(client, retriever, self.text_by_id, q, k=k)
                        base.update({
                            "prediction": rec["prediction"], "retrieved_ids": rec.get("retrieved_ids", []),
                            "llm_calls": rec.get("llm_calls", 0),
                            "prompt_tokens": rec.get("prompt_tokens", 0),
                            "completion_tokens": rec.get("completion_tokens", 0),
                            "llm_latency": rec.get("llm_latency", 0.0),
                        })
                    elif method in NEW_RAG_METHODS:
                        rec = self._run_improved_rag(method, q, client, retriever, dense_error)
                        base.update({
                            "prediction": rec["prediction"], "retrieved_ids": rec.get("retrieved_ids", []),
                            "llm_calls": rec.get("llm_calls", 0),
                            "prompt_tokens": rec.get("prompt_tokens", 0),
                            "completion_tokens": rec.get("completion_tokens", 0),
                            "llm_latency": rec.get("llm_latency", 0.0),
                            "sub_queries": rec.get("sub_queries"),
                            "rerank_status": rec.get("rerank_status"),
                            "route": rec.get("route"),
                        })
                    elif method in ("BM25-RAG", "Dense-RAG", "Hybrid-RAG"):
                        if method in DENSE_METHODS and dense_error:
                            raise RuntimeError(dense_error)
                        rec = rag_predict(client, retriever, self.text_by_id, q, method, k=k)
                        base.update({
                            "prediction": rec["prediction"], "retrieved_ids": rec.get("retrieved_ids", []),
                            "llm_calls": rec.get("llm_calls", 0),
                            "prompt_tokens": rec.get("prompt_tokens", 0),
                            "completion_tokens": rec.get("completion_tokens", 0),
                            "llm_latency": rec.get("llm_latency", 0.0),
                        })
                    else:
                        raise ValueError(f"不支持的方法：{method}")
                    ev = evaluate_answer(q, base["prediction"])
                    base.update({
                        "correct": bool(ev["correct"]), "f1": float(ev["f1"]),
                        "refusal": bool(ev["refusal"]), "elapsed": round(time.time() - t0, 3),
                    })
                    return base
                except Exception as e:
                    return {
                        "qid": q["id"], "method": method, "prediction": "", "status": "error",
                        "error": str(e), "retrieved_ids": [], "queries": [], "target_type": None,
                        "attempts": 0, "llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                        "llm_latency": 0.0, "correct": False, "f1": 0.0, "refusal": False,
                        "elapsed": round(time.time() - t0, 3),
                    }

            max_workers = 3
            with ThreadPoolExecutor(max_workers=max_workers) as ex:
                for method in methods:
                    update(current=method)
                    futs = {ex.submit(task, q, method): i for i, q in enumerate(questions)}
                    recs: Dict[int, Dict[str, Any]] = {}
                    for fut in as_completed(futs):
                        idx = futs[fut]
                        try:
                            rec = fut.result()
                        except Exception as e:  # pragma: no cover - defensive
                            q = questions[idx]
                            rec = {
                                "qid": q["id"], "method": method, "prediction": "", "status": "error",
                                "error": str(e), "retrieved_ids": [], "queries": [], "target_type": None,
                                "attempts": 0, "llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                                "llm_latency": 0.0, "correct": False, "f1": 0.0, "refusal": False, "elapsed": 0.0,
                            }
                        recs[idx] = rec
                        if rec.get("error"):
                            with self.job_lock:
                                if self.job and self.job.get("job_id") == job_id:
                                    if len(self.job["errors"]) < 30:
                                        self.job["errors"].append({"qid": rec["qid"], "method": method, "error": rec["error"]})
                        with self.job_lock:
                            if self.job and self.job.get("job_id") == job_id:
                                self.job["completed"] = int(self.job["completed"]) + 1
                    out_path = raw_dir / f"predictions_{tag}_{method}.jsonl"
                    with open(out_path, "w", encoding="utf-8") as f:
                        for i in range(len(questions)):
                            f.write(json.dumps(recs[i], ensure_ascii=False) + "\n")

            # retrieval-only rankings @8 (for Recall@k / Complete@k curves)
            rank_path = raw_dir / f"retrieval_rankings_{tag}.jsonl"
            with open(rank_path, "w", encoding="utf-8") as fr:
                for q in questions:
                    rec = {
                        "qid": q["id"],
                        "BM25": [uid for uid, _ in retriever.bm25_rank(q["question"], k=8)],
                    }
                    if dense_error is None:
                        rec["Dense"] = [uid for uid, _ in retriever.dense_rank(q["question"], k=8)]
                        rec["Hybrid"] = [uid for uid, _ in retriever.hybrid_rank(q["question"], k=8)]
                    fr.write(json.dumps(rec, ensure_ascii=False) + "\n")

            meta = {
                "model": client.model,
                "embed_model": client.embed_model,
                "embed_base_url": client.embed_base_url,
                "methods": methods,
                "n_questions": len(questions),
                "k": k,
                "max_attempts": 2,
                "max_workers": max_workers,
                "tag": tag,
                "elapsed_sec": round(time.time() - t_start, 1),
                "dense_error": dense_error,
                "client_stats": client.stats,
            }
            (raw_dir / f"run_meta_{tag}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            update(
                status="done", finished_at=time.time(), current="",
                tag=tag, results_dir=str(results_dir),
                summary_cmd=f"python scripts/analyze_results.py --model {client.model} --results-dir {results_name} --tag {tag}",
            )
        except Exception as e:
            update(status="failed", finished_at=time.time(), error=str(e))
