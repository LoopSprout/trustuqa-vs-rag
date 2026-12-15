"""OpenAI-compatible cloud API client (chat + embeddings).

Works with OpenAI and any OpenAI-compatible provider (DeepSeek, Qwen/DashScope
compatible mode, Moonshot, Zhipu, SiliconFlow, local vLLM, Ollama's /v1, ...).
Implements the same ``chat`` / ``embed`` interface as ``OllamaClient`` so the
TrustUQA agent, RAG pipelines and the web demo can use it without changes.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import requests


def normalize_base_url(base_url: str) -> str:
    u = (base_url or "").strip().rstrip("/")
    for suffix in ("/chat/completions", "/completions"):
        if u.endswith(suffix):
            u = u[: -len(suffix)]
            break
    return u


def _extract_error(resp: requests.Response) -> str:
    try:
        data = resp.json()
        err = data.get("error")
        if isinstance(err, dict):
            return str(err.get("message") or err)
        if err:
            return str(err)
        return json.dumps(data, ensure_ascii=False)[:300]
    except Exception:
        return (resp.text or "")[:300]


class OpenAICompatClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        embed_model: Optional[str] = None,
        embed_base_url: Optional[str] = None,
        embed_api_key: Optional[str] = None,
        temperature: float = 0.0,
        timeout: int = 120,
        log_path: Optional[str] = None,
        embed_cache: Optional[Dict[str, List[float]]] = None,
        embed_cache_path: Optional[str] = None,
        session_id: Optional[str] = None,
        user_agent: Optional[str] = None,
        extra_completion_tokens: int = 1024,
    ) -> None:
        if not api_key:
            raise ValueError("缺少 API Key")
        if not model:
            raise ValueError("缺少对话模型名称")
        if not normalize_base_url(base_url):
            raise ValueError("缺少 Base URL")
        self.api_key = api_key
        self.model = model
        self.embed_model = (embed_model or "").strip() or None
        self.base_url = normalize_base_url(base_url)
        self.chat_url = self.base_url + "/chat/completions"
        # Embeddings may use a *different* OpenAI-compatible endpoint (e.g. chat
        # on a cloud provider + local Ollama bge-m3).  Empty values fall back to
        # the chat base URL / API key.
        self.embed_base_url = normalize_base_url(embed_base_url) if (embed_base_url or "").strip() else self.base_url
        self.embed_api_key = (embed_api_key or "").strip() or api_key
        self.embed_url = self.embed_base_url + "/embeddings"
        self.session_id = (session_id or "").strip() or uuid.uuid4().hex
        self.user_agent = (user_agent or "trustuqa-vs-rag-web/1.0").strip()
        host = (urlparse(self.base_url).hostname or "").lower()
        # OpenCode Go requires a stable x-opencode-session header for chat
        # requests (see https://opencode.ai/docs/console/go/#where-can-i-use-it).
        self.is_opencode_go = host.endswith("opencode.ai") and "/inference/" in self.base_url
        embed_host = (urlparse(self.embed_base_url).hostname or "").lower()
        self.embed_is_opencode_go = embed_host.endswith("opencode.ai") and "/inference/" in self.embed_base_url
        # Reasoning models (e.g. deepseek-v4.1-flash, kimi-k3, GLM-5.x, Qwen3.8)
        # spend part of max_tokens on hidden reasoning tokens before writing the
        # answer.  A generous completion budget avoids empty content; if the
        # model *still* returns empty content with finish_reason=length, chat()
        # retries with a doubled budget.
        self.extra_completion_tokens = max(0, int(extra_completion_tokens))
        self.temperature = temperature
        self.timeout = timeout
        self.log_path = Path(log_path) if log_path else None
        self.embed_cache_path = Path(embed_cache_path) if embed_cache_path else None
        self._embed_cache: Dict[str, List[float]] = embed_cache if embed_cache is not None else {}
        self._embed_lock = threading.Lock()
        self.stats = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "latency": 0.0}
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if embed_cache is None and self.embed_cache_path and self.embed_cache_path.exists():
            try:
                self._embed_cache = json.loads(self.embed_cache_path.read_text(encoding="utf-8"))
            except Exception:
                self._embed_cache = {}

    # ------------------------------------------------------------------ helpers
    def _headers(self, with_session: bool = True) -> Dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": self.user_agent,
        }
        if self.is_opencode_go and with_session:
            headers["x-opencode-session"] = self.session_id
        return headers

    def _embed_headers(self, with_session: bool = False) -> Dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.embed_api_key}",
            "Content-Type": "application/json",
            "User-Agent": self.user_agent,
        }
        if self.embed_is_opencode_go and with_session:
            headers["x-opencode-session"] = self.session_id
        return headers

    def _log(self, rec: Dict[str, Any]) -> None:
        if not self.log_path:
            return
        try:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass

    # ------------------------------------------------------------------ chat
    def chat(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 256,
        temperature: Optional[float] = None,
        purpose: str = "",
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": int(max_tokens) + self.extra_completion_tokens,
        }
        last_err: Optional[str] = None
        for attempt in range(3):
            t0 = time.time()
            try:
                resp = requests.post(self.chat_url, headers=self._headers(), json=payload, timeout=self.timeout)
                latency = time.time() - t0
                if resp.status_code >= 400:
                    msg = _extract_error(resp)
                    last_err = f"HTTP {resp.status_code}: {msg}"
                    if resp.status_code in (408, 409, 429, 500, 502, 503, 504) and attempt < 2:
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    raise RuntimeError(last_err)
                data = resp.json()
                choices = data.get("choices") or []
                if not choices:
                    raise RuntimeError(f"返回中没有 choices：{str(data)[:300]}")
                choice0 = choices[0]
                finish_reason = choice0.get("finish_reason")
                msg_obj = choice0.get("message") or {}
                content = msg_obj.get("content")
                if isinstance(content, list):
                    content = "".join(
                        str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in content
                    )
                text = str(content or "")
                reasoning = msg_obj.get("reasoning_content") or msg_obj.get("reasoning") or ""
                if isinstance(reasoning, list):
                    reasoning = " ".join(str(x) for x in reasoning)
                usage = data.get("usage") or {}
                pt = int(usage.get("prompt_tokens") or 0)
                ct = int(usage.get("completion_tokens") or 0)
                details = usage.get("completion_tokens_details") or {}
                rt = int(details.get("reasoning_tokens") or 0)

                # Reasoning models sometimes spend the entire completion budget
                # on hidden reasoning and return empty content with length stop.
                if not text.strip() and attempt < 2:
                    old_budget = payload["max_tokens"]
                    payload["max_tokens"] = max(int(old_budget) * 2, 512)
                    last_err = (
                        f"empty content (finish_reason={finish_reason}, completion_tokens={ct}, "
                        f"reasoning_tokens={rt}); retry with max_tokens={payload['max_tokens']}"
                    )
                    continue

                self.stats["calls"] += 1
                self.stats["prompt_tokens"] += pt
                self.stats["completion_tokens"] += ct
                self.stats["latency"] += latency
                self._log({
                    "provider": "openai-compat",
                    "base_url": self.base_url,
                    "model": self.model,
                    "purpose": purpose,
                    "meta": meta or {},
                    "messages": messages,
                    "response": text,
                    "finish_reason": finish_reason,
                    "reasoning_tokens": rt,
                    "reasoning_excerpt": str(reasoning)[:300],
                    "max_tokens_sent": payload["max_tokens"],
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "latency": round(latency, 3),
                })
                return {
                    "text": text,
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "latency": latency,
                    "finish_reason": finish_reason,
                    "reasoning_tokens": rt,
                }
            except RuntimeError:
                raise
            except Exception as e:  # network timeout etc.
                last_err = f"{type(e).__name__}: {e}"
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
        raise RuntimeError(f"API 请求失败：{last_err}")

    # ------------------------------------------------------------------ embed
    def embed(self, texts: List[str], purpose: str = "") -> List[List[float]]:
        with self._embed_lock:
            return self._embed_locked(texts, purpose)

    def _embed_locked(self, texts: List[str], purpose: str = "") -> List[List[float]]:
        if not self.embed_model:
            raise RuntimeError("未配置向量模型（embedding model），无法使用 Dense/Hybrid/Iterative 检索")
        if isinstance(texts, str):
            texts = [texts]
        keys = [self._embed_key(t) for t in texts]
        missing: List[str] = []
        missing_keys: List[str] = []
        for t, k in zip(texts, keys):
            if k not in self._embed_cache and t not in missing:
                missing.append(t)
                missing_keys.append(k)
        if missing:
            batch_size = 32
            for i in range(0, len(missing), batch_size):
                batch = missing[i : i + batch_size]
                payload = {"model": self.embed_model, "input": batch}
                t0 = time.time()
                resp = requests.post(self.embed_url, headers=self._embed_headers(), json=payload, timeout=self.timeout)
                if resp.status_code >= 400:
                    raise RuntimeError(f"Embedding 接口错误 HTTP {resp.status_code}: {_extract_error(resp)}")
                data = resp.json()
                items = data.get("data") or []
                if len(items) != len(batch):
                    raise RuntimeError(f"Embedding 返回数量不符：{len(items)} != {len(batch)}")
                items = sorted(items, key=lambda x: x.get("index", 0))
                for t, item in zip(batch, items):
                    vec = item.get("embedding")
                    if not isinstance(vec, list):
                        raise RuntimeError("Embedding 返回格式不正确")
                    self._embed_cache[self._embed_key(t)] = vec
                self._log({
                    "provider": "openai-compat",
                    "purpose": purpose or "embedding",
                    "base_url": self.embed_base_url,
                    "embed_model": self.embed_model,
                    "n_texts": len(batch),
                    "latency": round(time.time() - t0, 3),
                })
            if self.embed_cache_path:
                try:
                    self.embed_cache_path.parent.mkdir(parents=True, exist_ok=True)
                    self.embed_cache_path.write_text(
                        json.dumps(self._embed_cache, ensure_ascii=False), encoding="utf-8"
                    )
                except Exception:
                    pass
        return [self._embed_cache[k] for k in keys]

    def _embed_key(self, text: str) -> str:
        return hashlib.sha1(f"{self.embed_base_url}||{self.embed_model}||{text}".encode("utf-8")).hexdigest()
