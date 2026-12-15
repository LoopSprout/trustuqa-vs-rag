"""Local LLM client (Ollama HTTP API) with call logging and embedding cache.

We use a local Ollama server so that every method under comparison can share the
exact same LLM without external API keys. All calls are logged to JSONL so that
tokens, latency and raw outputs can be audited afterwards.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests


class OllamaClient:
    def __init__(
        self,
        model: str = "qwen2.5:3b-instruct",
        embed_model: Optional[str] = None,
        base_url: str = "http://127.0.0.1:11434",
        log_path: Optional[str] = None,
        embed_cache_path: Optional[str] = None,
        temperature: float = 0.0,
        num_ctx: int = 4096,
        timeout: int = 300,
    ) -> None:
        self.model = model
        self.embed_model = embed_model or model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.timeout = timeout
        self.log_path = Path(log_path) if log_path else None
        self.embed_cache_path = Path(embed_cache_path) if embed_cache_path else None
        self._embed_cache: Dict[str, List[float]] = {}
        self.stats = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "latency": 0.0}
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if self.embed_cache_path and self.embed_cache_path.exists():
            try:
                self._embed_cache = json.loads(self.embed_cache_path.read_text(encoding="utf-8"))
            except Exception:
                self._embed_cache = {}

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
            "stream": False,
            "options": {
                "temperature": self.temperature if temperature is None else temperature,
                "num_predict": max_tokens,
                "num_ctx": self.num_ctx,
            },
        }
        last_err: Optional[Exception] = None
        for attempt in range(3):
            t0 = time.time()
            try:
                r = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
                r.raise_for_status()
                data = r.json()
                latency = time.time() - t0
                text = (data.get("message") or {}).get("content", "")
                pt = int(data.get("prompt_eval_count") or 0)
                ct = int(data.get("eval_count") or 0)
                self.stats["calls"] += 1
                self.stats["prompt_tokens"] += pt
                self.stats["completion_tokens"] += ct
                self.stats["latency"] += latency
                rec = {
                    "model": self.model,
                    "purpose": purpose,
                    "meta": meta or {},
                    "messages": messages,
                    "response": text,
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "latency": round(latency, 3),
                }
                if self.log_path:
                    with open(self.log_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                return {
                    "text": text,
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "latency": latency,
                }
            except Exception as e:  # network / server error
                last_err = e
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"Ollama chat failed after retries: {last_err!r}")

    # ----------------------------------------------------------------- embed
    def embed(self, texts: List[str], purpose: str = "") -> List[List[float]]:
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
            vectors: List[List[float]] = []
            batch_size = 16
            for i in range(0, len(missing), batch_size):
                batch = missing[i : i + batch_size]
                last_err: Optional[Exception] = None
                for attempt in range(3):
                    try:
                        r = requests.post(
                            f"{self.base_url}/api/embed",
                            json={"model": self.embed_model, "input": batch},
                            timeout=self.timeout,
                        )
                        r.raise_for_status()
                        data = r.json()
                        got = data.get("embeddings") or []
                        if len(got) != len(batch):
                            raise ValueError(f"embedding count mismatch {len(got)} != {len(batch)}")
                        vectors.extend(got)
                        last_err = None
                        break
                    except Exception as e:
                        last_err = e
                        time.sleep(2 * (attempt + 1))
                if last_err is not None:
                    raise RuntimeError(f"Ollama embed failed: {last_err!r}")
            for t, v in zip(missing, vectors):
                self._embed_cache[self._embed_key(t)] = v
            if self.embed_cache_path:
                self.embed_cache_path.parent.mkdir(parents=True, exist_ok=True)
                self.embed_cache_path.write_text(
                    json.dumps(self._embed_cache, ensure_ascii=False), encoding="utf-8"
                )
        return [self._embed_cache[k] for k in keys]

    def _embed_key(self, text: str) -> str:
        h = hashlib.sha1(f"{self.embed_model}||{text}".encode("utf-8")).hexdigest()
        return h

    def reset_stats(self) -> None:
        self.stats = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "latency": 0.0}
