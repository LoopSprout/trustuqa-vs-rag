"""Original-dataset pilot for TrustUQA vs RAG using a cloud model only.

Datasets: WTQ, WebQSP, MetaQA, CronQuestion (WikiSQL excluded: missing table files).
Methods: LLM-Direct, RAG-Balanced, TrustUQA-LLM (official CG executor via repo vendor).
Cloud: OpenCode Go deepseek-v4.1-flash (override with env vars / CLI args).

Expected dataset layout under ``--data-root`` (default: ./datasets next to this script):
  WTQ/WTQ/...; WQSP/WQSP/...; MetaQA_CG/MetaQA_CG/...; CronQuestion_CG/CronQuestion_CG/...
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import threading
import time
import unicodedata
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DATA = Path(os.environ.get("TRUSTUQA_ORIG_DATA", HERE / "datasets"))
PROMPT_DIR = Path(os.environ.get("TRUSTUQA_PROMPT_DIR", HERE / "prompts"))
sys.path.insert(0, str(REPO))
from src.trustuqa_adapter import TrustUQAAdapter, get_relations  # noqa: E402

BASE_URL = os.environ.get("TRUSTUQA_BASE_URL", "https://opencode.ai/inference/go/openai/v1")
MODEL = os.environ.get("TRUSTUQA_MODEL", "deepseek-v4.1-flash")


def _load_api_key() -> str:
    key = (os.environ.get("TRUSTUQA_API_KEY") or os.environ.get("CLOUD_API_KEY") or "").strip()
    if key:
        return key
    for candidate in (HERE / ".cloud_key.txt", HERE.parent / "pilot" / ".cloud_key.txt"):
        if candidate.exists():
            return candidate.read_text(encoding="utf-8").strip()
    return ""


API_KEY = _load_api_key()
OUT_DIR = Path(os.environ.get("TRUSTUQA_OUT_DIR", HERE / "results"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
EXCLUDE_KEYS: Dict[str, set] = {k: set() for k in ["WTQ", "WebQSP", "MetaQA", "CronQuestion"]}

ADAPTER = TrustUQAAdapter(REPO / "vendor" / "trustuqa_core")


def stable_key(ds: str, meta: Dict[str, Any]):
    if ds == "WTQ":
        return (meta["table_key"], meta["qi"])
    if ds == "WebQSP":
        return meta["ID"]
    if ds == "MetaQA":
        return (meta["hop"], meta["kid"])
    return str(meta["kid"])


# --------------------------------------------------------------------------- cloud client
class CloudClient:
    def __init__(self) -> None:
        self.session = "trustuqa-original-pilot-20261216"
        self.lock = threading.Lock()
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.latency = 0.0

    def chat(self, messages: List[Dict[str, str]], max_tokens: int = 300, temperature: float = 0.0) -> Dict[str, Any]:
        if not API_KEY:
            raise RuntimeError("Missing API key: set TRUSTUQA_API_KEY or create original_datasets/.cloud_key.txt")
        headers = {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
            "x-opencode-session": self.session,
        }
        last_err = None
        for attempt in range(3):
            payload = {
                "model": MODEL,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": int(max_tokens) + 1536,
            }
            t0 = time.time()
            try:
                r = requests.post(BASE_URL + "/chat/completions", headers=headers, json=payload, timeout=180)
                latency = time.time() - t0
                if r.status_code >= 400:
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
                j = r.json()
                usage = j.get("usage") or {}
                ch = (j.get("choices") or [{}])[0]
                msg = ch.get("message") or {}
                text = msg.get("content") or ""
                if isinstance(text, list):
                    text = "".join(str(x.get("text", "")) if isinstance(x, dict) else str(x) for x in text)
                pt = int(usage.get("prompt_tokens") or 0)
                ct = int(usage.get("completion_tokens") or 0)
                with self.lock:
                    self.calls += 1
                    self.prompt_tokens += pt
                    self.completion_tokens += ct
                    self.latency += latency
                if not str(text).strip() and attempt < 2:
                    payload["max_tokens"] = int(max_tokens) + 3072
                    time.sleep(1.5)
                    continue
                return {
                    "text": str(text).strip(),
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "latency": latency,
                    "finish_reason": ch.get("finish_reason"),
                    "calls": 1,
                }
            except Exception as e:
                last_err = e
                time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"cloud chat failed: {last_err!r}")


CLIENT = CloudClient()


# --------------------------------------------------------------------------- helpers
def norm_item(x: Any) -> str:
    s = unicodedata.normalize("NFKC", str(x)).strip().lower()
    s = s.replace("\xa0", " ").strip().strip("\"'`").strip()
    s = s.strip(".,;:!?")
    s = re.sub(r"\s+", " ", s)
    # numeric normalization
    t = s.replace(",", "")
    try:
        f = float(t)
        if abs(f - round(f)) < 1e-9:
            return str(int(round(f)))
        return ("%.6f" % f).rstrip("0").rstrip(".")
    except Exception:
        return s


def split_pred_items(pred: Any) -> List[str]:
    if pred is None:
        return []
    if isinstance(pred, (list, tuple, set)):
        out = []
        for x in pred:
            out.extend(split_pred_items(x))
        return out
    s = unicodedata.normalize("NFKC", str(pred)).strip()
    s = re.sub(r"^\s*(final\s+answer|answer|答案)\s*[:：]\s*", "", s, flags=re.I)
    s = s.strip().strip("\"'").strip()
    if not s:
        return []
    # split newlines / semicolons first
    raw_parts = re.split(r"[\n;]+", s)
    items = []
    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        # do not split thousands separators in pure numeric
        if re.fullmatch(r"-?[\d,]+(?:\.\d+)?", part):
            items.append(part)
        else:
            pieces = re.split(r",\s*", part)
            items.extend(pieces)
    out = []
    for x in items:
        x = x.strip().strip("\"'`")
        x = re.sub(r"^[-*]\s*", "", x)
        x = x.strip()
        if x:
            out.append(x)
    return out


def is_refusal(text: str) -> bool:
    s = str(text).lower()
    return any(k in s for k in ["unanswerable", "cannot answer", "can't answer", "not enough information", "insufficient information", "no information", "i don't know", "无法回答"])


def parse_trust_response(text: str) -> Dict[str, Any]:
    t = str(text or "").strip()
    target = None
    m = re.search(r"Target\s*type\s*:\s*\{?\s*([^}\n]+?)\s*\}?\s*(?:\n|$)", t, flags=re.I)
    if m:
        target = m.group(1).strip().strip("{} ")
    qs = re.findall(r"Query\s*\d+\s*:\s*\"([^\"]+)\"", t)
    if not qs:
        qs = re.findall(r"Query\s*\d+\s*:\s*'([^']+)'", t)
    if not qs:
        for line in t.splitlines():
            lm = re.search(r"Query\s*\d+\s*:\s*(.+)$", line)
            if lm:
                cand = lm.group(1).strip().strip("\"'")
                if "(" in cand and ")" in cand:
                    qs.append(cand)
    clean = []
    for q in qs:
        q = q.strip().strip("\"'")
        if q and "..." not in q and re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s*\(.*\)$", q):
            clean.append(q)
    return {"target_type": target, "queries": clean}


def match_target_type(tt: Optional[str], cg_obj) -> Optional[str]:
    if not tt:
        return None
    raw = str(tt).strip().strip("{} ")
    norm = raw.lower()
    generic = {"number", "count", "numeric", "integer", "value", "text", "string", "yes", "no"}
    rels = get_relations(cg_obj)
    for r in rels:
        if r.lower() == norm:
            return r
    if norm in generic:
        return None
    # simple char-bigram similarity fallback
    def sim(a: str, b: str) -> float:
        a = re.sub(r"\s+", "", a.lower()); b = re.sub(r"\s+", "", b.lower())
        ga = Counter([a[i:i+2] for i in range(max(0, len(a)-1))] or list(a))
        gb = Counter([b[i:i+2] for i in range(max(0, len(b)-1))] or list(b))
        if not ga or not gb: return 0.0
        dot = sum(v * gb.get(k, 0) for k, v in ga.items())
        return dot / math.sqrt(sum(v*v for v in ga.values()) * sum(v*v for v in gb.values()))
    best = max(rels, key=lambda r: sim(raw, r)) if rels else None
    if best and sim(raw, best) >= 0.62:
        return best
    return None


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- dataset preparation
def prepare_wtq(n: int):
    wt = DATA / "WTQ" / "WTQ"
    qobj = load_json(wt / "test.jsonl")
    flat = []
    for tk, qas in qobj.items():
        for qi, (q, ans) in enumerate(qas):
            flat.append((tk, qi, q, ans))
    rng = random.Random(SEED)
    rng.shuffle(flat)
    out = []
    cg_cache = {}
    skip = EXCLUDE_KEYS["WTQ"]
    for tk, qi, q, ans in flat:
        if len(out) >= n:
            break
        if (tk, qi) in skip:
            continue
        path = wt / tk
        if not path.exists():
            continue
        try:
            if tk not in cg_cache:
                cg_cache[tk] = ADAPTER.build_table_cg(path)
            cg = cg_cache[tk]
        except Exception:
            continue
        out.append({
            "id": f"wtq_{len(out):03d}", "dataset": "WTQ", "question": q, "gold": [str(a) for a in ans],
            "meta": {"table_key": tk, "qi": qi}, "cg": cg, "table_path": str(path),
        })
    return out


def _wqsp_user_content(item: Dict[str, Any]) -> str:
    prompt = f"Question: {item['question']}\nTopicEntityName: {item['entities'][0][0]}"
    for k in ["First_step", "Second_step"]:
        val = item.get(k)
        if val:
            if isinstance(val, dict):
                parts = "|".join(str(v) for v in val.values())
                prompt += f"\n{k}: {parts}"
            else:
                prompt += f"\n{k}: {val}"
    return prompt


def prepare_wqsp(n: int):
    wq = DATA / "WQSP" / "WQSP"
    rng = random.Random(SEED)
    name_rows = [json.loads(l) for l in (wq / "question" / "test" / "name_question.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    unname_rows = [json.loads(l) for l in (wq / "question" / "test" / "unname_question.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    skip = EXCLUDE_KEYS["WebQSP"]
    name_rows = [x for x in name_rows if x["ID"] not in skip]
    unname_rows = [x for x in unname_rows if x["ID"] not in skip]
    n_name = max(1, round(n * len(name_rows) / (len(name_rows) + len(unname_rows))))
    picks = [("name", x) for x in rng.sample(name_rows, n_name)] + [("unname", x) for x in rng.sample(unname_rows, n - n_name)]
    out = []
    for idx, (split_kind, item) in enumerate(picks):
        kg_path = wq / "data" / "test" / f"{item['ID']}.txt"
        if not kg_path.exists():
            continue
        cg = ADAPTER.build_kg_cg(kg_path)
        gold_ids = [(a[0][3:] if str(a[0]).startswith("ns:") else str(a[0])) for a in item["answers"]]
        gold_names = [str(a[1]) if len(a) > 1 else str(a[0]) for a in item["answers"]]
        out.append({
            "id": f"wqsp_{len(out):03d}", "dataset": "WebQSP", "question": item["question"],
            "gold": gold_ids, "gold_names": gold_names,
            "meta": {
                "ID": item["ID"], "kind": split_kind,
                "topic_name": item["entities"][0][0], "topic_id": item["entities"][0][1],
                "first_step": item.get("First_step"), "second_step": item.get("Second_step"),
            },
            "cg": cg,
            "kg_lines": kg_path.read_text(encoding="utf-8", errors="ignore").splitlines()[:60],
        })
    return out[:n]


WQSP_LABELS: Dict[str, str] = {}


def wqsp_label(mid: str) -> str:
    """MID -> human label lookup built from WebQSP's own entity/answer annotations (display only)."""
    global WQSP_LABELS
    if not WQSP_LABELS:
        wq = DATA / "WQSP" / "WQSP" / "question"
        for split in ("train", "dev", "test"):
            for fn in ("name_question.jsonl", "unname_question.jsonl"):
                p = wq / split / fn
                if not p.exists():
                    continue
                for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except Exception:
                        continue
                    for name, mid in row.get("entities") or []:
                        WQSP_LABELS[str(mid)] = str(name)
                    for a in row.get("answers") or []:
                        if len(a) > 1:
                            mid = str(a[0])
                            mid = mid[3:] if mid.startswith("ns:") else mid
                            WQSP_LABELS[mid] = str(a[1])
    raw = WQSP_LABELS.get(mid, mid)
    return raw if raw != mid else f"{mid}"


def parse_metaqa_entity(q: str) -> Optional[str]:
    m = re.search(r"\[([^\]]+)\]", q)
    return m.group(1) if m else None


def prepare_metaqa(n: int):
    mq = DATA / "MetaQA_CG" / "MetaQA_CG"
    kg_path = mq / "kg.txt"
    cg = ADAPTER.build_kg_cg(kg_path)
    adj: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
    triples = []
    for line in kg_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split("\t")
        if len(parts) != 3:
            continue
        h, r, t = parts
        triples.append((h, r, t))
        adj[h].append((h, r, t)); adj[t].append((h, r, t))
    rng = random.Random(SEED)
    if n >= 3:
        n1 = max(1, round(n * 0.36)); n2 = max(1, round(n * 0.32)); n3 = n - n1 - n2
    else:
        n1, n2, n3 = n, 0, 0
    out = []
    for hop, take in [("1-hop", n1), ("2-hop", n2), ("3-hop", n3)]:
        if take <= 0:
            continue
        obj = load_json(mq / "test" / f"{hop}_qa.jsonl")
        vals = [(k, item) for k, item in obj.items() if (hop, k) not in EXCLUDE_KEYS["MetaQA"]]
        picks = rng.sample(vals, min(take, len(vals)))
        for kid, item in picks:
            out.append({
                "id": f"metaqa_{len(out):03d}", "dataset": "MetaQA", "question": item["question"],
                "gold": [str(a) for a in item.get("answer", [])],
                "meta": {"hop": hop, "entity": parse_metaqa_entity(item["question"]), "kid": kid},
                "cg": cg, "adj": adj,
            })
    return out[:n]


def map_cron_value(v, entities: Dict[str, str]):
    if isinstance(v, str):
        return entities.get(v, v)
    if isinstance(v, list):
        return [map_cron_value(x, entities) for x in v]
    if isinstance(v, dict):
        return {k: map_cron_value(x, entities) for k, x in v.items()}
    return v


def prepare_cron(n: int):
    cq = DATA / "CronQuestion_CG" / "CronQuestion_CG"
    qa = load_json(cq / "qa_test.jsonl")
    kg_path = cq / "kg.txt"
    t0 = time.time()
    cg = ADAPTER.build_tkg_cg(kg_path)
    print(f"[prep] Cron CG built in {time.time()-t0:.1f}s, triples={len(cg.triples)}", flush=True)
    kg_lines = kg_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    by_type: Dict[str, List[str]] = defaultdict(list)
    for k, v in qa.items():
        by_type[v.get("type", "unknown")].append(k)
    rng = random.Random(SEED)
    types = ["first_last", "simple_entity", "simple_time", "time_join", "before_after"]
    per = max(1, n // len(types))
    picks = []
    skip = EXCLUDE_KEYS["CronQuestion"]
    for t in types:
        pool = [k for k in by_type[t] if k not in skip]
        if pool:
            picks.extend(rng.sample(pool, min(per, len(pool))))
    # fill if needed
    if len(picks) < n:
        picked = set(picks)
        rest = [k for k in qa if k not in skip and k not in picked]
        picks.extend(rng.sample(rest, n - len(picks)))
    out = []
    for k in picks[:n]:
        item = qa[k]
        ents = item.get("entities") or {}
        ann = map_cron_value(item.get("annotation"), ents)
        rels = list((item.get("relations") or {}).values())
        gold = [str(x) for x in item["answer"][1]]
        entity_names = list(ents.values())
        evidence_lines = []
        if entity_names:
            for line in kg_lines:
                if any(name.lower() in line.lower() for name in entity_names if isinstance(name, str) and len(name) > 2):
                    evidence_lines.append(line)
                    if len(evidence_lines) >= 30:
                        break
        out.append({
            "id": f"cron_{len(out):03d}", "dataset": "CronQuestion", "question": item["question"],
            "gold": gold, "meta": {"type": item.get("type"), "answer_type": item.get("answer_type"), "kid": str(k),
                                    "annotation": ann, "relations": rels, "entities": entity_names},
            "cg": cg, "evidence_lines": evidence_lines,
        })
    return out[:n]


def prepare_all(per_ds: int):
    all_s = []
    for name, fn in [("WTQ", prepare_wtq), ("WebQSP", prepare_wqsp), ("MetaQA", prepare_metaqa), ("CronQuestion", prepare_cron)]:
        t0 = time.time()
        s = fn(per_ds)
        print(f"[prep] {name}: {len(s)} questions in {time.time()-t0:.1f}s", flush=True)
        all_s.extend(s)
    return all_s


# --------------------------------------------------------------------------- prompt builders
PROMPT_CACHE: Dict[str, List[Dict[str, str]]] = {}
def load_prompt(name: str):
    if name not in PROMPT_CACHE:
        PROMPT_CACHE[name] = load_json(PROMPT_DIR / name)
    return PROMPT_CACHE[name]


def wtq_schema_text(cg_obj, seed: int) -> str:
    schema: Dict[str, List[str]] = {}
    rng = random.Random(seed)
    for h, r, t in cg_obj.triples:
        if t == "[0]":
            continue
        schema.setdefault(str(h), []).append(str(r))
    parts = []
    for k in sorted(schema.keys()):
        vals = sorted(set(schema[k]))
        v = rng.choice(vals) if vals else ""
        parts.append(f"{k}:{v}")
    return "|".join(parts)


def trust_messages(s: Dict[str, Any]) -> List[Dict[str, str]]:
    ds = s["dataset"]
    if ds == "WTQ":
        msgs = [dict(m) for m in load_prompt("WTQ.json")]
        msgs.append({"role": "user", "content": f"Schema: {wtq_schema_text(s['cg'], hash(s['id']) & 0xffff)}.\nQuestion: {s['question']}"})
        return msgs
    if ds == "WebQSP":
        name = "WQSP/WQSP_name.json" if s["meta"]["kind"] == "name" else "WQSP/WQSP_unname.json"
        msgs = [dict(m) for m in load_prompt(name)]
        msgs.append({"role": "user", "content": _wqsp_user_content_from_meta(s)})
        return msgs
    if ds == "MetaQA":
        hop = s["meta"]["hop"].replace("-hop", "hop")
        name = f"MetaQA/{hop}.json"
        msgs = [dict(m) for m in load_prompt(name)]
        msgs.append({"role": "user", "content": f"Question: {s['question']}"})
        return msgs
    if ds == "CronQuestion":
        msgs = [dict(m) for m in load_prompt("CronQuestion.json")]
        meta = s["meta"]
        msgs.append({"role": "user", "content": f"Question: {s['question']}\nRelations: {meta['relations']}\nannotation: {meta['annotation']}"})
        return msgs
    raise ValueError(ds)


def _wqsp_user_content_from_meta(s: Dict[str, Any]) -> str:
    item = {"question": s["question"], "entities": [[s["meta"]["topic_name"], s["meta"]["topic_id"]]],
            "First_step": s["meta"].get("first_step"), "Second_step": s["meta"].get("second_step")}
    return _wqsp_user_content(item)


def rag_context(s: Dict[str, Any]) -> Tuple[str, str]:
    ds = s["dataset"]
    if ds == "WTQ":
        raw = Path(s.get("table_path", "")).read_text(encoding="utf-8", errors="ignore")
        if len(raw) > 13000:
            lines = raw.splitlines()
            header = lines[0] if lines else ""
            rows = lines[1:]
            qwords = set(re.findall(r"[a-zA-Z0-9_]+", s["question"].lower()))
            scored = []
            for idx, row in enumerate(rows):
                words = set(re.findall(r"[a-zA-Z0-9_]+", row.lower()))
                scored.append((len(words & qwords), -idx, row))
            scored.sort(reverse=True)
            chosen_idx = sorted([-x[1] for x in scored[:min(45, len(scored))]])
            table = header + "\n" + "\n".join(rows[i] for i in chosen_idx)
            note = f"Table (truncated to 45 relevant rows of {len(rows)}):\n{table}"
        else:
            note = "Table:\n" + raw
        return "table", note
    if ds == "WebQSP":
        lines = []
        seen = set()
        for key in ["first_step", "second_step"]:
            val = s["meta"].get(key) or {}
            if isinstance(val, dict):
                for rel, tup in val.items():
                    line = " | ".join(str(x) for x in tup) if isinstance(tup, (list, tuple)) else str(tup)
                    if line not in seen:
                        seen.add(line); lines.append(line)
        if not lines:
            # unname split has only relation names in meta; use the per-question KG file,
            # rendering MIDs as human names when the dataset annotation provides one.
            for raw_line in s.get("kg_lines") or []:
                parts = raw_line.split("\t")
                if len(parts) != 3:
                    continue
                h, r, t = parts
                t = t.strip('"')
                if t.startswith("m.") or t.startswith("g."):
                    t_disp = wqsp_label(t)
                else:
                    t_disp = t
                line = f"{wqsp_label(h)} | {r} | {t_disp}"
                if line not in seen:
                    seen.add(line); lines.append(line)
        return "kg", "Topic entity: " + s["meta"]["topic_name"] + f" ({s['meta']['topic_id']})\nCandidate KG triples:\n" + "\n".join(lines[:50])
    if ds == "MetaQA":
        ent = s["meta"].get("entity")
        adj = s.get("adj") or {}
        lines = []
        if ent and ent in adj:
            q = deque([(ent, 0)])
            visited = {ent}
            while q and len(lines) < 40:
                cur, d = q.popleft()
                if d >= 3:
                    continue
                for h, r, t in adj.get(cur, []):
                    lines.append(f"{h} | {r} | {t}")
                    nxt = t if h == cur else h
                    if nxt not in visited:
                        visited.add(nxt); q.append((nxt, d + 1))
                    if len(lines) >= 40:
                        break
        return "kg", "KG triples:\n" + "\n".join(dict.fromkeys(lines))
    if ds == "CronQuestion":
        meta = s["meta"]
        ctx = f"Question type: {meta['type']} / {meta['answer_type']}\nRelations: {meta['relations']}\nAnnotation: {meta['annotation']}\nKG triples:\n"
        ctx += "\n".join(s.get("evidence_lines", [])[:30])
        return "tkg", ctx
    raise ValueError(ds)


DIRECT_SYSTEM = "Answer the question directly. Answer with a short final answer only; if there are multiple answers, separate them with commas. If the question cannot be answered, say unanswerable."
RAG_SYSTEM = "You are answering a question over structured data. Use only the provided evidence. Answer with a short final answer only; if there are multiple answers, separate them with commas. If the evidence is insufficient to answer, say unanswerable."


# --------------------------------------------------------------------------- methods
def call_direct(s):
    msgs = [{"role": "system", "content": DIRECT_SYSTEM}, {"role": "user", "content": f"Question: {s['question']}"}]
    r = CLIENT.chat(msgs, max_tokens=180)
    return {"prediction": r["text"], "status": "ok" if r["text"] else "empty", "calls": r["calls"],
            "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"], "latency": r["latency"],
            "queries": [], "target_type": None, "raw": r["text"]}


def call_rag(s):
    kind, ctx = rag_context(s)
    msgs = [{"role": "system", "content": RAG_SYSTEM}, {"role": "user", "content": f"Evidence:\n{ctx}\n\nQuestion: {s['question']}\nFinal answer:"}]
    r = CLIENT.chat(msgs, max_tokens=220)
    return {"prediction": r["text"], "status": "ok" if r["text"] else "empty", "calls": r["calls"],
            "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"], "latency": r["latency"],
            "queries": [], "target_type": None, "raw": r["text"]}


def call_trustuqa(s):
    base_msgs = trust_messages(s)
    cg = s["cg"]
    total_pt = total_ct = total_lat = calls = 0
    last_err = ""
    last_raw = ""
    last_parsed = None
    for attempt in range(1, 3):
        if attempt == 1:
            msgs = base_msgs
        else:
            msgs = base_msgs + [{"role": "user", "content": f"上一轮生成/执行失败：{last_err}。请严格按示例格式只输出 Target type 与 QueryN，不要解释。"}]
        try:
            r = CLIENT.chat(msgs, max_tokens=360)
        except Exception as e:
            last_err = f"cloud error {e!r}"
            continue
        calls += r["calls"]; total_pt += r["prompt_tokens"]; total_ct += r["completion_tokens"]; total_lat += r["latency"]
        last_raw = r["text"]
        parsed = parse_trust_response(last_raw)
        last_parsed = parsed
        queries = parsed["queries"]
        if not queries:
            last_err = "未解析到 QueryN"
            continue
        queries = list(queries)
        # dataset-specific query preprocessing
        try:
            if s["dataset"] == "WebQSP":
                tid = s["meta"]["topic_id"]
                q0 = re.sub(r"(head_entity|tail_entity)\s*=\s*'[^']*'", lambda m: f"{m.group(1)}='{tid}'", queries[0])
                queries[0] = q0
            if s["dataset"] == "WTQ":
                tt = match_target_type(parsed.get("target_type"), cg)
            else:
                tt = None
            res = ADAPTER.execute(cg, queries, target_type=tt, question=s["question"], align_target_type=False)
            ans = res.get("answer") or []
            if not ans or (len(ans) == 1 and str(ans[0]).strip() in ("", "None", "none")):
                last_err = "执行结果为空"
                continue
            return {
                "prediction": ans, "status": "ok", "calls": calls,
                "prompt_tokens": total_pt, "completion_tokens": total_ct, "latency": total_lat,
                "queries": queries, "target_type": parsed.get("target_type"), "raw": last_raw,
                "id_queries": res.get("id_queries"),
            }
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            continue
    return {
        "prediction": [], "status": "error", "calls": calls,
        "prompt_tokens": total_pt, "completion_tokens": total_ct, "latency": total_lat,
        "queries": (last_parsed or {}).get("queries", []), "target_type": (last_parsed or {}).get("target_type"),
        "raw": last_raw, "error": last_err,
    }


# --------------------------------------------------------------------------- evaluation
def eval_record(s: Dict[str, Any], method: str, out: Dict[str, Any]) -> Dict[str, Any]:
    pred = out["prediction"]
    if isinstance(pred, list):
        pred_items = split_pred_items(pred)
    else:
        pred_items = split_pred_items(pred)
    pred_norm = [norm_item(x) for x in pred_items if str(x).strip()]
    pred_set = {x for x in pred_norm if x}
    ds = s["dataset"]
    gold = s["gold"]
    gold_norm = [norm_item(x) for x in gold if str(x).strip()]
    gold_set = {x for x in gold_norm if x}
    if ds in ("WebQSP",):
        gold_names = [norm_item(x) for x in s.get("gold_names", [])]
        gold_all = gold_set | set(gold_names)
        hit = bool(pred_set & gold_all) if pred_set else False
        exact = bool(pred_set) and (pred_set == set(gold_names) or pred_set == gold_set)
    elif ds == "MetaQA":
        hit = bool(pred_set & gold_set) if pred_set else False
        exact = bool(pred_set) and pred_set == gold_set
    elif ds == "CronQuestion":
        hit = bool(pred_set & gold_set) if pred_set else False
        exact = bool(pred_set) and pred_set == gold_set
    else:  # WTQ
        # denotation-like multiset compare
        hit = bool(pred_set & gold_set) if pred_set else False
        exact = Counter(pred_norm) == Counter(gold_norm)
    return {"hit": bool(hit), "exact": bool(exact), "correct": bool(hit if ds != "WTQ" else exact),
            "pred_items": pred_norm, "gold_items": gold_norm}


# --------------------------------------------------------------------------- runner
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-dataset", type=int, default=25)
    ap.add_argument("--tag", default="pilot25")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exclude-from", default="", help="predictions jsonl whose questions must not be sampled again")
    args = ap.parse_args()
    global SEED
    SEED = args.seed
    if args.exclude_from:
        seen_keys = set()
        for line in Path(args.exclude_from).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            k = (r["dataset"], stable_key(r["dataset"], r["meta"]))
            if k in seen_keys:
                continue
            seen_keys.add(k)
            EXCLUDE_KEYS[r["dataset"]].add(stable_key(r["dataset"], r["meta"]))
        print("[exclude] keys per dataset:", {k: len(v) for k, v in EXCLUDE_KEYS.items()}, flush=True)
    t_start = time.time()
    samples = prepare_all(args.per_dataset)
    print(f"[prep] total {len(samples)} questions; dataset counts:", Counter(s["dataset"] for s in samples), flush=True)
    # save sample metadata (without cg/adj)
    meta_out = []
    for s in samples:
        meta_out.append({"id": s["id"], "dataset": s["dataset"], "question": s["question"], "gold": s["gold"],
                         "meta": {k: v for k, v in s["meta"].items() if k != "adj"}})
    (OUT_DIR / f"sample_{args.tag}.json").write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")

    methods = ["LLM-Direct", "RAG-Balanced", "TrustUQA-LLM"]
    tasks = [(s, m) for s in samples for m in methods]
    raw_path = OUT_DIR / f"predictions_{args.tag}.jsonl"
    if raw_path.exists():
        raw_path.unlink()
    lock = threading.Lock()
    completed = 0
    records = []
    print(f"[run] launching {len(tasks)} tasks with workers={args.workers}", flush=True)
    with open(raw_path, "a", encoding="utf-8") as fout:
        def run_one(s, m):
            t0 = time.time()
            if m == "LLM-Direct":
                out = call_direct(s)
            elif m == "RAG-Balanced":
                out = call_rag(s)
            else:
                out = call_trustuqa(s)
            ev = eval_record(s, m, out)
            rec = {
                "qid": s["id"], "dataset": s["dataset"], "method": m, "question": s["question"],
                "gold": s["gold"], "meta": {k: v for k, v in s["meta"].items() if k != "adj"},
                "prediction": out["prediction"], "pred_items": ev["pred_items"], "gold_items": ev["gold_items"],
                "hit": ev["hit"], "exact": ev["exact"], "correct": ev["correct"],
                "status": out.get("status"), "error": out.get("error", ""),
                "calls": out.get("calls", 0), "prompt_tokens": out.get("prompt_tokens", 0),
                "completion_tokens": out.get("completion_tokens", 0), "latency": out.get("latency", 0.0),
                "wall": time.time() - t0, "queries": out.get("queries", []), "target_type": out.get("target_type"),
            }
            with lock:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n"); fout.flush()
            return rec
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(run_one, s, m): (s, m) for s, m in tasks}
            for fut in as_completed(futs):
                s, m = futs[fut]
                try:
                    rec = fut.result()
                except Exception as e:
                    rec = {"qid": s["id"], "dataset": s["dataset"], "method": m, "question": s["question"], "gold": s["gold"],
                           "meta": {k: v for k, v in s["meta"].items() if k != "adj"}, "prediction": [],
                           "pred_items": [], "gold_items": [], "hit": False, "exact": False, "correct": False,
                           "status": "exception", "error": repr(e), "calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                           "latency": 0.0, "wall": 0.0, "queries": [], "target_type": None}
                    with lock:
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n"); fout.flush()
                records.append(rec)
                completed += 1
                if completed % 20 == 0 or completed == len(tasks):
                    print(f"[run] {completed}/{len(tasks)} done elapsed={time.time()-t_start:.0f}s", flush=True)

    # summary
    summary = {"tag": args.tag, "model": MODEL, "base_url": BASE_URL, "n_questions": len(samples),
               "datasets": {}, "methods": {}, "elapsed_sec": round(time.time() - t_start, 1),
               "cloud_calls": CLIENT.calls, "prompt_tokens": CLIENT.prompt_tokens, "completion_tokens": CLIENT.completion_tokens}
    for ds in ["WTQ", "WebQSP", "MetaQA", "CronQuestion"]:
        summary["datasets"][ds] = {}
        for m in methods:
            recs = [r for r in records if r["dataset"] == ds and r["method"] == m]
            if not recs:
                continue
            n = len(recs)
            hits = sum(1 for r in recs if r["hit"])
            exacts = sum(1 for r in recs if r["exact"])
            corrects = sum(1 for r in recs if r["correct"])
            # bootstrap 95% CI for accuracy (WTQ uses exact; others hit)
            rng = np.random.default_rng(SEED)
            arr = np.array([1 if r["correct"] else 0 for r in recs], dtype=float)
            boots = arr[rng.integers(0, n, size=(3000, n))].mean(axis=1)
            lat = sorted(r["latency"] for r in recs)
            p95 = lat[min(len(lat)-1, int(0.95 * (len(lat)-1)))]
            summary["datasets"][ds][m] = {
                "n": n, "hit_rate": round(hits/n, 4), "correct_rate": round(corrects/n, 4), "hit_ci95": [round(float(np.quantile(boots, .025)), 4), round(float(np.quantile(boots, .975)), 4)],
                "exact_rate": round(exacts/n, 4),
                "status_counts": dict(Counter(r["status"] for r in recs)),
                "avg_tokens_per_q": round(float(np.mean([r["prompt_tokens"] + r["completion_tokens"] for r in recs])), 1),
                "prompt_tokens_per_q": round(float(np.mean([r["prompt_tokens"] for r in recs])), 1),
                "completion_tokens_per_q": round(float(np.mean([r["completion_tokens"] for r in recs])), 1),
                "tokens_per_correct": round(float(np.sum([r["prompt_tokens"] + r["completion_tokens"] for r in recs]) / max(1, hits)), 1),
                "avg_latency_s": round(float(np.mean(lat)), 2), "p95_latency_s": round(float(p95), 2),
            }
    # overall per method
    for m in methods:
        recs = [r for r in records if r["method"] == m]
        corrects = sum(1 for r in recs if r["correct"])
        summary["methods"][m] = {"n": len(recs), "correct_rate": round(corrects / len(recs), 4) if recs else 0.0,
                                 "avg_tokens_per_q": round(float(np.mean([r["prompt_tokens"] + r["completion_tokens"] for r in recs])), 1) if recs else 0,
                                 "avg_latency_s": round(float(np.mean([r["latency"] for r in recs])), 2) if recs else 0}
    (OUT_DIR / f"summary_{args.tag}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    # markdown
    ds_counts = dict(Counter(s["dataset"] for s in samples))
    ds_summary = " / ".join(f"{ds} {ds_counts.get(ds, 0)}" for ds in ["WTQ", "WebQSP", "MetaQA", "CronQuestion"])
    lines = [f"# 原始数据集云端正对照 Pilot（{args.tag}）", "",
             f"- 模型：`{MODEL}`（OpenCode Go）；抽题 seed={SEED}；共 {len(samples)} 题；耗时 {summary['elapsed_sec']}s；云端调用 {CLIENT.calls} 次",
             f"- 数据集：{ds_summary}；WikiSQL 因缺表格文件未纳入",
             "", "## 分数据集结果", "", "| 数据集 | 方法 | n | 正确率/Hit | 95% CI | exact/F1 | 平均 tokens/题 | tokens/正确题 | 平均耗时(s) | p95(s) | 状态 |", "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|"]
    for ds in ["WTQ", "WebQSP", "MetaQA", "CronQuestion"]:
        for m in methods:
            e = summary["datasets"][ds].get(m)
            if not e: continue
            lines.append(f"| {ds} | {m} | {e['n']} | {e['correct_rate']:.1%} | [{e['hit_ci95'][0]:.1%}, {e['hit_ci95'][1]:.1%}] | {e['exact_rate']:.1%} | {e['avg_tokens_per_q']:.0f} | {e['tokens_per_correct']:.0f} | {e['avg_latency_s']:.1f} | {e['p95_latency_s']:.1f} | {e['status_counts']} |")
    lines += ["", "## 总体", "", "| 方法 | n | 正确率 | 平均 tokens/题 | 平均耗时(s) |", "|---|---:|---:|---:|---:|"]
    for m in methods:
        e = summary["methods"][m]
        lines.append(f"| {m} | {e['n']} | {e['correct_rate']:.1%} | {e['avg_tokens_per_q']:.0f} | {e['avg_latency_s']:.1f} |")
    (OUT_DIR / f"PILOT_REPORT_{args.tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[done] summary written", OUT_DIR / f"summary_{args.tag}.json", "elapsed", round(time.time()-t_start,1), flush=True)


if __name__ == "__main__":
    main()
