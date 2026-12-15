"""Adapter around the *actual* TrustUQA core code from zjukg/TrustUQA.

The upstream repository (commit c54e2c5) has heavy optional imports at package
level (torch, sentence-transformers, chromadb, openai, fcntl, ...).  For the
controlled experiment we only need three files, copied unmodified into
``vendor/trustuqa_core``:

    translate2CGdata.py  -> data -> Condition Graph translation
    cg.py                -> Condition Graph structure + execution engine
    format_.py           -> numeric/string helpers used by cg.py
    llmfunction.py       -> upstream LLM fallback (we replace it with a guard so
                            the harness can account for fallback calls itself)

They are loaded under a lightweight package name so that the original module
code runs unchanged.
"""
from __future__ import annotations

import builtins
import contextlib
import importlib.util
import io
import math
import re
import sys
import types
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


@contextlib.contextmanager
def _utf8_open():
    """Make upstream ``open(path, 'r')`` calls default to UTF-8 on Windows.

    The upstream translator opens TSV/KG files without an explicit encoding,
    which relies on the Linux default (UTF-8).  We do not modify the vendored
    files; this guard only fixes the default for the duration of the call.
    """
    orig_open = builtins.open

    def patched(file, mode="r", *args, **kwargs):
        if isinstance(mode, str) and "b" not in mode and "encoding" not in kwargs and len(args) == 0:
            kwargs["encoding"] = "utf-8"
        return orig_open(file, mode, *args, **kwargs)

    builtins.open = patched  # type: ignore[assignment]
    try:
        yield
    finally:
        builtins.open = orig_open  # type: ignore[assignment]


class FallbackInvoked(Exception):
    """Raised when the upstream executor would call its LLM-function fallback."""


class UnsupportedFunction(Exception):
    """Raised when a generated query uses a function outside the rule table."""


class ExecutionError(Exception):
    """Raised when query parsing / execution fails."""


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def load_trustuqa_core(core_dir: str | Path):
    """Load unmodified TrustUQA core modules from ``core_dir``."""
    core_dir = Path(core_dir).resolve()
    pkg_name = "tqcore"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(core_dir)]  # type: ignore[attr-defined]
    sys.modules[pkg_name] = pkg

    fmt = _load_module(f"{pkg_name}.format_", core_dir / "format_.py")

    # Guard module replacing the upstream llmfunction.py so that fallback can be
    # detected and handled by the harness (the upstream fallback would call an
    # OpenAI client, which is out of scope for the offline comparison).
    lf = types.ModuleType(f"{pkg_name}.llmfunction")

    def LLMfunction(*args, **kwargs):  # noqa: N802 - keep upstream name
        raise FallbackInvoked("LLM function fallback requested by executor")

    lf.LLMfunction = LLMfunction  # type: ignore[attr-defined]
    sys.modules[f"{pkg_name}.llmfunction"] = lf

    cg_mod = _load_module(f"{pkg_name}.cg", core_dir / "cg.py")
    pkg.cg = cg_mod  # type: ignore[attr-defined]
    pkg.format_ = fmt  # type: ignore[attr-defined]
    pkg.llmfunction = lf  # type: ignore[attr-defined]

    # translate2CGdata does ``import structllm as sllm``; alias it.
    sys.modules["structllm"] = pkg
    t2c = _load_module(f"{pkg_name}.translate2CGdata", core_dir / "translate2CGdata.py")
    pkg.translate2CGdata = t2c  # type: ignore[attr-defined]
    return pkg


# --------------------------------------------------------------------------- utils
def _char_ngrams(text: str) -> Dict[str, int]:
    text = re.sub(r"\s+", "", str(text)).lower()
    grams: Dict[str, int] = {}
    for i in range(len(text)):
        grams[text[i]] = grams.get(text[i], 0) + 1
        if i + 1 < len(text):
            bg = text[i : i + 2]
            grams[bg] = grams.get(bg, 0) + 1
    return grams


def sim_text(a: str, b: str) -> float:
    ga, gb = _char_ngrams(a), _char_ngrams(b)
    if not ga or not gb:
        return 0.0
    dot = sum(v * gb.get(k, 0) for k, v in ga.items())
    na = math.sqrt(sum(v * v for v in ga.values()))
    nb = math.sqrt(sum(v * v for v in gb.values()))
    return dot / (na * nb) if na and nb else 0.0


def best_match(value: str, candidates: Sequence[str]) -> Tuple[str, float]:
    if value in candidates:
        return value, 1.0
    scored = [(sim_text(value, c), c) for c in candidates]
    scored.sort(reverse=True)
    return scored[0][1], scored[0][0]


def get_relations(cg_obj) -> List[str]:
    """Column names / KG relations (mirrors structllm/align.py logic)."""
    rels = set()
    for h, r, t in cg_obj.triples:
        if t == "[0]":
            rels.add(str(r))
    return sorted(rels)


def get_entities(cg_obj) -> List[str]:
    ents = set()
    for h, r, t in cg_obj.triples:
        if t == "[0]":
            ents.add(str(h))
        else:
            ents.add(str(r))
            ents.add(str(t))
    out = []
    for item in ents:
        if item.startswith("[line_") or item == "" or item == "[0]":
            continue
        if item.startswith("(") and item.endswith(")"):
            continue
        out.append(item)
    return sorted(out)


def canonical_answer(res: Any) -> List[str]:
    """Normalize executor output to a sorted list of answer strings."""
    if res is None:
        return []
    if isinstance(res, (set, frozenset, list, tuple)):
        out = set()
        for item in res:
            for s in canonical_answer(item):
                out.add(s)
        return sorted(out)
    if isinstance(res, bool):
        return ["true" if res else "false"]
    if isinstance(res, (int, float)):
        if isinstance(res, float) and res.is_integer():
            return [str(int(res))]
        if isinstance(res, float):
            return [f"{res:.6f}".rstrip("0").rstrip(".")]
        return [str(res)]
    return [str(res)]


def _split_call(fun_name: str, cg_obj) -> None:
    if fun_name not in cg_obj.mapping_function:
        raise UnsupportedFunction(fun_name)


def _quoted_spans(q: str) -> Iterable[Tuple[int, int, str]]:
    for m in re.finditer(r"'([^']*)'|\"([^\"]*)\"", q):
        val = m.group(1) if m.group(1) is not None else m.group(2)
        yield m.start(), m.end(), val


def _convert_to_id_query(cg_obj, query: str, target_candidates: Optional[List[str]] = None) -> str:
    """Replace node strings in a single LLM query with node IDs (id_query).

    Mirrors ``structllm.align.replace_query`` + ``text2query``: comparator
    thresholds and ``output_of_queryN`` references stay as literal strings.
    """
    pieces: List[str] = []
    last = 0
    for start, end, val in _quoted_spans(query):
        pieces.append(query[last:start])
        prefix = query[:start]
        # comparator right before the quote, e.g. value>'2000' or tail_entity>='10'
        is_cmp = bool(re.search(r"(?:>=|<=|>|<)\s*$", prefix))
        if is_cmp or val.startswith("output_of_") or val == "":
            pieces.append(query[start:end])
        else:
            node = val
            if node not in cg_obj.node2id:
                # Numeric literals must match a node exactly (a missing year means
                # no such fact); never fuzzy-align numbers to nearby years.
                if re.fullmatch(r"-?\d+(?:\.\d+)?", val):
                    raise ExecutionError(f"numeric literal {val!r} is not a node in the CG")
                cands = target_candidates if target_candidates is not None else get_entities(cg_obj)
                node, s = best_match(val, cands)
                if s < 0.2 or node not in cg_obj.node2id:
                    raise ExecutionError(f"cannot align literal {val!r} to any CG node")
            pieces.append(f"'{cg_obj.node2id[node]}'")
        last = end
    pieces.append(query[last:])
    return "".join(pieces)


class TrustUQAAdapter:
    def __init__(self, core_dir: str | Path):
        self.pkg = load_trustuqa_core(core_dir)
        self.cg_mod = self.pkg.cg
        self.t2c = self.pkg.translate2CGdata

    # ----------------------------------------------------------- builders
    def build_table_cg(self, tsv_path: str | Path):
        with _utf8_open():
            data = self.t2c.csv2CG(str(tsv_path))
        return self.cg_mod.data(data["triples"], data["entities_2_line"], data["all_lines_id"])

    def build_kg_cg(self, kg_path: str | Path):
        with _utf8_open():
            data = self.t2c._kg2CG_(str(kg_path))
        return self.cg_mod.data(data["triples"], data["entities_2_line"], data["all_lines_id"])

    def build_tkg_cg(self, tkg_path: str | Path):
        with _utf8_open():
            data = self.t2c._temp2CG_(str(tkg_path))
        return self.cg_mod.data(
            data["triples"], data["entities_2_line"], data["all_lines_id"], if_temp=True
        )

    # ----------------------------------------------------------- execution
    def execute(
        self,
        cg_obj,
        queries: Sequence[str],
        target_type: Optional[str] = None,
        question: str = "",
        align_target_type: bool = True,
    ) -> Dict[str, Any]:
        """Execute a list of LLM-query strings with the real TrustUQA engine."""
        if not queries:
            raise ExecutionError("empty query list")
        queries = [q.strip() for q in queries if q and q.strip()]
        if not queries:
            raise ExecutionError("empty query list")
        for q in queries:
            m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(", q)
            if not m:
                raise ExecutionError(f"malformed query: {q!r}")
            _split_call(m.group(1), cg_obj)

        id_queries = []
        for q in queries:
            id_queries.append(_convert_to_id_query(cg_obj, q))

        tt = target_type
        if tt is not None and align_target_type:
            rels = get_relations(cg_obj)
            if tt not in rels:
                mapped, s = best_match(tt, rels)
                if s >= 0.45:
                    tt = mapped
                else:
                    tt = None  # type: ignore[assignment]

        buf = io.StringIO()
        args = types.SimpleNamespace(model=None, key=None, openai_url=None)
        with contextlib.redirect_stdout(buf):
            res, mid = cg_obj.excute_query(
                args, id_queries, target_type=tt, node_query=list(queries), task=None, question=question
            )
        if res is None and mid is None:
            raise ExecutionError(f"executor returned None; log tail: {buf.getvalue()[-400:]}")
        return {
            "answer": canonical_answer(res),
            "raw_result": res,
            "mid_output": mid,
            "text_queries": list(queries),
            "id_queries": id_queries,
            "target_type": tt,
        }
