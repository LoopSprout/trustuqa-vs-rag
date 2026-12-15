"""Validate that every gold query runs on the real TrustUQA core engine and
that the executor output matches the programmatically computed gold answer."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.trustuqa_adapter import TrustUQAAdapter  # noqa: E402
from src.metrics import evaluate_answer  # noqa: E402


def main() -> int:
    adapter = TrustUQAAdapter(ROOT / "vendor" / "trustuqa_core")
    cgs = {}
    for name in ["books", "employees", "movies"]:
        cgs[f"table:{name}"] = adapter.build_table_cg(ROOT / "data" / "sources" / "tables" / f"{name}.tsv")
    cgs["kg"] = adapter.build_kg_cg(ROOT / "data" / "sources" / "kg.txt")
    cgs["tkg"] = adapter.build_tkg_cg(ROOT / "data" / "sources" / "tkg.txt")

    questions = json.loads((ROOT / "data" / "benchmark" / "questions.json").read_text(encoding="utf-8"))
    n_ok = 0
    failures = []
    for q in questions:
        if not q["answerable"]:
            continue
        key = f"table:{q['source_id']}" if q["source"] == "table" else q["source"]
        try:
            res = adapter.execute(cgs[key], q["gold_queries"], target_type=q["target_type"], question=q["question"])
            ev = evaluate_answer(q, res["answer"])
            if ev["correct"]:
                n_ok += 1
            else:
                failures.append((q["id"], q["question"], q["gold_queries"], q["gold_answer"], res["answer"]))
        except Exception as e:
            failures.append((q["id"], q["question"], q["gold_queries"], q["gold_answer"], f"ERROR: {e!r}"))
    total = sum(1 for q in questions if q["answerable"])
    print(f"gold queries validated: {n_ok}/{total} correct; {len(failures)} failures")
    for f in failures:
        print("FAIL", f)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
