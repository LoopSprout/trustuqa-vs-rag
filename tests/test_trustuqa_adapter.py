import json
from pathlib import Path

import pytest

from src.metrics import evaluate_answer
from src.trustuqa_adapter import ExecutionError, TrustUQAAdapter, canonical_answer

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def env():
    adapter = TrustUQAAdapter(ROOT / "vendor" / "trustuqa_core")
    cgs = {}
    for name in ["books", "employees", "movies"]:
        cgs[f"table:{name}"] = adapter.build_table_cg(ROOT / "data" / "sources" / "tables" / f"{name}.tsv")
    cgs["kg"] = adapter.build_kg_cg(ROOT / "data" / "sources" / "kg.txt")
    cgs["tkg"] = adapter.build_tkg_cg(ROOT / "data" / "sources" / "tkg.txt")
    questions = json.loads((ROOT / "data" / "benchmark" / "questions.json").read_text(encoding="utf-8"))
    return adapter, cgs, questions


def test_all_gold_queries_execute(env):
    adapter, cgs, questions = env
    n = 0
    for q in questions:
        if not q["answerable"]:
            continue
        key = f"table:{q['source_id']}" if q["source"] == "table" else q["source"]
        res = adapter.execute(cgs[key], q["gold_queries"], target_type=q["target_type"], question=q["question"])
        ev = evaluate_answer(q, res["answer"])
        assert ev["correct"], (q["id"], res["answer"], q["gold_answer"])
        n += 1
    assert n == 57


def test_missing_numeric_node_does_not_fuzzy_align(env):
    adapter, cgs, _ = env
    with pytest.raises(ExecutionError):
        adapter.execute(
            cgs["tkg"],
            ["get_information(relation='担任', tail_entity='财务总监', key='time', value='2013')"],
            target_type=None,
        )


def test_unknown_function_detected(env):
    adapter, cgs, _ = env
    from src.trustuqa_adapter import UnsupportedFunction

    with pytest.raises(UnsupportedFunction):
        adapter.execute(cgs["kg"], ["compare(x='1', y='2')"])


def test_canonical_answer():
    assert canonical_answer(3.0) == ["3"]
    assert canonical_answer({"[line_2]", "[line_3]"}) == ["[line_2]", "[line_3]"]
