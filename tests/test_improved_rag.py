import json
from pathlib import Path

from src.improved_rag import (
    SourceRouter,
    parse_rerank_selection,
    parse_subqueries,
    render_table_markdown,
)
from src.rag import build_corpus
from src.trustuqa_agent import KG_EXAMPLES, TABLE_EXAMPLES, TKG_EXAMPLES, TrustUQAAgent

ROOT = Path(__file__).resolve().parents[1]


def test_source_router_all_benchmark_questions():
    router = SourceRouter(ROOT)
    questions = json.loads((ROOT / "data" / "benchmark" / "questions.json").read_text(encoding="utf-8"))
    ok = 0
    for q in questions:
        source, table = router.route(q["question"])
        if q["source"] == "table":
            assert source == "table" and table == q["source_id"], q["id"]
        else:
            assert source == q["source"], q["id"]
        ok += 1
    assert ok == 65


def test_render_table_markdown():
    md = render_table_markdown("books")
    lines = md.strip().splitlines()
    assert "完整的书籍表" in lines[0]
    # title + header + separator + 12 rows
    assert len(lines) == 1 + 2 + 12
    assert "书名" in lines[1] and "体裁" in lines[1]


def test_parse_rerank_selection():
    assert parse_rerank_selection("3, 7, 1", 20)[0] == [3, 7, 1]
    assert parse_rerank_selection("资料：[2] 和 [5] 最相关", 20)[0] == [2, 5]
    assert parse_rerank_selection("无", 20) == ([], "none")
    assert parse_rerank_selection("完全看不懂", 20) == ([], "fail")
    assert parse_rerank_selection("1,1,2", 20)[0] == [1, 2]


def test_parse_subqueries():
    assert parse_subqueries("1. 沈知远的导师是谁\n2. 导师的出生地", "orig") == ["沈知远的导师是谁", "导师的出生地"]
    assert parse_subqueries("", "orig question") == ["orig question"]
    assert parse_subqueries("\n\n", "orig") == ["orig"]
    assert len(parse_subqueries("a\nb\nc\nd\ne", "orig")) == 3


def test_router_distinguishes_table_kg_tkg():
    router = SourceRouter(ROOT)
    assert router.route("体裁是推理的书有哪些？") == ("table", "books")
    assert router.route("陈一鸣的导师就读于哪所大学？") == ("kg", None)
    assert router.route("2017 年谁担任首席执行官？") == ("tkg", None)
    assert len(build_corpus()) == 113


def test_demo_count_truncates_prompt_examples():
    assert len(TABLE_EXAMPLES) == 8
    assert len(KG_EXAMPLES) == 8
    assert len(TKG_EXAMPLES) == 8
    questions = json.loads((ROOT / "data" / "benchmark" / "questions.json").read_text(encoding="utf-8"))
    q = {x["id"]: x for x in questions}
    agent = TrustUQAAgent(None, None, demo_count=2)  # type: ignore[arg-type]
    agent.prepare(ROOT / "data" / "sources" / "tables", [], [])
    for qid in ["tab_books_01", "kg_01", "tkg_01"]:
        msgs = agent.build_messages(q[qid])
        assert sum(1 for m in msgs if m["role"] == "assistant") == 2
    agent1 = TrustUQAAgent(None, None, demo_count=1)  # type: ignore[arg-type]
    agent1.prepare(ROOT / "data" / "sources" / "tables", [], [])
    for qid in ["tab_books_01", "kg_01", "tkg_01"]:
        assert sum(1 for m in agent1.build_messages(q[qid]) if m["role"] == "assistant") == 1
