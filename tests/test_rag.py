from src.rag import BM25, build_corpus, parse_rewrite_queries, tokenize


def test_tokenize_chinese_and_numbers():
    toks = tokenize("2017 年谁担任首席执行官？")
    assert "2017" in toks
    assert "首席" in toks or "担任" in toks


def test_corpus_sizes_and_unique_ids():
    units = build_corpus()
    ids = [u.id for u in units]
    assert len(ids) == len(set(ids))
    assert sum(u.source == "table" for u in units) == 36
    assert sum(u.source == "kg" for u in units) == len([u for u in units if u.id.startswith("kg:t:")])
    assert sum(u.source == "tkg" for u in units) == 14
    assert len(units) == 36 + 63 + 14


def test_bm25_ranks_relevant_row_first():
    units = build_corpus()
    bm = BM25([u.text for u in units])
    scores = bm.scores("体裁是推理的书有哪些？")
    top_ids = [units[i].id for i in scores.argsort()[::-1][:2]]
    assert set(top_ids) == {"table:books:row:4", "table:books:row:10"}


def test_parse_rewrite_queries():
    txt = "不足。搜索：推理 其他类型\n搜索：推理小说"
    qs = parse_rewrite_queries(txt)
    assert qs == ["推理 其他类型", "推理小说"]
    assert parse_rewrite_queries("足够") == []
