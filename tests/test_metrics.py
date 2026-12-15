from src.metrics import (
    evaluate_answer,
    is_refusal,
    mcnemar_exact,
    paired_bootstrap_diff,
    retrieval_metrics,
    split_prediction,
)


def q_set():
    return {"gold_type": "set", "gold_answer": ["雾港迷踪", "银月谜案"], "numeric_tol": 0}


def q_num(tol=0.05):
    return {"gold_type": "number", "gold_answer": ["360.58"], "numeric_tol": tol}


def q_unans():
    return {"gold_type": "unanswerable", "gold_answer": ["无法回答"], "numeric_tol": 0}


def test_split_prediction():
    assert split_prediction("雾港迷踪、银月谜案") == ["雾港迷踪", "银月谜案"]
    assert split_prediction("答案：A, B") == ["A", "B"]
    assert split_prediction(["A、B", "C"]) == ["A", "B", "C"]


def test_evaluate_set_order_insensitive():
    assert evaluate_answer(q_set(), "银月谜案、雾港迷踪")["correct"]
    assert evaluate_answer(q_set(), ["雾港迷踪", "银月谜案"])["correct"]
    assert not evaluate_answer(q_set(), "雾港迷踪")["correct"]


def test_evaluate_number_tolerance_and_units():
    assert evaluate_answer(q_num(), "平均页数是 360.583333 页")["correct"]
    assert not evaluate_answer(q_num(), "354")["correct"]


def test_unanswerable():
    assert evaluate_answer(q_unans(), "无法回答")["correct"]
    assert not evaluate_answer(q_unans(), "沈知远")["correct"]
    assert is_refusal("资料不足，无法回答")


def test_retrieval_metrics():
    m = retrieval_metrics(["a", "x", "b", "y"], {"a", "b"}, k=3)
    assert m["recall"] == 1.0
    assert m["precision"] == 2 / 3
    assert m["hit"] == 1.0
    assert m["mrr"] == 1.0
    assert m["complete"] == 1.0


def test_statistics():
    mc = mcnemar_exact([1, 1, 1, 0, 0], [0, 0, 0, 0, 1])
    assert mc["b"] == 3 and mc["c"] == 1
    assert 0 <= mc["p"] <= 1
    d, lo, hi = paired_bootstrap_diff([1, 1, 1, 0], [1, 0, 0, 0], n_boot=500, seed=0)
    assert abs(d - 0.5) < 1e-9 and lo <= d <= hi
