import pytest

from src.openai_compat_client import OpenAICompatClient, normalize_base_url
from src.web_service import DemoService


def test_normalize_base_url():
    assert normalize_base_url("https://api.openai.com/v1/chat/completions") == "https://api.openai.com/v1"
    assert normalize_base_url(" https://api.deepseek.com/v1/ ") == "https://api.deepseek.com/v1"
    assert normalize_base_url("http://127.0.0.1:11434/v1/") == "http://127.0.0.1:11434/v1"


def test_client_requires_key_and_model():
    with pytest.raises(ValueError):
        OpenAICompatClient(api_key="", model="gpt-4o-mini", base_url="https://api.openai.com/v1")
    with pytest.raises(ValueError):
        OpenAICompatClient(api_key="sk-x", model="", base_url="https://api.openai.com/v1")


def test_reasoning_model_empty_content_retries_with_larger_budget(monkeypatch):
    calls = []

    class FakeResp:
        status_code = 200

        def __init__(self, data):
            self._data = data

        def json(self):
            return self._data

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(json["max_tokens"])
        if len(calls) == 1:
            return FakeResp({
                "choices": [{
                    "message": {"content": "", "reasoning_content": "thinking..."},
                    "finish_reason": "length",
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 116},
            })
        return FakeResp({
            "choices": [{"message": {"content": "连接成功"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 90},
        })

    monkeypatch.setattr("src.openai_compat_client.requests.post", fake_post)
    c = OpenAICompatClient(
        api_key="k", model="deepseek-v4.1-flash", base_url="https://opencode.ai/inference/go/openai/v1",
        extra_completion_tokens=100,
    )
    r = c.chat([{"role": "user", "content": "hi"}], max_tokens=16)
    assert r["text"] == "连接成功"
    assert calls == [116, 512]


def test_separate_embedding_endpoint():
    c = OpenAICompatClient(
        api_key="go-key", model="deepseek-v4.1-flash",
        base_url="https://opencode.ai/inference/go/openai/v1",
        embed_model="bge-m3", embed_base_url="http://127.0.0.1:11434/v1/",
        embed_api_key="ollama", session_id="s1",
    )
    assert c.embed_url == "http://127.0.0.1:11434/v1/embeddings"
    assert c._embed_headers()["Authorization"] == "Bearer ollama"
    assert "x-opencode-session" not in c._embed_headers()
    assert c._headers()["Authorization"] == "Bearer go-key"
    assert c._headers()["x-opencode-session"] == "s1"
    d = OpenAICompatClient(api_key="k", model="m", base_url="https://api.openai.com/v1", embed_base_url="", embed_api_key="")
    assert d.embed_url == "https://api.openai.com/v1/embeddings"
    assert d.embed_api_key == "k"


def test_opencode_go_session_header():
    go = OpenAICompatClient(
        api_key="k", model="deepseek-v4.1-flash", base_url="https://opencode.ai/inference/go/openai/v1",
        session_id="sess-test-123",
    )
    h = go._headers()
    assert go.is_opencode_go
    assert h["x-opencode-session"] == "sess-test-123"
    assert "User-Agent" in h and h["User-Agent"]
    other = OpenAICompatClient(
        api_key="k", model="gpt-4o-mini", base_url="https://api.openai.com/v1", session_id="x"
    )
    assert not other.is_opencode_go
    assert "x-opencode-session" not in other._headers()
    # chat completions suffix is normalized away for base URLs too
    go2 = OpenAICompatClient(
        api_key="k", model="m", base_url="https://opencode.ai/inference/go/openai/v1/chat/completions"
    )
    assert go2.chat_url == "https://opencode.ai/inference/go/openai/v1/chat/completions"


@pytest.fixture(scope="module")
def service():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    return DemoService(root)


def test_public_questions(service):
    qs = service.public_questions()
    assert len(qs) == 65
    assert sum(q["source"] == "table" for q in qs) == 27
    assert sum(q["source"] == "kg" for q in qs) == 21
    assert sum(q["source"] == "tkg" for q in qs) == 17
    # answers are not exposed in the public list
    assert "gold_answer" not in qs[0]


def test_smoke_selection_is_stratified(service):
    selected = service._select_smoke_questions(10, "all")
    assert len(selected) == 10
    assert len({q["id"] for q in selected}) == 10
    srcs = {q["source"] for q in selected}
    assert srcs == {"table", "kg", "tkg"}
    cats = {q["category"] for q in selected}
    assert len(cats) >= 6


def test_resolve_custom_question(service):
    q = service._resolve_question(
        {"custom_question": "体裁是科幻的书有哪些？", "custom_source": "table", "custom_source_id": "books"},
        service.q_by_id,
    )
    assert q["id"] == "custom" and q["_benchmark"] is False and q["source_id"] == "books"
    with pytest.raises(ValueError):
        service._resolve_question({"custom_question": ""}, service.q_by_id)
    with pytest.raises(ValueError):
        service._resolve_question({"question_id": "not_exist"}, service.q_by_id)


def test_full_eval_validation(service):
    r = service.start_full_eval({})
    assert r["ok"] is False
    r = service.start_full_eval({"methods": ["TrustUQA-LLM"], "base_url": "https://api.openai.com/v1", "api_key": "", "model": "x"})
    assert r["ok"] is False and "API Key" in r["error"]
    st = service.job_status()
    assert st["ok"] is True and st["status"] in ("idle", "running", "done", "failed")


def test_connection_validation_error(service):
    r = service.test_connection({})
    assert r["ok"] is False and "Base URL" in r["error"]
    r = service.test_connection({"base_url": "https://api.openai.com/v1", "api_key": "", "model": "x"})
    assert r["ok"] is False and "API Key" in r["error"]
