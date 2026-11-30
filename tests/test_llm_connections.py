import sqlite3

import pytest

from app import llm, main
from app.config import settings

from .conftest import CALLS, as_user
from .test_api import DOC, make_nb, upload

KEY = "sk-test-SECRETSECRET1234"


@pytest.fixture
def fake_provider(monkeypatch):
    monkeypatch.setattr(llm, "list_models", lambda c: ["gpt-4o", "gpt-4o-mini"])


def connect(client, **kw):
    body = {"provider": "openai", "api_key": KEY} | kw
    return client.post("/llm/connections", json=body)


def test_connect_encrypts_key_and_never_returns_it(client, fake_provider):
    as_user("alice")
    r = connect(client, label="My OpenAI")
    assert r.status_code == 200
    assert KEY not in r.text and r.json()["key_hint"].endswith("1234")
    assert r.json()["models"] == ["gpt-4o", "gpt-4o-mini"]
    raw = sqlite3.connect(settings.data_dir / "meta.db").execute("SELECT api_key_enc FROM llm_connections").fetchall()
    assert raw and all(KEY not in v[0] for v in raw)
    assert KEY not in client.get("/llm/options").text


def test_options_lists_local_and_connected(client, fake_provider):
    as_user("alice")
    connect(client)
    opts = client.get("/llm/options").json()
    assert opts["local"]["models"] == ["llama3.1:8b", "qwen3:4b"]
    assert opts["connections"][0]["provider"] == "openai"
    as_user("bob")
    assert client.get("/llm/options").json()["connections"] == []


def test_invalid_key_is_rejected_and_not_stored(client, monkeypatch):
    def boom(c):
        raise llm.LLMError("OpenAI: invalid API key or no access to this model.")
    monkeypatch.setattr(llm, "list_models", boom)
    as_user("alice")
    r = connect(client)
    assert r.status_code == 502 and "invalid API key" in r.json()["detail"]
    assert KEY not in r.text
    assert client.get("/llm/options").json()["connections"] == []


def test_chat_uses_selected_connection_and_model(client, fake_provider):
    as_user("alice")
    cid = connect(client).json()["id"]
    nid = make_nb(client)
    upload(client, nid, DOC)
    client.post(f"/notebooks/{nid}/chat", json={"question": "ATP?",
                "llm_choice": {"connection_id": cid, "model": "gpt-4o-mini"}})
    used = CALLS[-1]
    assert (used.provider, used.model, used.api_key) == ("openai", "gpt-4o-mini", KEY)
    client.post(f"/notebooks/{nid}/chat", json={"question": "ATP?", "llm_choice": {"model": "qwen3:4b"}})
    assert (CALLS[-1].provider, CALLS[-1].model) == ("ollama", "qwen3:4b")


def test_cannot_use_or_delete_another_users_connection(client, fake_provider):
    as_user("alice")
    cid = connect(client).json()["id"]
    as_user("bob")
    nid = make_nb(client)
    r = client.post(f"/notebooks/{nid}/chat", json={"question": "hi", "llm_choice": {"connection_id": cid, "model": "gpt-4o"}})
    assert r.status_code == 404
    assert client.delete(f"/llm/connections/{cid}").status_code == 404
    as_user("alice")
    assert client.delete(f"/llm/connections/{cid}").status_code == 200


def test_custom_endpoint_requires_base_url(client, fake_provider):
    as_user("alice")
    assert connect(client, provider="openai_compatible").status_code == 422
    assert connect(client, provider="openai_compatible", base_url="https://api.groq.com/openai/v1").status_code == 200


def test_anthropic_request_shape(monkeypatch):
    seen = {}

    class R:
        status_code = 200
        def json(self): return {"content": [{"type": "text", "text": "hello"}]}

    def fake_request(method, url, provider, **kw):
        seen.update(url=url, **kw)
        return R()

    monkeypatch.undo()  # use the real llm.chat for this unit test
    monkeypatch.setattr(llm, "_request", fake_request)
    out = llm.chat([{"role": "system", "content": "RULES"}, {"role": "user", "content": "q"}],
                   choice=llm.Choice("anthropic", "claude-x", "key-123456789"))
    assert out == "hello" and seen["url"].endswith("/messages")
    assert seen["json"]["system"] == "RULES" and seen["json"]["messages"] == [{"role": "user", "content": "q"}]
    assert seen["headers"]["x-api-key"] == "key-123456789"


def test_choice_repr_hides_key():
    assert "SECRET" not in repr(llm.Choice("openai", "m", "SECRET-KEY-VALUE"))
