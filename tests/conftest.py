import os
import tempfile

os.environ["RAG_DATA_DIR"] = tempfile.mkdtemp()

import hashlib  # noqa: E402

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import db, llm, main  # noqa: E402


def fake_embed(texts):
    out = []
    for t in texts:
        v = [0.0] * 64
        for w in t.lower().split():
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1.0
        out.append(v)
    return out


CALLS = []


def fake_chat(msgs, json_mode=False, choice=None):
    CALLS.append(choice)
    return "Mitochondria make ATP [1]."


@pytest.fixture(autouse=True)
def fake_models(monkeypatch):
    CALLS.clear()
    with db.conn() as c:
        c.execute("DELETE FROM llm_connections")
    monkeypatch.setattr(llm, "embed", fake_embed)
    monkeypatch.setattr(llm, "chat", fake_chat)
    monkeypatch.setattr(llm, "list_local_models", lambda: ["llama3.1:8b", "qwen3:4b"])


@pytest.fixture
def client():
    return TestClient(main.app)


def as_user(user):
    main.app.dependency_overrides[main.get_current_user] = lambda: user


@pytest.fixture(autouse=True)
def reset_user():
    yield
    main.app.dependency_overrides.clear()
