import hashlib
import json
from pathlib import Path

from fastapi import BackgroundTasks, Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import db, ingestion, llm, rag, store, vault
from .config import settings

app = FastAPI(title="Talegari", description="Talegari (ತಾಳೆಗರಿ): local NotebookLM-style RAG learning assistant")
db.init_db()


@app.exception_handler(llm.LLMError)
async def llm_error_handler(_, exc: llm.LLMError):
    return JSONResponse(status_code=502, content={"detail": str(exc)})


def get_current_user() -> str:
    """Stub. Production: validate OIDC JWT and return user id + roles."""
    return settings.default_user


def get_notebook(notebook_id: str, user: str) -> dict:
    with db.conn() as c:
        row = c.execute("SELECT * FROM notebooks WHERE id=? AND owner_id=?", (notebook_id, user)).fetchone()
    if not row:
        raise HTTPException(404, "Notebook not found")
    return dict(row)


class NotebookIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)


class UrlIn(BaseModel):
    url: str = Field(pattern=r"^https?://")


class LLMSel(BaseModel):
    """Which chat model to use. connection_id=None means a local Ollama model."""
    connection_id: str | None = None
    model: str | None = Field(default=None, max_length=120)


class ConnectionIn(BaseModel):
    provider: str
    api_key: str = Field(min_length=8, max_length=512)
    label: str | None = Field(default=None, max_length=60)
    base_url: str | None = Field(default=None, pattern=r"^https?://", max_length=300)


class ChatIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    source_ids: list[str] | None = None
    stream: bool = False
    llm_choice: LLMSel | None = None


def _conn_row(cid: str, user: str) -> dict:
    with db.conn() as c:
        row = c.execute("SELECT * FROM llm_connections WHERE id=? AND owner_id=?", (cid, user)).fetchone()
    if not row:
        raise HTTPException(404, "Connection not found")
    return dict(row)


def resolve_choice(user: str, sel: LLMSel | None) -> llm.Choice:
    if not sel or not sel.connection_id:
        return llm.Choice("ollama", sel.model if sel and sel.model else None)
    row = _conn_row(sel.connection_id, user)
    models = json.loads(row["models_json"] or "[]")
    model = sel.model or (models[0] if models else None)
    if not model:
        raise HTTPException(422, "Select a model for this connection")
    try:
        key = vault.decrypt(row["api_key_enc"])
    except ValueError as e:
        raise HTTPException(409, str(e)) from None
    return llm.Choice(row["provider"], model, key, row["base_url"])


def _public(row: dict) -> dict:
    return {"id": row["id"], "provider": row["provider"], "provider_label": llm.PROVIDERS[row["provider"]]["label"],
            "label": row["label"], "key_hint": row["key_hint"], "base_url": row["base_url"],
            "models": json.loads(row["models_json"] or "[]"), "created_at": row["created_at"]}


@app.get("/llm/providers")
def llm_providers():
    return [{"id": k, "label": v["label"], "needs_base_url": v["base_url"] is None}
            for k, v in llm.PROVIDERS.items() if k != "ollama"]


@app.get("/llm/options")
def llm_options(user: str = Depends(get_current_user)):
    """Everything the user can pick from: local models + their connected frontier providers."""
    with db.conn() as c:
        rows = [dict(r) for r in c.execute(
            "SELECT * FROM llm_connections WHERE owner_id=? ORDER BY created_at", (user,))]
    local = llm.list_local_models()
    return {"local": {"models": local, "default": settings.llm_model, "available": bool(local)},
            "connections": [_public(r) for r in rows]}


@app.post("/llm/connections")
def connect_llm(body: ConnectionIn, user: str = Depends(get_current_user)):
    if body.provider not in llm.PROVIDERS or body.provider == "ollama":
        raise HTTPException(422, "Unsupported provider")
    if body.provider == "openai_compatible" and not body.base_url:
        raise HTTPException(422, "Base URL is required for a custom endpoint")
    key = body.api_key.strip()
    models = llm.list_models(llm.Choice(body.provider, None, key, body.base_url))  # validates the key
    if not models:
        raise HTTPException(400, "Connected, but no chat models were returned for this key")
    cid = db.new_id()
    label = body.label or llm.PROVIDERS[body.provider]["label"]
    with db.conn() as c:
        c.execute("INSERT INTO llm_connections VALUES(?,?,?,?,?,?,?,?,?)",
                  (cid, user, body.provider, label, vault.encrypt(key), vault.mask(key),
                   body.base_url, json.dumps(models), db.now()))
    return _public(_conn_row(cid, user))


@app.post("/llm/connections/{cid}/refresh")
def refresh_connection(cid: str, user: str = Depends(get_current_user)):
    choice = resolve_choice(user, LLMSel(connection_id=cid, model="-"))
    models = llm.list_models(llm.Choice(choice.provider, None, choice.api_key, choice.base_url))
    with db.conn() as c:
        c.execute("UPDATE llm_connections SET models_json=? WHERE id=? AND owner_id=?",
                  (json.dumps(models), cid, user))
    return _public(_conn_row(cid, user))


@app.delete("/llm/connections/{cid}")
def disconnect_llm(cid: str, user: str = Depends(get_current_user)):
    _conn_row(cid, user)
    with db.conn() as c:
        c.execute("DELETE FROM llm_connections WHERE id=? AND owner_id=?", (cid, user))
    return {"deleted": cid}


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/notebooks")
def create_notebook(body: NotebookIn, user: str = Depends(get_current_user)):
    nid = db.new_id()
    with db.conn() as c:
        c.execute("INSERT INTO notebooks VALUES(?,?,?,?)", (nid, user, body.name, db.now()))
    return {"id": nid, "name": body.name}


@app.get("/notebooks")
def list_notebooks(user: str = Depends(get_current_user)):
    with db.conn() as c:
        return [dict(r) for r in c.execute(
            "SELECT * FROM notebooks WHERE owner_id=? ORDER BY created_at DESC", (user,))]


@app.delete("/notebooks/{nid}")
def delete_notebook(nid: str, user: str = Depends(get_current_user)):
    get_notebook(nid, user)
    with db.conn() as c:
        ids = [r["id"] for r in c.execute("SELECT id FROM sources WHERE notebook_id=?", (nid,))]
        for t in ("chunks", "sources", "messages"):
            c.execute(f"DELETE FROM {t} WHERE notebook_id=?", (nid,))
        c.execute("DELETE FROM notebooks WHERE id=?", (nid,))
    for sid in ids:
        store.delete_source(sid)
    return {"deleted": nid}


def _ingest(source_id: str, notebook_id: str, owner: str, name: str, path: Path | None, url: str | None):
    try:
        pages = ingestion.parse_url(url) if url else ingestion.parse_file(path)
        chunks = ingestion.chunk_pages(pages)
        if not chunks:
            raise ValueError("No extractable text (scanned PDF? OCR not enabled yet)")
        rows = [{"id": db.new_id(), "source_id": source_id, "notebook_id": notebook_id,
                 "owner_id": owner, "source_name": name, "page": pg, "idx": i, "text": t}
                for i, (pg, t) in enumerate(chunks)]
        vectors = llm.embed([r["text"] for r in rows])
        store.upsert(rows, vectors)
        with db.conn() as c:
            c.executemany("INSERT INTO chunks VALUES(:id,:source_id,:notebook_id,:owner_id,"
                          ":source_name,:page,:idx,:text)", rows)
            c.execute("UPDATE sources SET status='ready' WHERE id=?", (source_id,))
    except Exception as e:
        with db.conn() as c:
            c.execute("UPDATE sources SET status='failed', error=? WHERE id=?", (str(e)[:300], source_id))


def _register(nid, user, name, kind, digest) -> str:
    with db.conn() as c:
        if digest and c.execute("SELECT 1 FROM sources WHERE notebook_id=? AND sha256=? AND status!='failed'",
                                (nid, digest)).fetchone():
            raise HTTPException(409, "This file is already in the notebook")
        sid = db.new_id()
        c.execute("INSERT INTO sources VALUES(?,?,?,?,?,?,?,?,?)",
                  (sid, nid, user, name, kind, digest, "processing", None, db.now()))
    return sid


@app.post("/notebooks/{nid}/sources/file")
async def add_file(nid: str, bg: BackgroundTasks, file: UploadFile = File(...),
                   user: str = Depends(get_current_user)):
    get_notebook(nid, user)
    name = Path(file.filename or "upload").name  # strip any path components
    ext = Path(name).suffix.lower()
    if ext not in settings.allowed_ext:
        raise HTTPException(415, f"Allowed types: {', '.join(settings.allowed_ext)}")
    data = await file.read()
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, "File too large")
    sid = _register(nid, user, name, ext.lstrip("."), hashlib.sha256(data).hexdigest())
    path = settings.data_dir / "uploads" / f"{sid}{ext}"
    path.write_bytes(data)
    bg.add_task(_ingest, sid, nid, user, name, path, None)
    return {"id": sid, "status": "processing"}


@app.post("/notebooks/{nid}/sources/url")
def add_url(nid: str, body: UrlIn, bg: BackgroundTasks, user: str = Depends(get_current_user)):
    get_notebook(nid, user)
    sid = _register(nid, user, body.url, "url", hashlib.sha256(body.url.encode()).hexdigest())
    bg.add_task(_ingest, sid, nid, user, body.url, None, body.url)
    return {"id": sid, "status": "processing"}


@app.get("/notebooks/{nid}/sources")
def list_sources(nid: str, user: str = Depends(get_current_user)):
    get_notebook(nid, user)
    with db.conn() as c:
        return [dict(r) for r in c.execute(
            "SELECT id,name,kind,status,error,created_at FROM sources WHERE notebook_id=? AND owner_id=?",
            (nid, user))]


@app.delete("/notebooks/{nid}/sources/{sid}")
def delete_source(nid: str, sid: str, user: str = Depends(get_current_user)):
    get_notebook(nid, user)
    with db.conn() as c:
        c.execute("DELETE FROM chunks WHERE source_id=? AND notebook_id=? AND owner_id=?", (sid, nid, user))
        c.execute("DELETE FROM sources WHERE id=? AND notebook_id=? AND owner_id=?", (sid, nid, user))
    store.delete_source(sid)
    return {"deleted": sid}


def _history(nid, user):
    with db.conn() as c:
        rows = c.execute("SELECT role,content FROM messages WHERE notebook_id=? AND owner_id=? "
                         "ORDER BY id DESC LIMIT 6", (nid, user)).fetchall()
    return [dict(r) for r in reversed(rows)]


def _save(nid, user, role, content):
    with db.conn() as c:
        c.execute("INSERT INTO messages(notebook_id,owner_id,role,content,created_at) VALUES(?,?,?,?,?)",
                  (nid, user, role, content, db.now()))


@app.get("/notebooks/{nid}/messages")
def list_messages(nid: str, user: str = Depends(get_current_user)):
    get_notebook(nid, user)
    with db.conn() as c:
        return [dict(r) for r in c.execute(
            "SELECT role,content,created_at FROM messages WHERE notebook_id=? AND owner_id=? ORDER BY id",
            (nid, user))]


@app.post("/notebooks/{nid}/chat")
def chat(nid: str, body: ChatIn, user: str = Depends(get_current_user)):
    get_notebook(nid, user)
    choice = resolve_choice(user, body.llm_choice)
    hist = _history(nid, user)
    if body.stream:
        def gen():
            parts = []
            for tok in rag.answer_stream(body.question, nid, user, hist, body.source_ids, choice):
                parts.append(tok)
                yield json.dumps({"token": tok}) + "\n"
            _save(nid, user, "user", body.question)
            _save(nid, user, "assistant", "".join(parts))
        return StreamingResponse(gen(), media_type="application/x-ndjson")
    res = rag.answer(body.question, nid, user, hist, body.source_ids, choice)
    _save(nid, user, "user", body.question)
    _save(nid, user, "assistant", res["answer"])
    return res


@app.post("/notebooks/{nid}/summary")
def summary(nid: str, sel: LLMSel | None = None, user: str = Depends(get_current_user)):
    get_notebook(nid, user)
    return rag.summarize(nid, user, choice=resolve_choice(user, sel))


@app.post("/notebooks/{nid}/quiz")
def make_quiz(nid: str, n: int = 5, sel: LLMSel | None = None, user: str = Depends(get_current_user)):
    get_notebook(nid, user)
    return rag.quiz(nid, user, max(1, min(n, 15)), choice=resolve_choice(user, sel))
