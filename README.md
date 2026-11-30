# 🌴 Tāḷegari · ತಾಳೆಗರಿ (local NotebookLM-style RAG)

Stack: FastAPI + embedded Qdrant + SQLite + Ollama (`llama3.1:8b`, `nomic-embed-text`) + Streamlit.

## Run
```powershell
pip install -r requirements.txt
ollama pull llama3.1:8b ; ollama pull nomic-embed-text
python -m uvicorn app.main:app --port 8000      # terminal 1 (API docs: /docs)
python -m streamlit run ui.py                   # terminal 2 (UI)
python -m pytest -q                             # tests (fake models, no Ollama needed)
```
Override settings with env vars, e.g. `RAG_LLM_MODEL=qwen3:4b`, `RAG_DATA_DIR=D:\data`.

## Pipeline
`app/ingestion.py` parse + chunk -> `app/llm.py` embed -> `app/store.py` Qdrant ->
`app/retrieval.py` dense + BM25 + RRF -> `app/rag.py` grounded answer + citations, study guide, quiz.

## Production hooks already in place
- Every chunk/vector carries `owner_id` + `notebook_id`; retrieval filters inside the query.
- `get_current_user` in `app/main.py` is the single stub to replace with OIDC/JWT + roles.
- Upload validation (type, size, dedupe by hash), prompt-injection check, "Not found" fallback.

## Not yet built (next phases)
Reranker, OCR for scanned PDFs, audio overview, real auth/RBAC, PII redaction, guardrail models,
eval harness (Ragas), audit logs, Docker/K8s.
