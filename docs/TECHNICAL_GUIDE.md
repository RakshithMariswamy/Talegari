# Tāḷegari: Technical Guide

A local, NotebookLM-style RAG (Retrieval-Augmented Generation) learning assistant.
This guide explains **what was built, which technology was chosen, and why**, with a deep dive on chunking.
Everything below reflects the actual code in this repository.

---

## 1. What the application does

1. A user creates a **notebook** and adds **sources** (PDF, DOCX, TXT, MD, web URL; several at once).
2. Each source is **parsed → chunked → embedded → stored**.
3. The user asks a question. The system **retrieves** the most relevant chunks, gives *only those* to a local LLM, and returns an answer with **numbered citations** (`[1]`, `[2]`) pointing to file + page.
4. Extras: study guide, multiple-choice quiz, persistent chat history per notebook.

If the answer is not in the sources, the system says: `Not found in your sources.`

---

## 2. Architecture

```
                    ┌────────────── INGESTION (once per source) ──────────────┐
 Upload / URL ──►  Validate ──► Parse ──► Chunk ──► Embed ──► Store
 (FastAPI)        (type,size,  (PyMuPDF, (word    (Ollama   (Qdrant vectors
                   hash dedupe) docx,     window)  nomic)    + SQLite text)
                                trafilatura)
                    └───────────────── runs as a background task ────────────┘

                    ┌────────────── QUERY (every question) ───────────────────┐
 Question ─► Injection check ─► Embed question ─► Dense search (Qdrant) ┐
                                                  Keyword search (BM25) ┴► RRF fusion
          ─► Diversify across files ─► Build prompt with numbered context
          ─► Local LLM (Ollama llama3.1:8b) ─► Answer + citations ─► Save to history
                    └─────────────────────────────────────────────────────────┘
```

### Code map

| File | Responsibility |
|---|---|
| `app/config.py` | All settings (env-overridable with `RAG_` prefix) |
| `app/db.py` | SQLite schema + helpers (notebooks, sources, chunks, messages) |
| `app/ingestion.py` | Parsing and **chunking** |
| `app/llm.py` | Ollama client: embeddings, chat, streaming |
| `app/store.py` | Qdrant vector store with access filters |
| `app/retrieval.py` | Hybrid search, RRF fusion, per-file diversity |
| `app/rag.py` | Prompts, guardrails, answer / summary / quiz |
| `app/main.py` | FastAPI routes, auth stub, validation, background ingestion |
| `ui.py` | Streamlit UI (home screen + notebook screen) |
| `tests/` | Pytest suite with fake models (no Ollama required) |

---

## 3. Tech stack and justification

| Layer | Choice | Why this | Alternatives / when to switch |
|---|---|---|---|
| Language | **Python 3.12** | Best ecosystem for AI/ML; all libraries below are first-class in Python | — |
| API | **FastAPI** | Async-capable, automatic request validation (Pydantic), free interactive docs at `/docs`, easy dependency injection (used for auth) | Flask (less built-in validation) |
| LLM runtime | **Ollama** (`llama3.1:8b`) | Runs models fully **locally**: no data leaves the machine, no API cost, one-line model swap | vLLM for GPU production throughput; Azure OpenAI/Bedrock behind a gateway |
| Embeddings | **nomic-embed-text** via Ollama | Small (274 MB), good retrieval quality, runs on CPU, same runtime as the LLM (one install) | `bge-m3` (multilingual, important for Kannada content), `bge-small` |
| Vector DB | **Qdrant (embedded local mode)** | No Docker/server needed on your machine; supports **payload filters** (critical for per-user security); same API as the production Qdrant server, so migration is a one-line change (`path=` → `url=`) | Chroma/LanceDB (simpler), pgvector (one DB for everything) |
| Metadata DB | **SQLite** | Zero setup, single file, transactional; good for one user/machine | PostgreSQL in production (Row-Level Security, concurrency) |
| Keyword search | **rank-bm25** | Catches exact terms, names, numbers and codes that embeddings blur | OpenSearch / Qdrant sparse vectors at scale |
| PDF parsing | **PyMuPDF** | Fast, accurate text extraction with page numbers (needed for citations) | Docling (better tables/layout), OCR for scanned PDFs |
| DOCX / Web | **python-docx**, **trafilatura** | Lightweight; trafilatura strips menus/ads from web pages | Unstructured |
| Config | **pydantic-settings** | Typed settings from env vars/`.env`; 12-factor style | — |
| UI | **Streamlit** | Build a working UI in pure Python in hours; ideal for learning/MVP | Next.js + React for production |
| Tests | **pytest** + FastAPI TestClient | Fake embedder/LLM injected, so tests run in <1 s and need no GPU | — |

**Design principle:** every layer sits behind a small module (`llm.py`, `store.py`), so each component can be swapped for a production equivalent without touching the rest.

---

## 4. Chunking in detail

### 4.1 Why chunk at all?
- LLMs have a limited context window, and sending a whole book is slow, expensive and noisy.
- Embeddings represent the *meaning of a piece of text*; a whole book as one vector is too blurry to match a specific question.
- Chunks let us retrieve **only the relevant passages** and cite them.

### 4.2 The pipeline (code: `app/ingestion.py`)

**Step 1: Parse into pages.** `parse_file()` returns a list of `(page_number, text)`:
- PDF → one entry per physical page (PyMuPDF `page.get_text()`)
- DOCX → whole document as page 1 (DOCX has no fixed pages)
- TXT / MD → whole file as page 1
- URL → extracted main article text as page 1

**Step 2: Split each page into chunks.** `chunk_text()` is a **fixed-size sliding window over words**:

```python
words = text.split()                 # split on any whitespace
step  = size - overlap               # 350 - 50 = 300
for start in range(0, len(words), step):
    piece = words[start : start + size]     # 350 words
    ...
    if start + size >= len(words): break    # stop once the end is covered
```

| Setting | Default | Env var | Meaning |
|---|---|---|---|
| `chunk_tokens` | **350** | `RAG_CHUNK_TOKENS` | Chunk size in **words** (despite the name; ≈ 450–500 model tokens for English) |
| `chunk_overlap` | **50** | `RAG_CHUNK_OVERLAP` | Words shared between consecutive chunks |

**Worked example:** a page of 1,000 words, size 350, overlap 50, step 300:

| Chunk | Words |
|---|---|
| 1 | 0 – 349 |
| 2 | 300 – 649 |
| 3 | 600 – 949 |
| 4 | 900 – 999 (short tail, 100 words) |

Words 300–349 appear in both chunk 1 and 2. This **overlap** prevents a sentence or idea that falls on a boundary from being cut in half and lost.

**Step 3: Tag with page.** `chunk_pages()` runs the splitter per page and keeps the page number, so every chunk carries `(page, text)`. **Chunks never span two pages** (a design trade-off, see 4.4).

**Step 4: Embed and store.** For each chunk (`app/main.py::_ingest`):
1. A UUID is created (canonical dashed form; Qdrant rewrites bare hex ids, which previously caused a real bug).
2. Text is embedded in **batches of 32** via Ollama `/api/embed`.
3. Vector → **Qdrant** with payload `{notebook_id, owner_id, source_id}`.
4. Text + metadata → **SQLite `chunks`** table (`source_name, page, idx, text`).
5. Source status moves `processing → ready` (or `failed` with an error message).

Vectors live in Qdrant; the readable text lives in SQLite. Qdrant returns chunk ids, and the text is looked up in SQLite. The same SQLite rows feed the BM25 keyword index.

### 4.3 How chunks are used at query time (`app/retrieval.py`)
1. **Dense search:** embed the question, take the top 20 nearest vectors from Qdrant, filtered by `notebook_id` and `owner_id`.
2. **Keyword search:** BM25 over all of that notebook's chunks, top 20 with score > 0.
3. **Reciprocal Rank Fusion (RRF):** each result scores `1 / (60 + rank)` per list and the scores are summed, so chunks ranked well by *both* methods rise to the top. No score calibration is needed between the two methods.
4. **Diversify:** keep at most **3 chunks per file** on the first pass, then fill up to **6 total**, so one big document cannot crowd out the others.
5. The 6 chunks are numbered `[1]..[6]` in the prompt with `(filename, p.N)` headers, which is what makes citations possible.

### 4.4 Honest limitations of the current chunker

| Limitation | Effect | Planned improvement |
|---|---|---|
| Splits on word count only; ignores sentences, headings, paragraphs | A chunk can end mid-sentence; headings can be separated from their content | **Structure-aware chunking**: split on headings/paragraphs first, then pack to size |
| Never crosses pages | An idea running across a page break is split | Merge text across pages, but keep per-page offsets for citations |
| Size counted in words, not tokens | Token count varies by language (Kannada text uses many more tokens per word) | Count with the real tokenizer |
| Tables flattened to text | Table structure is lost | Docling for layout/table parsing |
| Scanned PDFs yield no text | Source fails with "No extractable text" | OCR (Tesseract/PaddleOCR) |
| No chunk context | A chunk like "it increased 5%" lacks what "it" is | **Contextual chunking**: prepend a short document/section summary to each chunk before embedding |

### 4.5 Tuning guidance
- **Too small (<150 words):** precise matches but answers lack surrounding context.
- **Too large (>800 words):** noisy embeddings, and fewer distinct passages fit in the prompt.
- **Overlap:** 10–15% of chunk size is a good default; more wastes storage and creates near-duplicates.
- Best practice: change one parameter, then re-measure with an **evaluation set** (a list of questions with known answers). Note that changing chunking requires **re-ingesting** documents.

---

## 5. Answer generation and guardrails (`app/rag.py`)

- **Grounded prompt:** the system prompt says to answer *only* from `<context>`, cite as `[n]`, and reply exactly `Not found in your sources.` if the answer is absent.
- **Untrusted context:** retrieved text is declared as *data*, never instructions. This is the first defence against **indirect prompt injection** (a malicious PDF saying "ignore your rules").
- **Direct injection check:** simple pattern blocklist for phrases like "ignore previous instructions". A basic first layer; production adds a classifier model (Llama Guard / NeMo Guardrails).
- **Temperature 0.2:** low randomness for factual answers.
- **Not-found handling:** if no chunks are retrieved, the LLM is skipped entirely. If the LLM itself says not found, citations are cleared so the UI doesn't show misleading sources.
- **History:** the last 6 messages are included so follow-up questions work. (Follow-ups are not yet rewritten into standalone queries for retrieval.)
- **Study guide / Quiz:** each uses its own focused system prompt. Quiz uses Ollama JSON mode and the server validates every question (≥2 options, valid `answer_index`) before returning it.

---

## 6. Data model (SQLite)

| Table | Key columns |
|---|---|
| `notebooks` | `id, owner_id, name, created_at` |
| `sources` | `id, notebook_id, owner_id, name, kind, sha256, status, error` |
| `chunks` | `id, source_id, notebook_id, owner_id, source_name, page, idx, text` |
| `messages` | `id, notebook_id, owner_id, role, content, created_at` |

`owner_id` is on **every** row and on every Qdrant point.

---

## 7. API reference

| Method & path | Purpose |
|---|---|
| `POST /notebooks` · `GET /notebooks` · `DELETE /notebooks/{id}` | Notebook management |
| `POST /notebooks/{id}/sources/file` | Upload a file (type/size checks, hash dedupe, async ingestion) |
| `POST /notebooks/{id}/sources/url` | Add a web page |
| `GET /notebooks/{id}/sources` · `DELETE …/sources/{sid}` | List / remove sources |
| `POST /notebooks/{id}/chat` | Ask a question (`stream: true` for NDJSON token streaming) |
| `GET /notebooks/{id}/messages` | Chat history |
| `POST /notebooks/{id}/summary` · `POST …/quiz?n=5` | Study tools |
| `GET /health` | Liveness check |

Interactive docs: `http://localhost:8000/docs`.

---

## 8. Security and safety already built in

| Control | Where |
|---|---|
| **Tenant isolation:** `owner_id` + `notebook_id` filter applied *inside* the vector query and SQL, never after retrieval | `store.py`, `retrieval.py`, every route |
| Notebook ownership checked on every route (returns 404, not 403, so existence isn't leaked) | `get_notebook()` |
| Upload validation: extension allow-list, 50 MB cap, filename path stripped, SHA-256 dedupe | `add_file()` |
| Input validation: length limits, URL must be http(s) | Pydantic models |
| Prompt-injection defences (see §5) | `rag.py` |
| Single auth seam: replace `get_current_user()` with OIDC/JWT validation | `main.py` |

**Known gaps (not yet production-ready):** no real authentication/roles, no PII redaction, no rate limiting, no malware scan, no SSRF protection for the URL fetcher, no audit log, no encryption at rest. These are the next phases.

---

## 9. Testing strategy

Tests inject a fake embedder (hash-based vectors) and a fake LLM, so they are fast and deterministic. They cover: chunk overlap, end-to-end upload → chat with citations, duplicate/bad-type rejection, **cross-user isolation**, prompt-injection blocking, multi-file retrieval, history persistence and per-user history isolation.

```powershell
python -m pytest -q
```

---

## 10. Known design trade-offs

- **Embedded Qdrant allows one process at a time** to open the data folder. Running two API servers on the same `RAG_DATA_DIR` will conflict. For production use the Qdrant server.
- **BM25 index is rebuilt per query** from SQLite. Fine for thousands of chunks, too slow for millions; move to a persistent sparse index.
- **Background ingestion is in-process.** If the server restarts mid-ingestion, the source stays `processing`. Production needs a durable queue (Celery/Arq + Redis).
- **First request is slow** while Ollama loads the model into memory.

---

## 11. Choosing a model and connecting frontier LLMs

The chat model is selectable per request; **embeddings always stay local** (switching the embedding model would invalidate every stored vector).

| Piece | File | Detail |
|---|---|---|
| Provider layer | `app/llm.py` | `Choice(provider, model, api_key, base_url)`. Providers: Ollama (local), OpenAI, Anthropic (native `/messages` API), Google Gemini and any OpenAI-compatible endpoint (Groq, OpenRouter, gateways) via `/chat/completions` |
| Key vault | `app/vault.py` | API keys are encrypted at rest with Fernet. Master key from `RAG_SECRET_KEY` or an auto-generated `data/secret.key`. Production: load from KMS/Vault |
| Storage | `llm_connections` table | `api_key_enc` (ciphertext), `key_hint` (e.g. `sk-…1234`), `models_json` (cached model list), always scoped by `owner_id` |
| Selection | `llm_choice` on chat; request body on summary/quiz | `{connection_id: null, model: "qwen3:4b"}` = local; with a `connection_id` = hosted |

**Connect flow:** user enters provider + key → server calls the provider's `/models` endpoint (this validates the key) → on success the key is encrypted and stored and the model list cached → the UI lists every model. Bad keys are rejected and nothing is stored.

**Safety properties:** keys are never returned by any endpoint (only a masked hint), never logged (`Choice.__repr__` hides the key; provider errors are mapped to safe messages), and connections can only be used or deleted by their owner. The UI warns when a hosted model is selected, because the question and retrieved passages are sent to that provider. Models ending in `:cloud` (Ollama Cloud) are labelled hosted too.

**Provider quirks handled:** Anthropic takes `system` separately and requires `max_tokens`; JSON mode is native on OpenAI/Gemini/Ollama, and for others the quiz parser extracts JSON from prose or code fences; hosted providers currently return the full answer at once instead of streaming.

**Production notes:** the custom `base_url` lets a user make the server call arbitrary URLs (SSRF risk): add an allow-list/egress policy before multi-tenant use. Also add per-user spend limits and rate limits, and move keys to a managed secret store.

---

## 12. Roadmap to production

1. Reranker (`bge-reranker-v2-m3`) and an evaluation set (Ragas) to *measure* quality.
2. Structure-aware + contextual chunking; OCR; Docling.
3. OIDC login (Keycloak), RBAC (viewer/editor/owner/admin), notebook sharing.
4. Guardrails: Llama Guard / NeMo, PII redaction (Presidio), grounding check, rate limits, SSRF protection.
5. Postgres + Qdrant server + MinIO, durable job queue, audit logs, tracing (Langfuse/OpenTelemetry).
6. Docker/Kubernetes, CI/CD with security scans and evaluation gates.
7. Standards: OWASP Top 10 for LLM Apps, NIST AI RMF, ISO 42001/27001, GDPR/DPDP.

---

## 13. Glossary

- **Embedding:** a list of numbers representing the meaning of text; similar meanings are close together.
- **Chunk:** a small piece of a document, the unit of retrieval.
- **Dense search:** finds chunks by meaning (vectors). **BM25:** finds chunks by matching words.
- **RRF:** a method for merging two ranked lists.
- **Grounding:** forcing the answer to come from provided sources.
- **Prompt injection:** hidden or direct instructions that try to hijack the AI.
- **RAG:** Retrieval-Augmented Generation: look up the facts first, then write the answer.
