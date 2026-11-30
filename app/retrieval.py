"""Hybrid retrieval: dense (Qdrant) + BM25 (keyword), fused with Reciprocal Rank Fusion."""
import re

from rank_bm25 import BM25Okapi

from . import db, llm, store
from .config import settings


def _tok(s: str) -> list[str]:
    return re.findall(r"\w+", s.lower())


def _rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking):
            scores[cid] = scores.get(cid, 0) + 1 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


def retrieve(query: str, notebook_id: str, owner_id: str, source_ids: list[str] | None = None) -> list[dict]:
    with db.conn() as c:
        rows = c.execute("SELECT * FROM chunks WHERE notebook_id=? AND owner_id=?",
                         (notebook_id, owner_id)).fetchall()
    if source_ids:
        rows = [r for r in rows if r["source_id"] in source_ids]
    if not rows:
        return []
    by_id = {r["id"]: dict(r) for r in rows}

    dense = store.search(llm.embed([query])[0], notebook_id, owner_id,
                         settings.top_k_candidates, source_ids)
    bm25 = BM25Okapi([_tok(r["text"]) for r in rows])
    scores = bm25.get_scores(_tok(query))
    order = sorted(range(len(rows)), key=lambda i: scores[i], reverse=True)
    keyword = [rows[i]["id"] for i in order[:settings.top_k_candidates] if scores[i] > 0]

    fused = [i for i in _rrf([dense, keyword]) if i in by_id]
    return _diversify([by_id[i] for i in fused], settings.top_k_final, per_source=3)


def _diversify(ranked: list[dict], limit: int, per_source: int) -> list[dict]:
    """Cap chunks per source on the first pass so multi-file notebooks draw from every file."""
    picked, counts = [], {}
    for c in ranked:
        if counts.get(c["source_id"], 0) < per_source and len(picked) < limit:
            picked.append(c)
            counts[c["source_id"]] = counts.get(c["source_id"], 0) + 1
    for c in ranked:
        if len(picked) >= limit:
            break
        if c not in picked:
            picked.append(c)
    return picked
