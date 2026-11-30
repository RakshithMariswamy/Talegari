"""Vector store (embedded Qdrant). Every point carries owner/notebook for access filtering."""
from qdrant_client import QdrantClient, models

from .config import settings

COLLECTION = "chunks"
_client: QdrantClient | None = None


def client() -> QdrantClient:
    global _client
    if _client is None:
        _client = QdrantClient(path=str(settings.data_dir / "qdrant"))
    return _client


def ensure_collection(dim: int):
    c = client()
    if not c.collection_exists(COLLECTION):
        c.create_collection(COLLECTION, vectors_config=models.VectorParams(
            size=dim, distance=models.Distance.COSINE))


def upsert(rows: list[dict], vectors: list[list[float]]):
    ensure_collection(len(vectors[0]))
    points = [models.PointStruct(id=r["id"], vector=v, payload={
        "notebook_id": r["notebook_id"], "owner_id": r["owner_id"], "source_id": r["source_id"],
    }) for r, v in zip(rows, vectors)]
    client().upsert(COLLECTION, points=points)


def _filter(notebook_id: str, owner_id: str, source_ids: list[str] | None = None):
    must = [
        models.FieldCondition(key="notebook_id", match=models.MatchValue(value=notebook_id)),
        models.FieldCondition(key="owner_id", match=models.MatchValue(value=owner_id)),
    ]
    if source_ids:
        must.append(models.FieldCondition(key="source_id", match=models.MatchAny(any=source_ids)))
    return models.Filter(must=must)


def search(vector, notebook_id, owner_id, limit, source_ids=None) -> list[str]:
    c = client()
    if not c.collection_exists(COLLECTION):
        return []
    res = c.query_points(COLLECTION, query=vector, limit=limit,
                         query_filter=_filter(notebook_id, owner_id, source_ids))
    return [str(p.id) for p in res.points]


def delete_source(source_id: str):
    c = client()
    if c.collection_exists(COLLECTION):
        c.delete(COLLECTION, points_selector=models.FilterSelector(filter=models.Filter(must=[
            models.FieldCondition(key="source_id", match=models.MatchValue(value=source_id))])))
