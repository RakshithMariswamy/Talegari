"""Parse -> chunk. Each page/section keeps its number for citations."""
from pathlib import Path

from .config import settings


def parse_file(path: Path) -> list[tuple[int, str]]:
    """Return [(page_number, text)]."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        import fitz

        with fitz.open(path) as doc:
            return [(i + 1, p.get_text()) for i, p in enumerate(doc)]
    if ext == ".docx":
        import docx

        text = "\n".join(p.text for p in docx.Document(str(path)).paragraphs)
        return [(1, text)]
    if ext in (".txt", ".md"):
        return [(1, path.read_text(encoding="utf-8", errors="ignore"))]
    raise ValueError(f"Unsupported file type: {ext}")


def parse_url(url: str) -> list[tuple[int, str]]:
    import trafilatura

    html = trafilatura.fetch_url(url)
    text = trafilatura.extract(html) if html else None
    if not text:
        raise ValueError("Could not extract text from URL")
    return [(1, text)]


def chunk_text(text: str, size: int | None = None, overlap: int | None = None) -> list[str]:
    """Fixed-size sliding window over words, with overlap. Never crosses page boundaries."""
    size = size or settings.chunk_tokens
    overlap = settings.chunk_overlap if overlap is None else overlap
    words = text.split()
    if not words:
        return []
    step = max(1, size - overlap)
    out = []
    for start in range(0, len(words), step):
        piece = words[start:start + size]
        out.append(" ".join(piece))
        if start + size >= len(words):
            break
    return out


def chunk_pages(pages: list[tuple[int, str]]) -> list[tuple[int, str]]:
    return [(pg, c) for pg, t in pages for c in chunk_text(t)]
