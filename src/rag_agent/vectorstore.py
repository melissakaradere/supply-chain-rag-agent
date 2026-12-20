"""Chroma vector store: loading, chunking, indexing and search."""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import settings

log = logging.getLogger(__name__)

SUPPORTED = {".md", ".txt", ".pdf"}

_store: Chroma | None = None


def get_store(embeddings: Embeddings | None = None, persist_dir: Path | None = None) -> Chroma:
    """Return the persistent Chroma collection (cached)."""
    global _store
    if _store is None or embeddings is not None or persist_dir is not None:
        if embeddings is None:
            from .providers import get_embeddings

            embeddings = get_embeddings()
        _store = Chroma(
            collection_name=settings.collection,
            embedding_function=embeddings,
            persist_directory=str(persist_dir or settings.chroma_dir),
            collection_metadata={"hnsw:space": "cosine"},
        )
    return _store


def load_file(path: Path) -> list[Document]:
    """Load a file into Documents (one per page for PDFs)."""
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return [
            Document(page_content=page.extract_text() or "", metadata={"source": path.name, "page": i + 1})
            for i, page in enumerate(reader.pages)
        ]
    text = path.read_text(encoding="utf-8")
    return [Document(page_content=text, metadata={"source": path.name})]


def split(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    for i, c in enumerate(chunks):
        c.metadata["chunk"] = i
    return chunks


def _chunk_id(doc: Document) -> str:
    key = f"{doc.metadata.get('source')}|{doc.metadata.get('page', 0)}|{doc.metadata['chunk']}|{doc.page_content}"
    return hashlib.sha1(key.encode()).hexdigest()


def index_documents(docs: list[Document], store: Chroma | None = None) -> int:
    """Chunk and index documents. Re-indexing a source replaces its old chunks."""
    store = store or get_store()
    for source in {d.metadata["source"] for d in docs}:
        old = store.get(where={"source": source}, include=[])
        if old["ids"]:
            store.delete(ids=old["ids"])
    chunks = split(docs)
    if chunks:
        store.add_documents(chunks, ids=[_chunk_id(c) for c in chunks])
    log.info("Indexed %d chunks", len(chunks))
    return len(chunks)


def index_directory(directory: Path | None = None, store: Chroma | None = None) -> int:
    directory = directory or settings.docs_dir
    files = [p for p in sorted(directory.rglob("*")) if p.suffix.lower() in SUPPORTED]
    docs: list[Document] = []
    for f in files:
        docs.extend(load_file(f))
    log.info("Loaded %d files: %s", len(files), ", ".join(f.name for f in files))
    return index_documents(docs, store)


def search(query: str, k: int | None = None, store: Chroma | None = None) -> list[tuple[Document, float]]:
    store = store or get_store()
    # Chroma returns cosine distance; convert to similarity (1 = identical)
    return [(d, 1 - float(dist)) for d, dist in store.similarity_search_with_score(query, k=k or settings.top_k)]


def list_sources(store: Chroma | None = None) -> dict[str, int]:
    store = store or get_store()
    metas = store.get(include=["metadatas"])["metadatas"]
    counts: dict[str, int] = {}
    for m in metas:
        counts[m["source"]] = counts.get(m["source"], 0) + 1
    return dict(sorted(counts.items()))
