"""Build the knowledge base: load -> chunk -> embed -> index in Qdrant."""

from qdrant_client import QdrantClient

from .chunking import chunk_documents
from .embeddings import make_embedder
from .loaders import load_documents
from .retriever import HybridRetriever


def make_qdrant(settings) -> QdrantClient:
    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url)
    if settings.qdrant_path == ":memory:":
        return QdrantClient(location=":memory:")
    return QdrantClient(path=settings.qdrant_path)


def build_retriever(settings, client: QdrantClient | None = None, embedder=None,
                    chunking: str | None = None) -> HybridRetriever:
    docs = load_documents(settings.docs_dir)
    chunks = chunk_documents(docs, chunking or settings.chunking, settings.chunk_size, settings.chunk_overlap)
    return HybridRetriever(
        chunks,
        embedder or make_embedder(settings),
        client or make_qdrant(settings),
        settings.collection,
        mode=settings.retrieval_mode,
    )
