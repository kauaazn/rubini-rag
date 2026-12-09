"""Junta as peças: FAQ → chunks → índices → busca."""

from pathlib import Path

from rubini_rag.chunking import chunk_entries
from rubini_rag.config import FAQ_PATH, STORAGE_DIR
from rubini_rag.faq import load_faq
from rubini_rag.index import e5_embeddings, ensure_index
from rubini_rag.retrieval import BM25, HybridRetriever


def build_retriever(storage: Path | str = STORAGE_DIR) -> HybridRetriever:
    chunks = chunk_entries(load_faq(FAQ_PATH))
    store = ensure_index(chunks, e5_embeddings(), storage)
    return HybridRetriever(vectorstore=store, bm25=BM25(chunks))
