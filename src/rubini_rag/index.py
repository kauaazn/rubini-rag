"""Embeddings e banco vetorial.

Um embedding é uma lista de números que representa o significado de um texto.
O Chroma guarda a lista de cada chunk e, na consulta, devolve os mais próximos.
"""

from pathlib import Path
from typing import Any

from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rubini_rag.config import COLLECTION_NAME, EMBEDDING_MODEL, EMBEDDING_REVISION


def e5_embeddings() -> Embeddings:
    # Importado aqui porque carrega o torch, que demora. Os testes não precisam dele.
    from langchain_huggingface import HuggingFaceEmbeddings

    # O E5 foi treinado com estes prefixos: "passage:" no que é guardado, "query:" na pergunta.
    # Normalizar deixa todos os vetores com o mesmo comprimento.
    def load(local_only: bool) -> Embeddings:
        return HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"revision": EMBEDDING_REVISION, "local_files_only": local_only},
            encode_kwargs={"prompt": "passage: ", "normalize_embeddings": True},
            query_encode_kwargs={"prompt": "query: ", "normalize_embeddings": True},
        )

    try:
        return load(local_only=True)  # sem rede, se o modelo já foi baixado
    except OSError:
        return load(local_only=False)


def _snapshot(
    ids: list[str],
    documents: list[str],
    metadatas: list[dict[str, Any] | None],
) -> dict[str, tuple[str, dict[str, Any]]]:
    return {
        doc_id: (text, dict(meta or {}))
        for doc_id, text, meta in zip(ids, documents, metadatas, strict=True)
    }


def ensure_index(chunks: list[Document], embeddings: Embeddings, directory: Path | str) -> Chroma:
    """Abre o índice em disco e o refaz se o conteúdo ou os metadados mudarem."""
    store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(directory),
        collection_metadata={"hnsw:space": "cosine"},
        client_settings=Settings(
            anonymized_telemetry=False,
            is_persistent=True,
            persist_directory=str(directory),
        ),
    )
    saved = store.get(include=["documents", "metadatas"])
    saved_map = _snapshot(
        saved["ids"],
        saved["documents"] or [],
        saved["metadatas"] or [],
    )
    desired_map = {
        chunk.id: (chunk.page_content, dict(chunk.metadata))
        for chunk in chunks
        if chunk.id is not None
    }
    if saved_map != desired_map:
        store.reset_collection()
        if chunks:
            store.add_documents(chunks, ids=[str(c.id) for c in chunks])
    return store
