"""Busca híbrida: por significado (vetores) e por palavra (BM25), unidas por RRF."""

import math
import re
import unicodedata
from collections import Counter
from typing import Any

import snowballstemmer
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import VectorStore

from rubini_rag.config import CANDIDATES, RRF_K, TOP_K, VECTOR_WEIGHT

_STEMMER = snowballstemmer.stemmer("portuguese")


def _strip_accents(word: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", word) if not unicodedata.combining(c))


# Palavras funcionais que aparecem em quase todo texto e não ajudam a discriminar trechos.
# Mantemos "sem", "não" e "mais" pois carregam negação ou restrição relevante no FAQ
# (ex.: "sem plano de treino", "60 anos ou mais").
_RAW_STOPWORDS = (
    """a o as os um uma uns umas de do da dos das em no na nos nas por pelo pela para pra com sobre
    e ou mas que se como quando onde qual quais quem quanto quanta quantos quantas é são ser está estão
    tem têm ter há eu ele ela vocês você me meu minha seu sua ao aos à às já menos muito também
    isso isto esse essa este esta aqui lá então dá posso pode podem faz fazer""".split()
)
# Normalizadas sem acento para filtrar igualmente textos com e sem acento (padrão WhatsApp).
_STOPWORDS = frozenset(_strip_accents(word) for word in _RAW_STOPWORDS)


def tokenize(text: str) -> list[str]:
    """Transforma um texto nos termos que o BM25 compara."""
    words = [w for w in re.findall(r"\w+", text.lower()) if _strip_accents(w) not in _STOPWORDS]
    # Primeiro o radical (precisa dos acentos), depois os acentos saem.
    return [_strip_accents(stem) for stem in _STEMMER.stemWords(words)]


class BM25:
    """Pontua documentos pelas palavras em comum com a pergunta.

    Três ideias: palavra rara vale mais (IDF); repetir a palavra ajuda cada vez
    menos (k1); documento longo não ganha só por ser longo (b).
    """

    def __init__(self, documents: list[Document], k1: float = 1.5, b: float = 0.75) -> None:
        self.documents = documents
        self.k1 = k1
        self.b = b
        self._counts = [Counter(tokenize(d.page_content)) for d in documents]
        self._lengths = [sum(c.values()) for c in self._counts]
        self._average_length = sum(self._lengths) / max(len(documents), 1)
        appearances = Counter(term for counts in self._counts for term in counts)
        total = len(documents)
        self._idf = {t: math.log(1 + (total - n + 0.5) / (n + 0.5)) for t, n in appearances.items()}

    def search(self, query: str, k: int) -> list[Document]:
        terms = set(tokenize(query))
        scored: list[tuple[float, int]] = []
        for position, (counts, length) in enumerate(zip(self._counts, self._lengths, strict=True)):
            norm = self.k1 * (1 - self.b + self.b * length / (self._average_length or 1))
            score = sum(
                self._idf[t] * counts[t] * (self.k1 + 1) / (counts[t] + norm)
                for t in terms
                if t in counts
            )
            if score > 0:
                scored.append((-score, position))
        return [self.documents[position] for _, position in sorted(scored)[:k]]


def rrf(
    rankings: list[list[Document]],
    k: int = RRF_K,
    weights: list[float] | None = None,
) -> list[Document]:
    """Reciprocal Rank Fusion: cada lista dá peso / (k + posição) pontos a cada documento.

    Usa só a posição, porque a nota do BM25 e a distância entre vetores
    estão em escalas diferentes e não podem ser somadas.
    """
    actual_weights = weights if weights is not None else [1.0] * len(rankings)
    scores: dict[str, float] = {}
    found: dict[str, Document] = {}
    for ranking, weight in zip(rankings, actual_weights, strict=True):
        for position, document in enumerate(ranking, start=1):
            if document.id is None:
                raise ValueError("Todo documento passado ao RRF precisa ter um id definido.")
            scores[document.id] = scores.get(document.id, 0.0) + weight / (k + position)
            found.setdefault(document.id, document)
    return [found[i] for i in sorted(scores, key=lambda doc_id: scores[doc_id], reverse=True)]


class HybridRetriever(BaseRetriever):
    """A busca híbrida no formato que o LangChain sabe encadear."""

    vectorstore: VectorStore
    bm25: BM25
    k: int = TOP_K
    candidates: int = CANDIDATES
    vector_weight: float = VECTOR_WEIGHT
    max_vector_distance: float | None = None

    model_config = {"arbitrary_types_allowed": True}

    def _get_relevant_documents(self, query: str, *, run_manager: Any = None) -> list[Document]:
        if self.max_vector_distance is not None:
            scored = self.vectorstore.similarity_search_with_score(query, k=self.candidates)
            by_meaning = [doc for doc, distance in scored if distance <= self.max_vector_distance]
        else:
            by_meaning = self.vectorstore.similarity_search(query, k=self.candidates)

        by_words = self.bm25.search(query, k=self.candidates)
        if not by_meaning and not by_words:
            return []
        return rrf([by_meaning, by_words], weights=[self.vector_weight, 1.0])[: self.k]
