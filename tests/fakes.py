"""Substitutos simples usados nos testes, para eles rodarem sem modelo e sem internet."""

import hashlib
import math

from langchain_core.embeddings import Embeddings


class EmbeddingDePalavras(Embeddings):
    """Cada palavra soma 1 numa posição do vetor: textos com palavras em comum ficam próximos."""

    def __init__(self):
        self.documentos_calculados = 0

    def embed_documents(self, texts):
        self.documentos_calculados += len(texts)
        return [self._vetor(text) for text in texts]

    def embed_query(self, text):
        return self._vetor(text)

    def _vetor(self, text):
        vetor = [0.0] * 256
        for palavra in text.lower().split():
            vetor[int(hashlib.sha256(palavra.strip("?.,!").encode()).hexdigest(), 16) % 256] += 1.0
        norma = math.sqrt(sum(v * v for v in vetor)) or 1.0
        return [v / norma for v in vetor]
