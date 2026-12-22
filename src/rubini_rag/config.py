"""Parâmetros do pipeline. A justificativa de cada um está no README."""

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FAQ_PATH = ROOT / "data" / "faq.md"
STORAGE_DIR = ROOT / "storage"

# Chunking: uma pergunta com sua resposta é um chunk.
# O limite só entra em ação se uma resposta crescer demais.
CHUNK_MAX_CHARS = 600
CHUNK_OVERLAP_CHARS = 100

# Embeddings. A revisão fixa a versão exata do modelo, para o resultado não mudar sozinho.
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
EMBEDDING_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
# Inclui modelo + revisão + esquema de prefixos no nome da coleção para nunca misturar vetores incompatíveis.
_EMBEDDING_FINGERPRINT = hashlib.sha256(
    f"{EMBEDDING_MODEL}:{EMBEDDING_REVISION}:e5-prefix".encode()
).hexdigest()[:8]
COLLECTION_NAME = f"faq-{_EMBEDDING_FINGERPRINT}"

# Busca
TOP_K = 4  # trechos entregues ao modelo
CANDIDATES = 10  # quantos cada busca sugere antes da fusão
RRF_K = 60  # constante do Reciprocal Rank Fusion
VECTOR_WEIGHT = 2.0  # a busca vetorial vale o dobro do BM25 (experiments/tune_fusion.py)

# Geração. As variáveis de ambiente RAG_LLM_MODEL, RAG_JUDGE_MODEL e RAG_LLM_RPM trocam estes valores.
LLM_MODEL = "gemini-3.5-flash-lite"
LLM_REQUESTS_PER_MINUTE = 10
