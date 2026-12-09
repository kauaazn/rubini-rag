"""Parâmetros do pipeline. A justificativa de cada um está no README."""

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
# Trocar de modelo muda o nome da coleção: vetores de modelos diferentes não se misturam.
COLLECTION_NAME = f"faq-{EMBEDDING_REVISION[:8]}"

# Busca
TOP_K = 4  # trechos entregues ao modelo
CANDIDATES = 10  # quantos cada busca sugere antes da fusão
RRF_K = 60  # constante do Reciprocal Rank Fusion
VECTOR_WEIGHT = 2.0  # a busca vetorial vale o dobro do BM25 (experiments/tune_fusion.py)

# Geração. As variáveis de ambiente RAG_LLM_MODEL, RAG_JUDGE_MODEL e RAG_LLM_RPM trocam estes valores.
LLM_MODEL = "gemini-3.5-flash-lite"
LLM_REQUESTS_PER_MINUTE = 10
