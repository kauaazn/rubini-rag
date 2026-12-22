FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/huggingface
WORKDIR /app

# 1. torch só para CPU: a versão padrão do Linux traz bibliotecas de GPU, com vários GB.
COPY constraints.txt .
RUN pip install torch -c constraints.txt --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple

# 2. Demais bibliotecas e pacote instalado de forma não editável (sem tests/experiments no runtime).
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install . -c constraints.txt

# 3. O modelo de embeddings entra na imagem com revisão fixa, então o container roda 100% offline.
RUN python -c "from sentence_transformers import SentenceTransformer; \
from rubini_rag.config import EMBEDDING_MODEL as m, EMBEDDING_REVISION as r; \
SentenceTransformer(m, revision=r)"
ENV HF_HUB_OFFLINE=1

# 4. Dados e scripts de avaliação.
COPY data ./data
COPY eval ./eval

# Roda sem privilégios de administrador e garante permissão de leitura/lock no cache HF.
RUN useradd --create-home app \
    && mkdir -p storage eval/results \
    && chown -R app:app /opt/huggingface storage eval/results
USER app
RUN python -m rubini_rag index

ENTRYPOINT ["rubini-rag"]
CMD ["--help"]
