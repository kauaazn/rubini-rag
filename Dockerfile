FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/huggingface
WORKDIR /app

# As camadas vão do que muda menos para o que muda mais, para o Docker reaproveitar.

# 1. torch só para CPU: a versão padrão do Linux traz bibliotecas de GPU, com vários GB.
COPY constraints.txt .
RUN pip install torch -c constraints.txt --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple

# 2. Demais bibliotecas, instaladas antes do código.
COPY pyproject.toml .
RUN touch README.md && mkdir -p src/rubini_rag && touch src/rubini_rag/__init__.py \
    && pip install -e . -c constraints.txt

# 3. O modelo de embeddings entra na imagem, então o container não baixa nada ao rodar.
COPY src/rubini_rag/config.py src/rubini_rag/
RUN python -c "from sentence_transformers import SentenceTransformer; \
from rubini_rag.config import EMBEDDING_MODEL as m, EMBEDDING_REVISION as r; \
SentenceTransformer(m, revision=r)"
ENV HF_HUB_OFFLINE=1

# 4. Código, dados e testes.
COPY README.md .
COPY src ./src
COPY data ./data
COPY eval ./eval
COPY tests ./tests
COPY experiments ./experiments

# Roda sem privilégios de administrador.
RUN useradd --create-home app && mkdir -p storage eval/results && chown app storage eval/results
USER app
RUN python -m rubini_rag index

ENTRYPOINT ["python", "-m", "rubini_rag"]
CMD ["--help"]
