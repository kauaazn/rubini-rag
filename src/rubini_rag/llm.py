"""O modelo de linguagem. Trocar de provedor é mudar só este arquivo."""

import math
import os

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from langchain_core.rate_limiters import InMemoryRateLimiter

from rubini_rag.config import LLM_MODEL, LLM_REQUESTS_PER_MINUTE


class MissingKeyError(RuntimeError):
    """Não há chave de API configurada."""


def _parse_rpm() -> float:
    raw = os.environ.get("RAG_LLM_RPM")
    if raw is None or not raw.strip():
        return float(LLM_REQUESTS_PER_MINUTE)
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError("RAG_LLM_RPM deve ser um número positivo.") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError("RAG_LLM_RPM deve ser um número positivo e finito.")
    return value


def rate_limiter() -> InMemoryRateLimiter:
    """Espaça as chamadas para não estourar a cota do nível gratuito."""
    per_minute = _parse_rpm()
    return InMemoryRateLimiter(requests_per_second=per_minute / 60, check_every_n_seconds=0.5)


def make_llm(
    model: str | None = None,
    limiter: InMemoryRateLimiter | None = None,
) -> BaseChatModel:
    load_dotenv(override=False)
    api_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        raise MissingKeyError("Defina a variável de ambiente GEMINI_API_KEY para usar o modelo.")

    from langchain_google_genai import ChatGoogleGenerativeAI

    # Sem "temperature": o modelo padrão usa amostragem fixa e ignora o parâmetro.
    # Por isso as respostas podem variar um pouco entre execuções.
    return ChatGoogleGenerativeAI(
        model=model or os.environ.get("RAG_LLM_MODEL") or LLM_MODEL,
        max_retries=6,
        timeout=60,
        rate_limiter=limiter or rate_limiter(),
    )
