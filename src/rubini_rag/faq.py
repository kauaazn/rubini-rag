"""Carrega o FAQ, a base de conhecimento do RAG.

Formato de cada pergunta:

    ## Categoria

    ### Pergunta?
    <!-- id: identificador-curto -->
    Resposta.

Qualquer coisa fora desse formato gera erro. Um texto ignorado em silêncio
sumiria do índice sem ninguém perceber.
"""

import re
from dataclasses import dataclass
from pathlib import Path

_NOTA_DE_EDICAO = re.compile(r"<!--(?!\s*id:).*?-->", re.DOTALL)
_COMENTARIO_ID = re.compile(r"<!--\s*id:\s*(.*?)\s*-->")
_ID_VALIDO = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


@dataclass(frozen=True)
class FaqEntry:
    id: str
    category: str
    question: str
    answer: str


class FaqError(ValueError):
    """O FAQ está fora do formato esperado."""


def load_faq(path: Path) -> list[FaqEntry]:
    return parse_faq(Path(path).read_text(encoding="utf-8"))


def parse_faq(text: str) -> list[FaqEntry]:
    # Tira as notas de edição sem mudar a numeração das linhas.
    text = _NOTA_DE_EDICAO.sub(lambda nota: "\n" * nota.group().count("\n"), text)

    entries: list[FaqEntry] = []
    seen_ids: set[str] = set()
    category = None
    question = None  # (número da linha, texto)
    entry_id = None
    body: list[str] = []

    def close_question():
        nonlocal question, entry_id, body
        if question is None:
            return
        number, title = question
        if entry_id is None:
            raise FaqError(f"linha {number}: pergunta sem id: {title}")
        answer = "\n".join(body).strip()
        if not answer:
            raise FaqError(f"linha {number}: pergunta sem resposta: {title}")
        entries.append(FaqEntry(entry_id, category, title, answer))
        question, entry_id, body = None, None, []

    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        id_comment = _COMENTARIO_ID.fullmatch(stripped)

        if line.startswith("## "):
            close_question()
            category = line[3:].strip()
        elif line.startswith("### "):
            close_question()
            if category is None:
                raise FaqError(f"linha {number}: pergunta sem categoria")
            question = (number, line[4:].strip())
        elif id_comment:
            if question is None or entry_id is not None:
                raise FaqError(f"linha {number}: id fora do lugar (vai logo abaixo da pergunta)")
            entry_id = id_comment.group(1)
            if not _ID_VALIDO.fullmatch(entry_id):
                raise FaqError(f"linha {number}: id inválido: {entry_id}")
            if entry_id in seen_ids:
                raise FaqError(f"linha {number}: id repetido: {entry_id}")
            seen_ids.add(entry_id)
        elif question is None:
            if stripped and not line.startswith("# "):
                raise FaqError(f"linha {number}: texto fora de uma pergunta: {stripped}")
        elif entry_id is None:
            if stripped:
                raise FaqError(f"linha {number}: pergunta sem id: {question[1]}")
        else:
            body.append(line)

    close_question()
    return entries
