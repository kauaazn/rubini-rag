"""Divide o FAQ em chunks, os trechos que a busca vai devolver.

O corte segue a estrutura do FAQ: cada pergunta com sua resposta é um chunk.
A categoria e a pergunta vão dentro do texto porque quem pesquisa escreve
algo parecido com uma pergunta, e porque o trecho precisa se explicar sozinho.
"""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rubini_rag.config import CHUNK_MAX_CHARS, CHUNK_OVERLAP_CHARS
from rubini_rag.faq import FaqEntry


def chunk_entries(
    entries: list[FaqEntry],
    max_chars: int = CHUNK_MAX_CHARS,
    overlap_chars: int = CHUNK_OVERLAP_CHARS,
) -> list[Document]:
    if overlap_chars < 0:
        raise ValueError("overlap_chars deve ser maior ou igual a zero.")

    chunks: list[Document] = []
    for entry in entries:
        header = f"{entry.category}\n{entry.question}\n"
        available = max_chars - len(header)
        if available <= 0:
            raise ValueError(
                f"max_chars ({max_chars}) é menor ou igual ao cabeçalho ({len(header)} chars) "
                f"da entrada '{entry.id}'."
            )
        effective_overlap = min(overlap_chars, available - 1)

        # Só a resposta é dividida. O cabeçalho é repetido em cada pedaço,
        # então ele desconta do espaço disponível.
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=available,
            chunk_overlap=effective_overlap,
        )

        for number, piece in enumerate(splitter.split_text(entry.answer)):
            chunks.append(
                Document(
                    id=f"{entry.id}#{number}",
                    page_content=header + piece,
                    metadata={
                        "faq_id": entry.id,
                        "category": entry.category,
                        "question": entry.question,
                    },
                )
            )
    return chunks
