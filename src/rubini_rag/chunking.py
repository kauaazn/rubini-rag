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
    chunks = []
    for entry in entries:
        header = f"{entry.category}\n{entry.question}\n"

        # Só a resposta é dividida. O cabeçalho é repetido em cada pedaço,
        # então ele desconta do espaço disponível.
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=max_chars - len(header),
            chunk_overlap=overlap_chars,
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
