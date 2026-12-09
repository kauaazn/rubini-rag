"""Experimento: o que acontece ao cortar o FAQ por número de caracteres?

Rode com:  .venv\\Scripts\\python experiments\\compare_chunking.py
"""

from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rubini_rag.faq import load_faq

entries = load_faq(Path(__file__).resolve().parents[1] / "data" / "faq.md")

# O FAQ como um texto corrido, do jeito que um divisor genérico o enxergaria.
blocks = [f"### {entry.question}\n{entry.answer}" for entry in entries]
text = "\n\n".join(blocks)

print(f"{len(entries)} perguntas, {len(text)} caracteres no total\n")
print(f"{'tamanho':>8} {'overlap':>8} {'chunks':>7} {'respostas inteiras':>19} {'chunks misturados':>18}")

for size, overlap in [(150, 0), (150, 50), (300, 0), (300, 50), (600, 100), (1500, 200)]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    chunks = splitter.split_text(text)
    whole = sum(any(block in chunk for chunk in chunks) for block in blocks)
    mixed = sum(chunk.count("### ") > 1 for chunk in chunks)
    print(f"{size:>8} {overlap:>8} {len(chunks):>7} {whole:>13}/{len(blocks)} {mixed:>18}")

# Um exemplo concreto de corte ruim, com chunks de 150 caracteres.
splitter = RecursiveCharacterTextSplitter(chunk_size=150, chunk_overlap=0)
premium = next(b for b in blocks if b.startswith("### O que inclui o plano Premium?"))
print("\nA pergunta sobre o plano Premium, cortada em pedaços de 150 caracteres:")
for number, chunk in enumerate(splitter.split_text(premium), start=1):
    print(f"  [{number}] {chunk!r}")
