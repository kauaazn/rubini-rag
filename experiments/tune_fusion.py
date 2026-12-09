"""Experimento: quanto peso dar à busca vetorial na fusão com o BM25?

O peso é escolhido em eval/dev.jsonl. O eval/dataset.jsonl só confere o resultado:
ajustar olhando para ele seria estudar com o gabarito.

Rode com:  .venv\\Scripts\\python experiments\\tune_fusion.py
"""

import sys
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

from metrics import hit_at_k, load_dataset, reciprocal_rank  # noqa: E402

from rubini_rag.config import CANDIDATES, TOP_K  # noqa: E402
from rubini_rag.pipeline import build_retriever  # noqa: E402
from rubini_rag.retrieval import rrf  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
retriever = build_retriever()


def evaluate(search, items):
    pairs = [([d.metadata["faq_id"] for d in search(i["question"])][:TOP_K], i["relevant_ids"]) for i in items]
    return (
        fmean(hit_at_k(f, r, 1) for f, r in pairs),
        fmean(hit_at_k(f, r, TOP_K) for f, r in pairs),
        fmean(reciprocal_rank(f, r) for f, r in pairs),
    )


def vector(q):
    return retriever.vectorstore.similarity_search(q, k=CANDIDATES)


def words(q):
    return retriever.bm25.search(q, k=CANDIDATES)


def hybrid(weight):
    return lambda q: rrf([vector(q), words(q)], weights=[weight, 1.0])


options = {"bm25 sozinho": words, "vetorial sozinha": vector}
options |= {f"híbrida, peso vetorial {w}": hybrid(w) for w in (1, 1.5, 2, 3, 4)}

for name in ("dev", "dataset"):
    items = [i for i in load_dataset(ROOT / "eval" / f"{name}.jsonl") if i["relevant_ids"]]
    print(f"\n{name}.jsonl ({len(items)} perguntas)")
    print(f"{'':28} hit@1  hit@{TOP_K}  mrr")
    for label, search in options.items():
        print(f"{label:28} " + "  ".join(f"{v:.3f}" for v in evaluate(search, items)))
