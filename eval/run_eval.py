"""Roda a avaliação e sai com erro se alguma nota ficar abaixo do limite.

    python eval/run_eval.py --only retrieval   # sem chave de API
    python eval/run_eval.py                    # busca e respostas

Códigos de saída: 0 aprovado, 1 reprovado, 2 não conseguiu avaliar.
"""

import argparse
import json
import os
import subprocess
import sys
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean
from typing import Any

from judge import check_judge, judge, scores
from metrics import failures, hit_at_k, load_dataset, reciprocal_rank, summarize_generation
from rubini_rag.chain import build_chain, format_context, is_nao_sei
from rubini_rag.config import EMBEDDING_MODEL, EMBEDDING_REVISION, LLM_MODEL, TOP_K, VECTOR_WEIGHT
from rubini_rag.llm import MissingKeyError, make_llm, rate_limiter
from rubini_rag.pipeline import build_retriever

HERE = Path(__file__).resolve().parent


def _git_sha() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=HERE.parent,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or None
    except Exception:
        return None


def _resolve_retrieval_thresholds(raw: dict[str, float]) -> dict[str, float]:
    """Desacopla thresholds.toml de mudanças em TOP_K aceitando 'hit@k' ou 'hit@{TOP_K}'."""
    resolved = dict(raw)
    target_key = f"hit@{TOP_K}"
    if target_key not in resolved and "hit@k" in resolved:
        resolved[target_key] = resolved.pop("hit@k")
    return resolved


def evaluate_retrieval(
    retriever: Any, dataset: list[dict[str, Any]]
) -> tuple[dict[str, dict[str, float]], list[str]]:
    """Compara as três buscas nas perguntas que têm resposta no FAQ."""
    searches = {
        "vetorial": lambda q: retriever.vectorstore.similarity_search(q, k=TOP_K),
        "bm25": lambda q: retriever.bm25.search(q, k=TOP_K),
        "hibrida": retriever.invoke,
    }
    items = [i for i in dataset if i["relevant_ids"]]
    table: dict[str, dict[str, float]] = {}
    misses: list[str] = []
    for name, search in searches.items():
        found = [[d.metadata["faq_id"] for d in search(i["question"])] for i in items]
        pairs = list(zip(found, (i["relevant_ids"] for i in items), strict=True))
        table[name] = {
            "hit@1": fmean(hit_at_k(f, r, 1) for f, r in pairs),
            f"hit@{TOP_K}": fmean(hit_at_k(f, r, TOP_K) for f, r in pairs),
            "mrr": fmean(reciprocal_rank(f, r) for f, r in pairs),
        }
        if name == "hibrida":
            misses = [
                f"{item['id']}: esperava {item['relevant_ids']}, veio {ids}"
                for item, ids in zip(items, found, strict=True)
                if not hit_at_k(ids, item["relevant_ids"], TOP_K)
            ]
    return table, misses


def evaluate_generation(
    retriever: Any, dataset: list[dict[str, Any]]
) -> tuple[dict[str, float] | None, list[dict[str, Any]], list[str]]:
    limiter = rate_limiter()  # um só, porque gerador e juiz dividem a mesma cota
    generator = make_llm(limiter=limiter)
    judge_llm = make_llm(model=os.environ.get("RAG_JUDGE_MODEL") or None, limiter=limiter)

    judge_problems = check_judge(judge_llm)
    if judge_problems:
        # Aborta cedo se o juiz falhar nos canários, evitando gastar cota nas 26 perguntas.
        return None, [], judge_problems

    chain = build_chain(retriever, generator)
    rows: list[dict[str, Any]] = []
    for number, item in enumerate(dataset, start=1):
        print(f"  [{number}/{len(dataset)}] {item['id']}", file=sys.stderr, flush=True)
        result = chain.invoke(item["question"])
        row: dict[str, Any] = {
            "id": item["id"],
            "answer": result["answer"],
            "answerable": bool(item["relevant_ids"]),
            "refused": is_nao_sei(result["answer"]),
            "faithfulness": None,
            "relevance": None,
            "correct": None,
        }
        if row["answerable"] and not row["refused"]:
            verdict = judge(
                judge_llm,
                item["question"],
                item["expected_answer"],
                format_context(result["documents"]),
                result["answer"],
            )
            row.update(scores(verdict), reason=verdict.reason)
        rows.append(row)
    return summarize_generation(rows), rows, judge_problems


def problem_rows(rows: list[dict[str, Any]]) -> list[str]:
    lines = []
    for r in rows:
        if r["answerable"] and r["refused"]:
            lines.append(f"{r['id']}: recusou, mas o FAQ responde")
        elif not r["answerable"] and not r["refused"]:
            lines.append(f"{r['id']}: deveria dizer não sei, respondeu: {r['answer']}")
        elif r["answerable"] and (not r["correct"] or r["faithfulness"] < 1 or r["relevance"] < 1):
            lines.append(f"{r['id']}: {r.get('reason')} | resposta: {r['answer']}")
    return lines


def report(
    retrieval: dict[str, dict[str, float]],
    misses: list[str],
    generation: dict[str, float] | None,
    details: list[str],
    problems: list[str],
) -> str:
    columns = list(next(iter(retrieval.values())))
    lines = [
        "## Busca",
        "",
        "| busca | " + " | ".join(columns) + " |",
        "|---" * (len(columns) + 1) + "|",
    ]
    lines += [
        f"| {name} | " + " | ".join(f"{v:.3f}" for v in row.values()) + " |"
        for name, row in retrieval.items()
    ]
    lines += [""] + [f"- trecho não encontrado: {m}" for m in misses]
    if generation is not None:
        lines += ["", "## Respostas", "", "| métrica | nota |", "|---|---|"]
        lines += [f"| {name} | {value:.3f} |" for name, value in generation.items()]
        lines += [""] + [f"- {d}" for d in details]
    lines += ["", "## Resultado", ""]
    lines += [f"- REPROVADO: {p}" for p in problems] or ["APROVADO"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Avalia o RAG.")
    parser.add_argument(
        "--only", choices=["retrieval"], help="avalia só a busca, sem chave de API"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=HERE / "results" / "latest.json",
        help="caminho do arquivo JSON de saída (padrão: eval/results/latest.json)",
    )
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    thresholds = tomllib.loads((HERE / "thresholds.toml").read_text(encoding="utf-8"))
    dataset = load_dataset(HERE / "dataset.jsonl")
    retriever = build_retriever()

    retrieval, misses = evaluate_retrieval(retriever, dataset)
    retrieval_thresholds = _resolve_retrieval_thresholds(thresholds["retrieval"])
    problems = failures(retrieval["hibrida"], retrieval_thresholds)
    generation, rows, details = None, [], []
    if args.only != "retrieval":
        try:
            generation, rows, judge_problems = evaluate_generation(retriever, dataset)
        except MissingKeyError as error:
            print(error, file=sys.stderr)
            return 2
        except Exception as error:  # cota, rede ou serviço fora: não é nota baixa
            print(
                f"Não foi possível avaliar as respostas: {type(error).__name__}: {error}",
                file=sys.stderr,
            )
            return 2
        details = problem_rows(rows)
        problems += judge_problems
        if generation is not None:
            problems += failures(generation, thresholds["generation"])

    text = report(retrieval, misses, generation, details, problems)
    print(text)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    generator_model = os.environ.get("RAG_LLM_MODEL") or LLM_MODEL
    judge_model = os.environ.get("RAG_JUDGE_MODEL") or generator_model
    metadata = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "commit_sha": _git_sha(),
        "embedding_model": EMBEDDING_MODEL,
        "embedding_revision": EMBEDDING_REVISION,
        "top_k": TOP_K,
        "vector_weight": VECTOR_WEIGHT,
        "generator_model": generator_model,
        "judge_model": judge_model,
    }
    args.output.write_text(
        json.dumps(
            {
                "metadata": metadata,
                "passed": not problems,
                "retrieval": retrieval,
                "generation": generation,
                "rows": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):  # página do resultado no GitHub Actions
        with open(summary, "a", encoding="utf-8") as file:
            file.write(text + "\n")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
