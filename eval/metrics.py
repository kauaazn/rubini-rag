"""As contas da avaliação, sem nenhum modelo envolvido."""

import json
from pathlib import Path
from statistics import fmean


def load_dataset(path: Path) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def hit_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    """1 se algum dos trechos que respondem está entre os k primeiros."""
    return 1.0 if set(retrieved[:k]) & set(relevant) else 0.0


def reciprocal_rank(retrieved: list[str], relevant: list[str]) -> float:
    """1/posição do primeiro trecho certo. A média sobre as perguntas é o MRR."""
    return next((1 / position for position, i in enumerate(retrieved, start=1) if i in relevant), 0.0)


def summarize_generation(rows: list[dict]) -> dict[str, float]:
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    answered = [r for r in answerable if not r["refused"]]
    return {
        # Do que foi afirmado, quanto está no contexto. Recusas não afirmam nada.
        "faithfulness": _mean([r["faithfulness"] for r in answered]),
        # Quem recusou uma pergunta respondível leva zero nestas duas.
        "answer_relevance": _mean([0.0 if r["refused"] else r["relevance"] for r in answerable]),
        "correctness": _mean([0.0 if r["refused"] else float(r["correct"]) for r in answerable]),
        "refusal_accuracy": _mean([float(r["refused"]) for r in unanswerable]),
    }


def failures(measured: dict[str, float], thresholds: dict[str, float]) -> list[str]:
    """Lista o que reprova. Métrica não medida também reprova."""
    problems = []
    for name, minimum in thresholds.items():
        value = measured.get(name)
        if value is None:
            problems.append(f"{name}: não foi medida")
        elif value < minimum - 1e-9:
            problems.append(f"{name}: {value:.3f}, abaixo do mínimo {minimum:.3f}")
    return problems


def _mean(values: list[float]) -> float:
    return fmean(values) if values else 0.0
