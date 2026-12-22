"""Testes das contas da avaliação. Uma métrica errada aprovaria um sistema ruim."""

import sys
import unittest
from pathlib import Path
from unittest import mock

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "eval"))

import run_eval  # noqa: E402
from judge import Claim, Verdict, scores  # noqa: E402
from metrics import failures, hit_at_k, load_dataset, reciprocal_rank, summarize_generation  # noqa: E402
from rubini_rag.faq import load_faq  # noqa: E402


class RetrievalMetricsTest(unittest.TestCase):
    def test_hit_conta_se_algum_trecho_certo_esta_entre_os_k_primeiros(self):
        self.assertEqual(hit_at_k(["x", "a", "b"], ["a"], k=2), 1.0)
        self.assertEqual(hit_at_k(["x", "a", "b"], ["a"], k=1), 0.0)

    def test_reciprocal_rank_e_o_inverso_da_posicao_do_primeiro_acerto(self):
        self.assertEqual(reciprocal_rank(["a", "x"], ["a"]), 1.0)
        self.assertEqual(reciprocal_rank(["x", "y", "a"], ["a"]), 1 / 3)
        self.assertEqual(reciprocal_rank(["x"], ["a"]), 0.0)


def linha(respondivel=True, recusou=False, fidelidade=1.0, relevancia=1.0, correta=True):
    return {
        "answerable": respondivel,
        "refused": recusou,
        "faithfulness": None if recusou or not respondivel else fidelidade,
        "relevance": None if recusou or not respondivel else relevancia,
        "correct": None if recusou or not respondivel else correta,
    }


class GenerationMetricsTest(unittest.TestCase):
    def test_recusar_uma_pergunta_respondivel_zera_relevancia_e_acerto(self):
        resumo = summarize_generation([linha(), linha(recusou=True)])
        self.assertEqual(resumo["correctness"], 0.5)
        self.assertEqual(resumo["answer_relevance"], 0.5)
        # Recusa não afirma nada, então não entra na fidelidade.
        self.assertEqual(resumo["faithfulness"], 1.0)

    def test_refusal_accuracy_olha_so_as_perguntas_sem_resposta(self):
        resumo = summarize_generation(
            [linha(respondivel=False, recusou=True), linha(respondivel=False, recusou=False), linha()]
        )
        self.assertEqual(resumo["refusal_accuracy"], 0.5)

    def test_se_o_sistema_recusa_tudo_a_fidelidade_e_zero(self):
        self.assertEqual(summarize_generation([linha(recusou=True)])["faithfulness"], 0.0)


class GateTest(unittest.TestCase):
    def test_passa_quando_todas_as_notas_alcancam_o_limite(self):
        self.assertEqual(failures({"mrr": 0.8}, {"mrr": 0.8}), [])

    def test_reprova_nota_abaixo_do_limite(self):
        self.assertEqual(len(failures({"mrr": 0.79}, {"mrr": 0.8})), 1)

    def test_reprova_metrica_que_nao_foi_medida(self):
        self.assertEqual(len(failures({}, {"mrr": 0.8})), 1)


class ExitCodeTest(unittest.TestCase):
    def test_falha_da_api_sai_com_2_e_nao_como_reprovacao(self):
        notas = {"hibrida": {"hit@1": 1.0, "hit@4": 1.0, "mrr": 1.0}}
        with (
            mock.patch.object(run_eval, "build_retriever", return_value=None),
            mock.patch.object(run_eval, "evaluate_retrieval", return_value=(notas, [])),
            mock.patch.object(run_eval, "evaluate_generation", side_effect=ConnectionError("cota esgotada")),
        ):
            self.assertEqual(run_eval.main([]), 2)


class JudgeScoresTest(unittest.TestCase):
    def veredito(self, apoiadas, relevancia=5):
        claims = [Claim(text="x", supported=s) for s in apoiadas]
        return Verdict(claims=claims, relevance=relevancia, correct=True, reason="")

    def test_fidelidade_e_a_parte_das_afirmacoes_apoiada_no_contexto(self):
        self.assertEqual(scores(self.veredito([True, True, False, True]))["faithfulness"], 0.75)

    def test_sem_afirmacoes_a_fidelidade_e_zero(self):
        self.assertEqual(scores(self.veredito([]))["faithfulness"], 0.0)

    def test_relevancia_de_1_a_5_vira_0_a_1(self):
        self.assertEqual(scores(self.veredito([True], relevancia=1))["relevance"], 0.0)
        self.assertEqual(scores(self.veredito([True], relevancia=5))["relevance"], 1.0)


class DatasetTest(unittest.TestCase):
    def setUp(self):
        self.itens = load_dataset(RAIZ / "eval" / "dataset.jsonl")

    def test_tem_tamanho_e_perguntas_sem_resposta(self):
        self.assertGreaterEqual(len(self.itens), 20)
        self.assertGreaterEqual(sum(not i["relevant_ids"] for i in self.itens), 5)
        self.assertEqual(len({i["id"] for i in self.itens}), len(self.itens))

    def test_todo_id_citado_existe_no_faq(self):
        existentes = {e.id for e in load_faq(RAIZ / "data" / "faq.md")}
        for nome in ("dataset.jsonl", "dev.jsonl"):
            itens = load_dataset(RAIZ / "eval" / nome)
            citados = {r for i in itens for r in i["relevant_ids"]}
            self.assertEqual(citados - existentes, set(), nome)

    def test_problem_rows_inclui_baixa_relevancia(self):
        rows = [
            {
                "id": "p1",
                "answer": "Resposta vaga",
                "answerable": True,
                "refused": False,
                "faithfulness": 1.0,
                "relevance": 0.5,
                "correct": True,
                "reason": "pouco relevante",
            }
        ]
        self.assertEqual(len(run_eval.problem_rows(rows)), 1)


if __name__ == "__main__":
    unittest.main()
