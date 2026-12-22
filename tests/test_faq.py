"""Testes do carregador da base de conhecimento."""

import unittest
from pathlib import Path

from rubini_rag.faq import FaqEntry, FaqError, load_faq, parse_faq

FAQ_PATH = Path(__file__).resolve().parents[1] / "data" / "faq.md"

EXEMPLO = """# FAQ

<!--
Nota para quem edita o arquivo.
-->

## Studio

### Onde fica?
<!-- id: endereco -->
Rua A, 10.

Segundo parágrafo.

## Planos

### Quanto custa?
<!-- id: valores -->
Sob consulta.
"""


class ParseFaqTest(unittest.TestCase):
    def test_le_cada_pergunta_com_id_categoria_e_resposta(self):
        self.assertEqual(
            parse_faq(EXEMPLO),
            [
                FaqEntry("endereco", "Studio", "Onde fica?", "Rua A, 10.\n\nSegundo parágrafo."),
                FaqEntry("valores", "Planos", "Quanto custa?", "Sob consulta."),
            ],
        )

    def test_notas_de_edicao_nao_entram_na_resposta(self):
        texto = "## S\n\n### A?\n<!-- id: a -->\nVisível.\n<!-- validar com o studio -->\n"
        self.assertEqual(parse_faq(texto)[0].answer, "Visível.")

    def assert_recusa(self, texto, motivo):
        with self.assertRaisesRegex(FaqError, motivo):
            parse_faq(texto)

    def test_recusa_pergunta_sem_id(self):
        self.assert_recusa("## S\n\n### A?\nResposta.\n", "linha 4: pergunta sem id")

    def test_recusa_id_repetido(self):
        self.assert_recusa(
            "## S\n\n### A?\n<!-- id: x -->\num\n\n### B?\n<!-- id: x -->\ndois\n",
            "linha 8: id repetido: x",
        )

    def test_recusa_id_fora_do_padrao(self):
        self.assert_recusa("## S\n\n### A?\n<!-- id: Meu ID -->\nok\n", "id inválido")

    def test_recusa_id_no_meio_de_uma_resposta(self):
        # Acontece quando alguém esquece o título "###" de uma pergunta nova.
        self.assert_recusa(
            "## S\n\n### A?\n<!-- id: a -->\num\n<!-- id: b -->\ndois\n",
            "linha 6: id fora do lugar",
        )

    def test_recusa_resposta_vazia(self):
        self.assert_recusa(
            "## S\n\n### A?\n<!-- id: a -->\n\n### B?\n<!-- id: b -->\nok\n",
            "linha 3: pergunta sem resposta",
        )

    def test_recusa_pergunta_sem_categoria(self):
        self.assert_recusa("### A?\n<!-- id: a -->\nok\n", "pergunta sem categoria")

    def test_recusa_texto_que_ficaria_fora_do_indice(self):
        self.assert_recusa(
            "## S\n\nInformação solta.\n\n### A?\n<!-- id: a -->\nok\n",
            "linha 3: texto fora de uma pergunta",
        )

    def test_recusa_categoria_ou_pergunta_vazia(self):
        self.assert_recusa("##    \n", "categoria vazia")
        self.assert_recusa("## S\n###   \n", "pergunta vazia")


class FaqDoProjetoTest(unittest.TestCase):
    def test_o_faq_do_projeto_carrega_sem_erros(self):
        self.assertTrue(load_faq(FAQ_PATH))


if __name__ == "__main__":
    unittest.main()
