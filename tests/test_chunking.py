"""Testes do chunking: como o FAQ é dividido para a busca."""

import unittest
from pathlib import Path

from rubini_rag.chunking import chunk_entries
from rubini_rag.faq import FaqEntry, load_faq

FAQ_PATH = Path(__file__).resolve().parents[1] / "data" / "faq.md"

CURTA = FaqEntry("premium", "Planos", "O que é o Premium?", "Sessões individuais.")
OUTRA = FaqEntry("endereco", "Studio", "Onde fica?", "Rua A, 10.")

# Resposta longa com palavras numeradas, para acompanhar onde cada uma foi parar.
PALAVRAS = [f"palavra{numero:02d}" for numero in range(60)]
LONGA = FaqEntry("longa", "Planos", "Pergunta?", " ".join(PALAVRAS))
CABECALHO = "Planos\nPergunta?\n"


def dividir_a_longa():
    return chunk_entries([LONGA], max_chars=200, overlap_chars=40)


class ChunkEntriesTest(unittest.TestCase):
    def test_cada_pergunta_vira_um_chunk_que_se_explica_sozinho(self):
        self.assertEqual(
            [chunk.page_content for chunk in chunk_entries([CURTA, OUTRA])],
            ["Planos\nO que é o Premium?\nSessões individuais.", "Studio\nOnde fica?\nRua A, 10."],
        )

    def test_o_chunk_guarda_de_onde_veio(self):
        chunk = chunk_entries([CURTA])[0]
        self.assertEqual(chunk.id, "premium#0")
        self.assertEqual(
            chunk.metadata,
            {"faq_id": "premium", "category": "Planos", "question": "O que é o Premium?"},
        )

    def test_resposta_longa_e_dividida_respeitando_o_limite(self):
        chunks = dividir_a_longa()
        self.assertGreater(len(chunks), 1)
        self.assertEqual([c.id for c in chunks], [f"longa#{n}" for n in range(len(chunks))])
        self.assertLessEqual(max(len(c.page_content) for c in chunks), 200)

    def test_cada_pedaco_repete_a_categoria_e_a_pergunta(self):
        chunks = dividir_a_longa()
        # Sem esta linha o teste passaria com uma lista vazia, sem conferir nada.
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertTrue(chunk.page_content.startswith(CABECALHO), chunk.page_content)

    def test_nenhuma_palavra_se_perde_na_divisao(self):
        texto = " ".join(chunk.page_content for chunk in dividir_a_longa())
        self.assertEqual([palavra for palavra in PALAVRAS if palavra not in texto], [])

    def test_pedacos_vizinhos_se_sobrepoem(self):
        primeiro, segundo = [c.page_content.removeprefix(CABECALHO) for c in dividir_a_longa()][:2]
        self.assertIn(primeiro.split()[-1], segundo.split())

    def test_rejeita_max_chars_menor_que_cabecalho(self):
        with self.assertRaises(ValueError):
            chunk_entries([CURTA], max_chars=10, overlap_chars=5)


class ChunksDoFaqTest(unittest.TestCase):
    def test_o_faq_inteiro_entra_nos_chunks_dentro_do_limite(self):
        entries = load_faq(FAQ_PATH)
        chunks = chunk_entries(entries)
        self.assertEqual({c.metadata["faq_id"] for c in chunks}, {e.id for e in entries})
        self.assertLessEqual(max(len(c.page_content) for c in chunks), 600)


if __name__ == "__main__":
    unittest.main()
