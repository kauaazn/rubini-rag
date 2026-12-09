"""Testes do índice vetorial (Chroma gravado em disco)."""

import tempfile
import unittest

from fakes import EmbeddingDePalavras
from rubini_rag.chunking import chunk_entries
from rubini_rag.faq import FaqEntry
from rubini_rag.index import ensure_index

ENDERECO = FaqEntry("endereco", "Studio", "Onde fica o studio?", "Rua Paraíba, na Savassi.")
HORARIO = FaqEntry("horario", "Studio", "Que horas abre?", "Abre às seis da manhã.")


class EnsureIndexTest(unittest.TestCase):
    def setUp(self):
        pasta = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(pasta.cleanup)
        self.pasta = pasta.name
        self.embeddings = EmbeddingDePalavras()

    def indexar(self, *entries):
        return ensure_index(chunk_entries(list(entries)), self.embeddings, self.pasta)

    def ids(self, store):
        return sorted(store.get()["ids"])

    def test_grava_os_chunks_e_encontra_o_mais_parecido(self):
        store = self.indexar(ENDERECO, HORARIO)
        self.assertEqual(self.ids(store), ["endereco#0", "horario#0"])
        achado = store.similarity_search("que horas abre", k=1)[0]
        self.assertEqual(achado.metadata["faq_id"], "horario")

    def test_nao_recalcula_quando_o_faq_nao_mudou(self):
        self.indexar(ENDERECO, HORARIO)
        self.indexar(ENDERECO, HORARIO)
        self.assertEqual(self.embeddings.documentos_calculados, 2)

    def test_resposta_alterada_atualiza_o_indice(self):
        self.indexar(ENDERECO)
        nova = FaqEntry("endereco", "Studio", "Onde fica o studio?", "Agora na Rua Nova.")
        store = self.indexar(nova)
        self.assertIn("Rua Nova", store.get()["documents"][0])

    def test_pergunta_removida_sai_do_indice(self):
        self.indexar(ENDERECO, HORARIO)
        self.assertEqual(self.ids(self.indexar(ENDERECO)), ["endereco#0"])


if __name__ == "__main__":
    unittest.main()
