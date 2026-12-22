"""Testes do índice vetorial (Chroma gravado em disco)."""

import tempfile
import unittest

from fakes import EmbeddingDePalavras
from rubini_rag.chunking import chunk_entries
from rubini_rag.faq import FaqEntry
from rubini_rag.index import ensure_index

ENDERECO = FaqEntry("endereco", "Studio", "Onde fica o studio?", "Avenida Exemplo, região centro-sul.")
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

    def test_metadado_alterado_atualiza_o_indice(self):
        chunks_v1 = chunk_entries([ENDERECO])
        ensure_index(chunks_v1, self.embeddings, self.pasta)
        chunks_v2 = chunk_entries([ENDERECO])
        chunks_v2[0].metadata["versao"] = 2
        store = ensure_index(chunks_v2, self.embeddings, self.pasta)
        self.assertEqual(store.get(include=["metadatas"])["metadatas"][0]["versao"], 2)

    def test_lista_vazia_limpa_indice_sem_quebrar(self):
        self.indexar(ENDERECO)
        store = ensure_index([], self.embeddings, self.pasta)
        self.assertEqual(self.ids(store), [])

    def test_pergunta_removida_sai_do_indice(self):
        self.indexar(ENDERECO, HORARIO)
        self.assertEqual(self.ids(self.indexar(ENDERECO)), ["endereco#0"])


if __name__ == "__main__":
    unittest.main()
