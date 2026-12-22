"""Testes da busca: palavras (BM25), fusão (RRF) e a híbrida."""

import tempfile
import unittest

from langchain_core.documents import Document

from fakes import EmbeddingDePalavras
from rubini_rag.index import ensure_index
from rubini_rag.retrieval import BM25, HybridRetriever, rrf, tokenize


def doc(identificador, texto):
    return Document(id=identificador, page_content=texto, metadata={"faq_id": identificador})


def ids(documentos):
    return [d.id for d in documentos]


class TokenizeTest(unittest.TestCase):
    def test_ignora_maiusculas_acentos_e_pontuacao(self):
        self.assertEqual(tokenize("ENDEREÇO?"), tokenize("endereco"))

    def test_singular_e_plural_viram_o_mesmo_radical(self):
        self.assertEqual(tokenize("planos"), tokenize("plano"))

    def test_descarta_palavras_vazias_com_e_sem_acento(self):
        self.assertEqual(tokenize("o que é de para com voce esta ja entao"), [])

    def test_preserva_palavras_de_negacao_e_plano(self):
        self.assertIn("sem", tokenize("sem plano de treino"))
        self.assertIn("mais", tokenize("60 anos ou mais"))

    def test_mantem_numeros(self):
        self.assertIn("3", tokenize("Diamante 3"))


class BM25Test(unittest.TestCase):
    def setUp(self):
        self.bm25 = BM25(
            [
                doc("pilates", "Aulas de pilates todos os dias."),
                doc("cross", "Treinos de cross training e aulas em grupo."),
                doc("endereco", "Avenida Exemplo, região centro-sul."),
            ]
        )

    def test_traz_o_documento_com_a_palavra_buscada(self):
        self.assertEqual(ids(self.bm25.search("pilates", k=3)), ["pilates"])

    def test_palavra_rara_pesa_mais_que_palavra_comum(self):
        self.assertEqual(ids(self.bm25.search("aulas de cross", k=3))[0], "cross")

    def test_nao_devolve_nada_quando_nenhuma_palavra_bate(self):
        self.assertEqual(self.bm25.search("natação", k=3), [])


class RRFTest(unittest.TestCase):
    def test_quem_vai_bem_nas_duas_listas_fica_na_frente(self):
        a, b, c = doc("a", "a"), doc("b", "b"), doc("c", "c")
        self.assertEqual(ids(rrf([[a, b], [c, b]])), ["b", "a", "c"])

    def test_o_peso_faz_uma_lista_valer_mais_que_a_outra(self):
        a, b = doc("a", "a"), doc("b", "b")
        self.assertEqual(ids(rrf([[a], [b]], weights=[1.0, 2.0])), ["b", "a"])

    def test_nao_repete_documentos(self):
        a = doc("a", "a")
        self.assertEqual(ids(rrf([[a], [a]])), ["a"])

    def test_rejeita_documento_sem_id_e_lista_vazia_de_pesos(self):
        sem_id = Document(page_content="texto sem id")
        with self.assertRaises(ValueError):
            rrf([[sem_id]])
        with self.assertRaises(ValueError):
            rrf([[doc("a", "a")]], weights=[])


class HybridRetrieverTest(unittest.TestCase):
    def test_junta_as_duas_buscas_e_respeita_o_k(self):
        pasta = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(pasta.cleanup)
        documentos = [
            doc("pilates", "Aulas de pilates."),
            doc("endereco", "Avenida Exemplo."),
            doc("app", "Aplicativo."),
        ]
        store = ensure_index(documentos, EmbeddingDePalavras(), pasta.name)
        retriever = HybridRetriever(vectorstore=store, bm25=BM25(documentos), k=2)

        achados = retriever.invoke("pilates")

        self.assertEqual(len(achados), 2)
        self.assertEqual(achados[0].id, "pilates")

    def test_threshold_de_distancia_descarta_consulta_fora_do_assunto(self):
        pasta = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(pasta.cleanup)
        documentos = [doc("pilates", "Aulas de pilates."), doc("endereco", "Avenida Exemplo.")]
        store = ensure_index(documentos, EmbeddingDePalavras(), pasta.name)
        retriever = HybridRetriever(
            vectorstore=store,
            bm25=BM25(documentos),
            k=2,
            max_vector_distance=0.5,
        )

        self.assertEqual(retriever.invoke("capital da franca"), [])


if __name__ == "__main__":
    unittest.main()
