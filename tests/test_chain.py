"""Testes da geração: o que vai para o modelo e o que volta."""

import unittest

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from rubini_rag.chain import NAO_SEI, build_chain, is_nao_sei

ENDERECO = Document(id="endereco#0", page_content="Studio\nOnde fica?\nRua Paraíba, 1317.")


def retriever_que_devolve(*documentos):
    return RunnableLambda(lambda pergunta: list(documentos))


class ModeloFalso:
    def __init__(self, resposta):
        self.resposta = resposta
        self.recebido = []

    def como_runnable(self):
        def responder(prompt):
            self.recebido.append(prompt.to_messages())
            return AIMessage(content=self.resposta)

        return RunnableLambda(responder)


class ChainTest(unittest.TestCase):
    def test_devolve_a_resposta_e_os_trechos_usados(self):
        modelo = ModeloFalso("Na Rua Paraíba, 1317.")
        saida = build_chain(retriever_que_devolve(ENDERECO), modelo.como_runnable()).invoke("Onde fica?")
        self.assertEqual(saida["answer"], "Na Rua Paraíba, 1317.")
        self.assertEqual(saida["documents"], [ENDERECO])
        self.assertEqual(saida["question"], "Onde fica?")

    def test_o_modelo_recebe_as_regras_o_contexto_e_a_pergunta(self):
        modelo = ModeloFalso("ok")
        build_chain(retriever_que_devolve(ENDERECO), modelo.como_runnable()).invoke("Onde fica?")
        sistema, pessoa = [mensagem.content for mensagem in modelo.recebido[0]]
        self.assertIn(NAO_SEI, sistema)
        self.assertIn("Rua Paraíba, 1317.", pessoa)
        self.assertIn("Onde fica?", pessoa)

    def test_chaves_no_texto_nao_quebram_o_prompt(self):
        modelo = ModeloFalso("ok")
        build_chain(retriever_que_devolve(ENDERECO), modelo.como_runnable()).invoke("O que é {isto}?")
        self.assertIn("{isto}", modelo.recebido[0][1].content)

    def test_sem_nenhum_trecho_responde_nao_sei_sem_chamar_o_modelo(self):
        modelo = ModeloFalso("inventado")
        saida = build_chain(retriever_que_devolve(), modelo.como_runnable()).invoke("Qualquer coisa?")
        self.assertEqual(saida["answer"], NAO_SEI)
        self.assertEqual(modelo.recebido, [])


class IsNaoSeiTest(unittest.TestCase):
    def test_reconhece_a_frase_combinada_e_variacoes_de_escrita(self):
        for texto in (NAO_SEI, "não sei.", "  Nao sei, essa informação não está no FAQ."):
            self.assertTrue(is_nao_sei(texto), texto)

    def test_uma_resposta_com_conteudo_nao_conta(self):
        for texto in ("O studio fica na Savassi.", "Não seiscentos reais.", "Sim, mas não sei o preço."):
            self.assertFalse(is_nao_sei(texto), texto)


if __name__ == "__main__":
    unittest.main()
