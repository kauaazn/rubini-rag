"""Testes de configuração do LLM e da linha de comando sem chave de API."""

import io
import os
import unittest
from unittest import mock

from rubini_rag import __main__ as cli
from rubini_rag.llm import MissingKeyError, make_llm, rate_limiter


class LlmConfigTest(unittest.TestCase):
    def test_rate_limiter_rejeita_zero_negativo_ou_texto(self):
        for valor in ("0", "-5", "nan", "inf", "abc"):
            with mock.patch.dict(os.environ, {"RAG_LLM_RPM": valor}, clear=False), self.assertRaises(ValueError):
                rate_limiter()

    def test_make_llm_falha_sem_chave(self):
        with (
            mock.patch("rubini_rag.llm.load_dotenv"),
            mock.patch.dict(os.environ, {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}, clear=False),
            self.assertRaises(MissingKeyError),
        ):
            make_llm()


class CliTest(unittest.TestCase):
    def test_ask_valida_chave_antes_de_carregar_retriever(self):
        err = io.StringIO()
        with (
            mock.patch("sys.stderr", err),
            mock.patch("rubini_rag.llm.load_dotenv"),
            mock.patch.dict(os.environ, {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}, clear=False),
            mock.patch("rubini_rag.pipeline.build_retriever", side_effect=AssertionError("não deveria carregar")),
        ):
            code = cli.main(["ask", "Onde fica?"])
        self.assertEqual(code, 2)
        self.assertIn("GEMINI_API_KEY", err.getvalue())


if __name__ == "__main__":
    unittest.main()
