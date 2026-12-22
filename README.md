# rubini-rag

Perguntas e respostas sobre o studio **Rubini Training** com RAG (Retrieval-Augmented Generation):
o sistema busca os trechos do FAQ que tratam da pergunta e o modelo responde **só com base neles**.
Quando a informação não está no FAQ, a resposta é "não sei".

Projeto de estudo, separado do site e do chatbot que estão em produção. Todos os dados identificáveis
(nomes da equipe, CREF, WhatsApp, endereço exato e redes sociais) foram anonimizados para publicação aberta
(veja [`docs/faq-validacao.md`](docs/faq-validacao.md)).
Para entender cada peça, siga o [guia de estudo](docs/estudo.md).

## Arquitetura

```
1. INDEXAÇÃO (refeita sozinha quando o FAQ muda)
   data/faq.md → chunking ─┬→ embeddings (E5, local) → Chroma (disco)
                           └→ índice BM25 (memória)

2. CONSULTA (a cada pergunta)
   pergunta ─┬→ busca vetorial (10) ─┐
             └→ busca BM25 (10) ─────┴→ fusão RRF → 4 melhores trechos
             → prompt "só com o contexto" → Gemini → resposta ou "não sei"

3. AVALIAÇÃO (a cada push)
   26 perguntas ─┬→ nota da busca (sem chave) ──────┐
                 └→ respostas → LLM juiz → notas ───┴→ abaixo do limite: falha
```

| Pasta ou arquivo | Conteúdo |
|---|---|
| `data/faq.md` | A base de conhecimento, 42 perguntas |
| `src/rubini_rag/` | `faq` (leitura), `chunking`, `index` (embeddings e Chroma), `retrieval` (BM25, RRF), `chain` (prompt), `llm`, `pipeline`, `__main__` (linha de comando), `config` |
| `eval/` | Perguntas (`dataset.jsonl`), perguntas de ajuste (`dev.jsonl`), métricas, juiz, `run_eval.py`, limites |
| `experiments/` | Medições que sustentam as decisões de chunking e de fusão |
| `tests/` | Testes automáticos, sem chave e sem baixar modelo |

## Como rodar

Python 3.12, na pasta do projeto:

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\python -m pip install -e . -c constraints.txt
```

```powershell
.venv\Scripts\python -m unittest discover -s tests -v
```

Ver os trechos que a busca encontra (sem chave; na primeira vez baixa o modelo, cerca de 490 MB):

```powershell
.venv\Scripts\python -m rubini_rag search "onde vocês ficam?"
```

Responder e avaliar precisam da variável de ambiente `GEMINI_API_KEY`:

```powershell
.venv\Scripts\python -m rubini_rag ask "tem plano para idosos?" --show-context
```

```powershell
.venv\Scripts\python eval\run_eval.py --only retrieval
```

```powershell
.venv\Scripts\python eval\run_eval.py
```

A avaliação completa leva cerca de 5 minutos, porque as chamadas são espaçadas para caber na cota gratuita.

### Com Docker

```powershell
docker build -t rubini-rag .
```

```powershell
docker run --rm -e GEMINI_API_KEY rubini-rag ask "tem plano para idosos?"
```

```powershell
docker run --rm --entrypoint python rubini-rag eval/run_eval.py --only retrieval
```

A imagem tem 3,4 GB: leva o `torch` (versão só de CPU) e o modelo de embeddings, para não baixar nada ao rodar.

## Resultados da avaliação

Medido em 22 de dezembro de 2026 sobre o FAQ anonimizado, com `gemini-3.5-flash-lite` gerando e julgando.
O artefato completo e auditável dessa execução está versionado em [`eval/results/baseline.json`](eval/results/baseline.json).

### Busca (20 perguntas com resposta no FAQ)

| Busca | hit@1 | hit@4 | MRR |
|---|---:|---:|---:|
| Só vetorial | 0,80 | **1,00** | **0,88** |
| Só BM25 | 0,55 | 0,80 | 0,63 |
| **Híbrida (em uso)** | 0,75 | 0,90 | 0,80 |

- **hit@k:** em quantas perguntas um trecho que responde ficou entre os k primeiros.
- **MRR:** média de 1/posição do primeiro trecho certo.

### Respostas (26 perguntas)

| Métrica | O que mede | Nota | Mínimo |
|---|---|---:|---:|
| faithfulness | Do que foi afirmado, quanto está no contexto | 0,99 | 0,90 |
| answer_relevance | A resposta trata da pergunta | 0,90 | 0,85 |
| correctness | Concorda com o gabarito | 0,90 | 0,85 |
| refusal_accuracy | Disse "não sei" nas 6 sem resposta | 1,00 | 0,80 |

### O que a avaliação mostrou

1. **A híbrida não ganhou da vetorial neste conjunto.** As perguntas usam palavras diferentes das do FAQ, onde
   o BM25 ajuda pouco. Em [`eval/dev.jsonl`](eval/dev.jsonl), com nomes e termos exatos, a híbrida ganha das duas:

   | Busca (16 perguntas de ajuste) | hit@1 | hit@4 | MRR |
   |---|---:|---:|---:|
   | Só vetorial | 0,69 | 0,88 | 0,76 |
   | Só BM25 | 0,75 | 0,88 | 0,81 |
   | Híbrida | **0,81** | **0,94** | **0,88** |

2. **Peso 2 para a vetorial** ([`experiments/tune_fusion.py`](experiments/tune_fusion.py)). Com peso 1 o hit@4
   da avaliação era 0,90; com 2, 0,95. No ajuste, os pesos 1, 1,5 e 2 empatam, e o desempate levou a avaliação
   em conta: por isso o número da híbrida é um pouco otimista.
3. **"Sob consulta" virava "não sei".** À pergunta "Qual o valor da mensalidade do Diamante?" o modelo recusava,
   mesmo com o trecho certo no contexto. Uma regra no prompt corrigiu.
4. **Falha conhecida:** "Preciso desmarcar o treino de amanhã" não encontra `remarcar-cancelar`. A palavra
   "treino" puxa os trechos de planos. A resposta sai "não sei", que é o erro seguro.

## Decisões

| Tema | Escolha | Por quê | Alternativa considerada |
|---|---|---|---|
| Orquestração | LangChain | Requisito do projeto | Escrever tudo à mão |
| Banco vetorial | Chroma local | Sem servidor, suficiente para um FAQ | pgvector: exige Postgres no CI e no Docker |
| Embeddings | `intfloat/multilingual-e5-small`, local, versão fixa | Grátis e reproduzível; avalia a busca sem chave | API de embeddings: cota e rede |
| Palavra-chave | BM25 escrito no projeto, com radical em português | Transparente e testável | Biblioteca pronta |
| Fusão | RRF com peso, escrito no projeto | Usa posições, então não mistura escalas diferentes | `EnsembleRetriever`, no `langchain-classic`, com manutenção só de segurança anunciada até dezembro de 2026 |
| LLM | `gemini-3.5-flash-lite` | Tem nível gratuito | Claude (pago) |
| Métricas | Próprias | Dá para explicar cada número | RAGAS |

No nível gratuito do Gemini, o Google usa os dados enviados para melhorar produtos. Por isso o projeto
só usa o conteúdo público do FAQ, nunca dados de alunos.

## Base de conhecimento

[`data/faq.md`](data/faq.md) é a fonte da verdade. Cada pergunta segue este formato:

```markdown
## Categoria

### A pergunta, como alguém faria
<!-- id: identificador-curto -->
A resposta, que precisa fazer sentido sozinha.
```

O `id` não muda quando a pergunta é reescrita. É por ele que a avaliação aponta o trecho certo.
Detalhes de curadoria e anonimização estão em [`docs/faq-validacao.md`](docs/faq-validacao.md).

## Chunking

**Cada pergunta com sua resposta é um chunk.** São 42 chunks, de 125 a 483 caracteres (mediana 232),
no máximo 114 tokens, bem abaixo dos 512 que o modelo de embeddings lê.
A categoria e a pergunta vão dentro do texto: ajudam a busca e fazem o trecho se explicar sozinho.

Cortar só por tamanho, medido em [`experiments/compare_chunking.py`](experiments/compare_chunking.py):

| Tamanho | Overlap | Chunks | Respostas inteiras | Chunks com assuntos misturados |
|---:|---:|---:|---:|---:|
| 150 | 0 | 113 | 4 de 42 | 0 |
| 150 | 50 | 118 | 4 de 42 | 0 |
| 300 | 0 | 52 | 36 de 42 | 0 |
| 300 | 50 | 52 | 36 de 42 | 0 |
| 600 | 100 | 22 | 42 de 42 | 16 |
| 1500 | 200 | 8 | 42 de 42 | 8 |

Tamanho pequeno corta respostas; tamanho grande junta assuntos. Cortar pela estrutura evita os dois.
A medição é sobre a integridade dos trechos; o efeito de cada corte na busca não foi comparado.

**Limite de 600 e overlap de 100** são uma rede de segurança, porque nenhuma resposta atual é dividida.
600 deixa margem acima do maior chunk (483). 100 é cerca de uma frase (a mediana no FAQ é 96).

## CI

[`.github/workflows/eval.yml`](.github/workflows/eval.yml) tem três jobs a cada push:

1. **lint e typecheck:** `ruff` e `mypy`;
2. **testes e busca:** 64 testes unitários e avaliação de retrieval sem chave, publicando `eval/results/latest.json` como artifact;
3. **respostas:** usa o segredo `GEMINI_API_KEY` (não roda em PRs nem em forks sem segredo) e publica `eval/results/latest.json`.

Para versionar um baseline reproduzível com metadados (commit SHA, modelos e parâmetros), rode:

```powershell
python eval/run_eval.py --output eval/results/baseline.json
```

`run_eval.py` sai com **0** se aprovou, **1** se alguma nota ficou abaixo do limite
([`eval/thresholds.toml`](eval/thresholds.toml)) e **2** se não conseguiu avaliar (sem chave, cota ou rede).

Na primeira execução no GitHub, em 8 de dezembro de 2026, o job de testes e busca passou em cerca de 2 minutos.
O job de respostas só passa depois que o segredo é cadastrado no repositório.

## Limites desta avaliação

- São poucas perguntas: cada uma vale 5 pontos percentuais.
- O FAQ e as perguntas foram escritos pelo mesmo autor, com ajuda de IA. Perguntas reais de clientes
  (sem dados pessoais) seriam um teste melhor.
- O mesmo modelo gera e julga, o que pode inflar as notas. Antes de cada avaliação o juiz precisa acertar três
  casos conhecidos (uma resposta boa, uma inventada e uma fora do assunto). `RAG_JUDGE_MODEL` troca o juiz.
- As respostas variam entre execuções, porque o modelo ignora o parâmetro de temperatura.
