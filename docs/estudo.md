# Guia de estudo: o projeto do zero

Uma sessão por bloco. Em cada um: o conceito, o que abrir, o que rodar e o que responder numa entrevista.
Os comandos são rodados na pasta do projeto.

## 1. O que é RAG

Um modelo de linguagem não conhece o seu studio e, sem informação, pode inventar. RAG é uma prova com consulta:
primeiro **buscar** o material, depois **responder** olhando para ele.

- Abra: o desenho de arquitetura no [README](../README.md).
- Pergunta: por que não colocar o FAQ inteiro no prompt?
- Resposta: aqui até caberia. O RAG compensa quando a base cresce: manda menos texto (custo e foco) e mostra
  de onde veio a resposta. Saber dizer isso mostra que você não usa RAG por moda.

## 2. Base de conhecimento

Se o FAQ estiver errado ou velho, o sistema responde errado com segurança.

- Abra: [`data/faq.md`](../data/faq.md) e [`faq.py`](../src/rubini_rag/faq.py).
- Pergunta: para que serve o `id` de cada pergunta?
- Resposta: a avaliação aponta para ele, então posso reescrever o texto sem refazer o gabarito.

## 3. Chunking

Chunk é o trecho que a busca devolve. Pequeno demais, corta a ideia; grande demais, mistura assuntos.

- Abra: [`chunking.py`](../src/rubini_rag/chunking.py).
- Rode:

```powershell
.venv\Scripts\python experiments\compare_chunking.py
```

- Pergunta: como você escolheu o tamanho?
- Resposta: o FAQ já tem estrutura, então um chunk por pergunta. Medi o corte por tamanho: ou partia respostas
  ou misturava assuntos.

## 4. Embeddings e banco vetorial

Embedding é uma lista de 384 números que representa o significado de um texto. Textos com sentido parecido
ficam próximos. O Chroma guarda essas listas e acha as mais próximas da pergunta.

- Abra: [`index.py`](../src/rubini_rag/index.py).
- Pergunta: o que são os prefixos `query:` e `passage:`?
- Resposta: o modelo E5 foi treinado assim, para diferenciar pergunta de documento. Descobri que a biblioteca
  não os coloca sozinha.
- Pergunta: o que acontece quando o FAQ muda?
- Resposta: o índice compara o conteúdo guardado com o atual e se refaz.

## 5. BM25 e busca híbrida

A busca vetorial entende sinônimos, mas pode errar nomes exatos. O BM25 compara palavras: palavra rara vale
mais, repetição ajuda cada vez menos e texto longo não leva vantagem só por ser longo. O RRF junta as duas
listas somando `peso / (60 + posição)`.

- Abra: [`retrieval.py`](../src/rubini_rag/retrieval.py).
- Rode:

```powershell
.venv\Scripts\python experiments\tune_fusion.py
```

- Pergunta: busca híbrida é sempre melhor?
- Resposta: **não, e eu medi.** Ela ganhou nas perguntas com termos exatos e perdeu nas reescritas com outras
  palavras. Esta é a sua melhor história de entrevista.

## 6. Geração e "não sei"

O prompt manda responder só com o contexto e dá a frase exata para quando não houver resposta.

- Abra: [`chain.py`](../src/rubini_rag/chain.py).
- Rode:

```powershell
.venv\Scripts\python -m rubini_rag ask "vocês têm aula de natação?" --show-context
```

- Pergunta: o prompt garante que o modelo não invente?
- Resposta: não garante, reduz. Por isso existe a avaliação.

## 7. Avaliação

Separar as duas partes diz **onde** está o erro: se o trecho certo não veio, o problema é a busca; se veio e a
resposta saiu ruim, é o prompt ou o modelo.

- Abra: [`dataset.jsonl`](../eval/dataset.jsonl), [`metrics.py`](../eval/metrics.py),
  [`judge.py`](../eval/judge.py), [`thresholds.toml`](../eval/thresholds.toml).
- Rode:

```powershell
.venv\Scripts\python eval\run_eval.py --only retrieval
```

- Pergunta: o que é faithfulness?
- Resposta: quebro a resposta em afirmações e calculo quantas o contexto sustenta.
- Pergunta: como confiar num juiz que é um modelo?
- Resposta: testo o juiz com casos de resultado conhecido, e ainda assim leio as reprovações.
- Pergunta: por que não ajustar o sistema olhando a avaliação?
- Resposta: seria estudar com o gabarito. Separei um conjunto de ajuste.

## 8. Testes, Docker e CI

Teste automático confere o código (tem resposta certa). Avaliação mede a qualidade (tem nota). O Docker leva o
programa com suas dependências. O CI roda tudo a cada push e barra o que piorou.

- Abra: [`tests/`](../tests), [`Dockerfile`](../Dockerfile), [`eval.yml`](../.github/workflows/eval.yml).
- Pergunta: por que dois jobs?
- Resposta: o da busca é rápido, grátis e não precisa de segredo; o das respostas só roda se o primeiro passar.

## Exercícios

1. Acrescente uma pergunta ao FAQ e uma ao `dataset.jsonl`, e rode a avaliação.
2. Mude `TOP_K` para 2 em [`config.py`](../src/rubini_rag/config.py). Que nota cai?
3. Tente resolver a falha `desmarcar`. Meça no `dev.jsonl` antes de olhar a avaliação.
4. Apague a regra 4 do prompt e pergunte o valor do Diamante.
