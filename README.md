# 🎸 Chatbot de Música com RAG

Chatbot em Python e FastAPI que responde perguntas sobre teoria musical, harmonia, ritmo, baixo elétrico e gêneros, usando RAG (Retrieval-Augmented Generation). Ele tem a própria base de conhecimento, guardada num banco SQLite, e sempre mostra de onde tirou cada resposta.

> Projeto de portfólio. Os 26 textos da base (cerca de 110 mil caracteres) foram escritos do zero para este projeto. Roda inteiro na sua máquina, sem chave de API; se você tiver uma, ele passa a usar um LLM de verdade.

**[▶️ Abrir a demonstração online](https://joaovictorpachecoferreira.github.io/Chatbot-RAG/)**: o mesmo chatbot rodando no navegador, sem servidor. A primeira carga leva alguns segundos.

[English summary below](#english-summary)

## O que ele faz

- Responde em português citando as fontes no texto ([1], [2]) e lista os trechos usados, com a seção e a nota de similaridade.
- Recusa o que não está na base: "Qual o melhor time de futebol?" recebe "Não encontrei essa informação nos documentos disponíveis", em vez de uma resposta inventada.
- Guarda tudo num SQLite: documentos, trechos e o cache de embeddings. Reiniciar não reprocessa nada, e só os arquivos que mudaram são regravados.
- Aceita novos documentos pela API, sem reconstruir a imagem.
- Tem uma tela de chat no navegador, uma API REST documentada e uma linha de comando.
- Mede a própria qualidade com 67 perguntas de avaliação (hit@1, hit@3 e MRR), e o CI falha se a busca piorar.

```
$ chatbot-rag perguntar "O que é uma cadência de engano?"
Cadência de engano (interrompida): V → vi. O ouvido espera o I e recebe o vi. Em Dó: G → Am.
É usada para prolongar uma seção ou criar surpresa. [1]

 *[1] harmonia-funcional-e-cadencias.md > Harmonia funcional e cadências > Cadências (similaridade 1.08)
  [2] harmonia-funcional-e-cadencias.md > Harmonia funcional e cadências > Cadências (similaridade 0.56)
```

## A base de conhecimento

| Área | Documentos |
|---|---|
| Fundamentos | som e frequência, notas e notação, intervalos, afinação e temperamento |
| Escalas | maiores e menores, ciclo de quintas e armaduras, modos gregos, pentatônica e blues |
| Harmonia | tríades, tétrades e extensões, campo harmônico, harmonia funcional e cadências, progressões comuns, contraponto e condução de vozes |
| Ritmo e forma | figuras, compasso e andamento, dinâmica e expressão, forma musical |
| Instrumentos | baixo elétrico, tablatura e leitura, instrumentos e orquestra |
| Estilos e história | rock e metal (incluindo nu metal e djent), gêneros brasileiros, história da música ocidental |
| Prática | produção e áudio, percepção e estudo, glossário |

Os arquivos ficam em [`base_conhecimento/`](base_conhecimento) em Markdown. Ao iniciar, o chatbot grava no banco só o que mudou na pasta.

## Como funciona

```mermaid
flowchart LR
    A[base_conhecimento/*.md] -->|sincroniza o que mudou| DB[(SQLite<br/>documentos, trechos,<br/>cache de embeddings)]
    API[POST /documents] --> DB
    DB --> C[Trechos por seção<br/>com sobreposição]
    C --> E[Embeddings<br/>TF-IDF local ou OpenAI]
    E --> I[Índice vetorial]
    Q[Pergunta] --> I
    I --> R[Reordenação lexical<br/>e filtro de cobertura]
    R -->|nada relevante| N[Não encontrei]
    R --> G[Geração<br/>extrativa local ou LLM]
    G --> S[Resposta com fontes]
```

1. **Divide** cada documento em trechos que respeitam as seções do Markdown (um trecho nunca mistura dois assuntos), com sobreposição entre trechos longos. Itens de lista e linhas de tabela nunca são cortados ao meio.
2. **Busca** em dois estágios: primeiro pega candidatos por similaridade de cosseno, depois reordena olhando o título da seção e a frase que melhor responde à pergunta.
3. **Recusa** quando os trechos não cobrem as palavras importantes da pergunta (ponderadas pela raridade), o que evita respostas confiantes para assuntos fora da base.
4. **Responde**:
   - no modo local, escolhe as frases mais relevantes dos trechos e cita cada uma;
   - com chave de API, manda os trechos para o LLM com instruções para usar só o contexto, citar as fontes e tratar o conteúdo dos documentos como dado, não como instrução (proteção contra prompt injection).

O texto em português é normalizado (sem acentos, plurais simples no singular, ♯ e ♭ por extenso, prefixos para pegar variações como "dominante" e "dominantes").

## Como rodar

### Local

Precisa de Python 3.10 ou mais novo.

```bash
git clone https://github.com/Joaovictorpachecoferreira/Chatbot-RAG.git
cd Chatbot-RAG
python -m venv .venv && source .venv/bin/activate   # no Windows: .venv\Scripts\activate
pip install -e ".[dev]"

chatbot-rag servir          # abra http://127.0.0.1:8000
```

Ou direto no terminal:

```bash
chatbot-rag perguntar "Quantos semitons tem uma terça maior?"
chatbot-rag carregar        # sincroniza a pasta com o banco e mostra o tamanho da base
chatbot-rag avaliar         # roda as 67 perguntas de avaliação
```

### Docker

```bash
docker compose up --build   # http://localhost:8000
```

O banco fica no volume `dados`, então sobrevive a reinícios do container. A imagem roda com um usuário sem privilégios e tem healthcheck.

### Demonstração online (GitHub Pages)

O GitHub Pages só hospeda arquivos estáticos, então a versão online usa o [Pyodide](https://pyodide.org) para rodar o Python no próprio navegador. A tela de chat é a mesma, e as chamadas a `/ask` e `/health` são respondidas pelo mesmo pacote `chatbot_rag`, com a base de conhecimento num SQLite em memória. Só o modo local funciona ali, sem LLM externo.

```bash
python scripts/build_pages.py   # monta o site em _site/
```

O workflow `.github/workflows/pages.yml` monta e publica o site a cada push na `main`.

### Com um LLM de verdade

Copie `.env.example` para `.env` e preencha `OPENAI_API_KEY`. Qualquer API compatível com a da OpenAI funciona, trocando `OPENAI_BASE_URL`. A chave só é lida do ambiente e nunca fica no código. Com `RAG_EMBEDDINGS=openai`, os vetores calculados ficam em cache no SQLite e não são pedidos de novo.

## API

A documentação interativa fica em `/docs`.

| Método | Rota | O que faz |
|---|---|---|
| GET | `/` | tela de chat |
| GET | `/health` | status, tamanho da base e provedores em uso |
| POST | `/ask` | `{"question": "...", "top_k": 4}` → resposta, fontes, tempo e tokens |
| GET | `/documents` | lista os documentos do banco |
| POST | `/documents` | adiciona ou substitui um documento (`{"name": "x.md", "content": "..."}`) |
| DELETE | `/documents/{name}` | remove um documento |
| POST | `/reindex` | relê a pasta da base; documentos enviados pela API são mantidos |

```bash
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "Qual a nota característica do modo lídio?"}'
```

## Avaliação

[`avaliacao/perguntas.json`](avaliacao/perguntas.json) tem 67 perguntas, cada uma com o documento que deveria ser encontrado. Resultado atual no modo local:

| Métrica | Valor |
|---|---|
| hit@1 (documento certo em 1º) | 88% |
| hit@3 (documento certo entre os 3 primeiros) | 97% |
| MRR | 0,92 |

As duas perguntas que ainda erram estão no relatório do comando `chatbot-rag avaliar`. Uma delas pergunta pela nota "C", e letras soltas são descartadas na busca local, uma limitação conhecida do TF-IDF.

## Configuração

| Variável | Padrão | Para que serve |
|---|---|---|
| `RAG_DOCS_DIR` | `base_conhecimento` | pasta com os documentos |
| `RAG_DB_PATH` | `dados/chatbot.db` | arquivo do banco SQLite |
| `RAG_LLM_PROVIDER` | `auto` | `auto`, `local` ou `openai` |
| `RAG_EMBEDDINGS` | `local` | `local` (TF-IDF) ou `openai` |
| `OPENAI_API_KEY` | vazio | chave da API, só se quiser um LLM |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | qualquer API compatível |
| `OPENAI_CHAT_MODEL` | `gpt-4o-mini` | modelo de chat |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | modelo de embeddings |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `700` / `120` | tamanho e sobreposição dos trechos |
| `RAG_TOP_K` | `4` | quantos trechos vão para a resposta |
| `RAG_MIN_SCORE` | `0.08` | similaridade mínima de um trecho |
| `RAG_MIN_COVERAGE` | `0.5` | quanto da pergunta os trechos precisam cobrir (modo local) |

## Testes

```bash
pytest -q
```

Os testes cobrem normalização de texto, divisão em trechos, o banco SQLite, busca, geração local, as chamadas à API da OpenAI (com um servidor falso, sem rede), o fluxo completo, as rotas da API, a configuração, a linha de comando e a meta de qualidade da avaliação e a montagem do site estático. O CI roda tudo em Python 3.10, 3.12 e 3.13, mais o lint, a avaliação e um teste do container.

## Estrutura

```
src/chatbot_rag/
  api.py          rotas FastAPI
  pipeline.py     fluxo de RAG: sincroniza, busca, reordena e responde
  storage.py      banco SQLite
  documents.py    leitura e divisão em trechos
  embeddings.py   TF-IDF local e embeddings da OpenAI
  index.py        índice vetorial
  lexical.py      reordenação e escolha de frases
  llm.py          geração extrativa local e LLM compatível com OpenAI
  prompts.py      prompt do sistema
  evaluation.py   métricas de busca
  cli.py          linha de comando
  static/         tela de chat
base_conhecimento/  26 textos sobre música
avaliacao/          perguntas de avaliação
pages/              demonstração online (ponte com o Pyodide)
scripts/            monta o site do GitHub Pages
```

## Licença

MIT.

---

## English summary

A music theory chatbot built with Python and FastAPI using Retrieval-Augmented Generation. It ships with its own knowledge base (26 original Portuguese articles, about 110k characters, on intervals, scales, modes, harmony, rhythm, form, electric bass, rock/metal and Brazilian genres) stored in SQLite together with chunks and an embedding cache.

- Runs fully offline with TF-IDF embeddings and an extractive answer generator; set `OPENAI_API_KEY` (or any OpenAI-compatible endpoint) to use a real LLM.
- Section-aware chunking, two-stage retrieval (cosine similarity plus lexical reranking) and a coverage guardrail that refuses out-of-domain questions instead of making things up.
- Every answer cites its sources; the LLM prompt treats retrieved text as data to resist prompt injection.
- REST API (ask, add/remove documents, reindex), a small web chat UI and a CLI.
- Retrieval evaluation on 67 labeled questions: hit@1 88%, hit@3 97%, MRR 0.92, enforced in CI.
- [Live demo](https://joaovictorpachecoferreira.github.io/Chatbot-RAG/) on GitHub Pages: the same package runs in the browser with Pyodide.
- Docker image (non-root, healthcheck, persistent volume), 51 tests, GitHub Actions on Python 3.10 to 3.13.

```bash
pip install -e ".[dev]" && chatbot-rag servir    # or: docker compose up --build
```
