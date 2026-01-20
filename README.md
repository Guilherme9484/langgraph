# LangGraph + LangChain (RAG com pgvector) - Projeto de estudo

Projeto publico focado em estudo e pratica de:

- **Agentes com LangGraph** (grafo de execucao)
- **RAG com Postgres + pgvector** (busca vetorial em tabelas `langchain_pg_collection` e `langchain_pg_embedding`)
- **Embeddings com OpenAI** (ex.: `text-embedding-3-large`, dim 1536)
- **LLM com Groq** para orquestracao/resposta
- **Observabilidade com LangSmith**

O agente principal e a **Clara**, uma assistente de bem-estar. O sistema usa um retriever interno para buscar conteudo no vetor e um classificador de camada para escolher o prompt correto.

## Arquitetura (alto nivel)

Fluxo do LangGraph:

- **memory**: extrai/guarda informacoes basicas (ex.: nome)
- **stage**: uma IA interna classifica a camada (`inicial`, `engajado`, `profundo`)
- **retriever (RAG)**: consulta Postgres/pgvector (somente leitura) e gera um resumo
- **clara**: responde ao usuario em **2-3 frases curtas** e termina com **1 pergunta**

## Requisitos

- Python 3.11+ (testado no Windows)
- Acesso a um Postgres com pgvector
- Chave da Groq (LLM)
- Chave da OpenAI **apenas para embeddings**

## Setup (Windows)

### 1) Instalar dependencias

```bash
py -m pip install -r requirements.txt
```

### 2) Configurar variaveis de ambiente

Copie o exemplo:

```bash
copy .env.example .env
```

Preencha no `.env` (ou no arquivo `env`):

- `LLM_PROVIDER=groq`
- `GROQ_API_KEY=...`
- `GROQ_MODEL=llama-3.3-70b-versatile`
- `OPENAI_API_KEY=...` (usada somente para embeddings)
- `VECTOR_DATABASE_URL=postgresql://...` (Postgres com pgvector)
- `EMBEDDING_MODEL=text-embedding-3-large`
- `EMBEDDING_DIMENSION=1536`

### 3) Rodar

No PowerShell:

```powershell
$env:PYTHONPATH="src"
py -m ai_agent.main
```

Para exportar o grafo em Mermaid:

- `EXPORT_GRAPH_MERMAID=true`

Isso gera `graph.mmd` no root.

## LangSmith (tracing)

Preencha no `.env`:

- `LANGCHAIN_TRACING_V2=true`
- `LANGCHAIN_API_KEY=...` (ou `LANGSMITH_API_KEY=...`)
- `LANGCHAIN_PROJECT=langgraph-local` (nome do projeto no dashboard)
- `LANGCHAIN_ENDPOINT=https://api.smith.langchain.com`

Se voce estiver usando `LANGSMITH_PROJECT`, remova `LANGCHAIN_PROJECT` para evitar conflito.

## Notas importantes

- **Segredos**: nunca commite suas chaves. Este repo ignora `.env` e `env` via `.gitignore`.
- **Somente leitura no banco**: o codigo faz apenas consultas `SELECT` no Postgres.

## Estrutura de pastas

- `src/ai_agent/main.py`: CLI
- `src/ai_agent/graph.py`: definicao do LangGraph
- `src/ai_agent/retriever_agent.py`: RAG + sumarizacao
- `src/ai_agent/vector_store.py`: busca vetorial via SQL (psycopg)
- `src/ai_agent/stage_classifier.py`: IA para classificar camada
- `src/ai_agent/prompts/stages.yaml`: prompts por camada

## Contribuicao

Sugestoes e PRs sao bem-vindos. Ideias de evolucao:

- memoria mais robusta (user_type, condicoes mencionadas)
- ferramenta de "segunda busca" guiada pela Clara
- testes automatizados para consultas do RAG
