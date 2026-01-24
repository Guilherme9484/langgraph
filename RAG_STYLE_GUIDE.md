# Guia de Consulta RAG (Conteúdo + Estilo Vall)

Este documento descreve como esperamos que a IA (RAG) consulte o Postgres para:

- Obter **assunto** (conteúdo) com base nos dados do canal (Valcapelli)
- Obter **como falar** (estilo) para responder no “jeito Vall”
- Retornar respostas com **metadados** (título, URL) e, quando fizer sentido, **timestamps** do trecho

## Visão geral das tabelas

- `videos`
  - `video_id`, `title`, `url`, `uploader`, `duration_seconds`
  - `yt_meta` (JSONB): metadados completos do yt-dlp (inclui `description`, stats, etc.)
  - `transcript_json` (JSONB): JSON bruto do pipeline (inclui `transcription.text` e `transcription.chunks[*].raw.segments`)

- `content_chunks`
  - Chunks “de assunto” (janela temporal) com `start_time`, `end_time`, `text`, `embedding`

- `style_events`
  - Trechos “de estilo” (muletas, bordões, padrões) com `start_time`, `end_time`, `text`, `signals`, `embedding`

- `style_profile_versions`
  - Perfil consolidado do estilo (heurístico e/ou Groq)

- `playlist_videos` (opcional)
  - Relação playlist → vídeo e posição

## Objetivo do RAG

Para responder bem, a IA deve combinar três fontes:

1. **Conteúdo (assunto)**: buscar em `content_chunks` por similaridade de embedding
2. **Estilo (como falar)**: buscar em `style_events` por similaridade e/ou usar `style_profile_versions` mais recente
3. **Metadados e rastreabilidade**: buscar em `videos` (título, url, descrição, etc.) e anexar timestamps dos trechos

## Passo a passo recomendado

### 1) Embedding da pergunta

Gerar embedding do texto do usuário usando o mesmo modelo do banco (por padrão):

- `PORTULAN/serafim-100m-portuguese-pt-sentence-encoder`

Armazenar em variável `:qvec` (vector 768).

### 2) Buscar conteúdo relevante (assunto)

Buscar top-K em `content_chunks`:

```sql
SELECT
  c.video_id,
  c.chunk_index,
  c.start_time,
  c.end_time,
  c.text,
  1 - (c.embedding <=> :qvec) AS score
FROM content_chunks c
WHERE c.embedding IS NOT NULL
ORDER BY c.embedding <=> :qvec
LIMIT :top_k;
```

Recomendação:

- `top_k`: 5–12
- Aplicar um limiar opcional: `score >= 0.25` (ajustável)

### 3) Buscar estilo relevante (como falar)

Buscar top-M em `style_events`:

```sql
SELECT
  s.video_id,
  s.event_type,
  s.start_time,
  s.end_time,
  s.text,
  s.signals,
  1 - (s.embedding <=> :qvec) AS score
FROM style_events s
WHERE s.embedding IS NOT NULL
ORDER BY s.embedding <=> :qvec
LIMIT :top_m;
```

Recomendação:

- `top_m`: 5–20
- Esses trechos funcionam como “exemplos de fala” e também ajudam a IA a aprender cadência e bordões.

### 4) Buscar perfil de estilo global mais recente

```sql
SELECT
  profile_json,
  source_stats,
  created_at
FROM style_profile_versions
WHERE scope = 'global'
ORDER BY created_at DESC
LIMIT 1;
```

Notas:

- O `profile_json` pode conter:
  - `heuristic`: perfil derivado de `style_events`
  - `groq`: perfil de estilo retornado pelo Groq (se disponível)

### 5) Buscar metadados dos vídeos citados

Pegar os `video_id` retornados nas buscas e buscar informações no `videos`:

```sql
SELECT
  v.video_id,
  v.title,
  v.url,
  v.uploader,
  v.duration_seconds,
  v.yt_meta,
  v.transcript_fetched_at
FROM videos v
WHERE v.video_id = ANY(:video_ids);
```

Sugestão: ao montar a resposta, sempre que citar um trecho, anexar:

- `title`
- `url`
- `start_time`–`end_time`

### 6) Montagem do prompt final

Montar um prompt com 3 blocos:

1) **Instruções de estilo (Vall)**

- Use o `profile_json` mais recente
- Use também 3–8 exemplos de `style_events.text`
- Use os `STYLE_MARKERS` (muletas e bordões) como guia

2) **Contexto de conteúdo (assunto)**

- Colocar os chunks relevantes com score e timestamps

3) **Pergunta do usuário**


#### Modelo de prompt (texto)

- Sistema:
  - “Você responde no estilo de fala do Valcapelli. Seja didático, humano, com cadência parecida e use conectores naturais. Evite inventar fatos. Quando citar algo, use o material fornecido.”

- Contexto de estilo:
  - `style_profile_versions.profile_json`
  - Exemplos curtos (3–8) de `style_events.text`

- Contexto de conteúdo:
  - Lista de `content_chunks` com:
    - `title`/`url`
    - `start_time`–`end_time`
    - `text`

- Pergunta:
  - Texto do usuário

### 7) Formato de resposta recomendado

A saída ideal deve ter:

- Um texto principal no “jeito Vall”
- Referências (se fizer sentido):
  - `Vídeo: <title>`
  - `Link: <url>`
  - `Trecho: <start_time>s–<end_time>s`

## Estratégias de qualidade

- Preferir `content_chunks` para “assunto” (sem granularidade excessiva)
- Preferir `style_events` para “como falar”
- Usar `yt_meta.description` para contextualizar o vídeo quando necessário
- Se a pergunta não tiver match bom, responder com:
  - perguntas de clarificação
  - ou orientação geral, sem afirmar detalhes

## Observações de performance

- `pgvector` está configurado com índice HNSW.
- Para cargas maiores, evitar `top_k` muito alto.

## Debug rápido (SQL)

Ver os últimos chunks inseridos:

```sql
SELECT v.title, c.start_time, c.end_time, LEFT(c.text, 200)
FROM content_chunks c
JOIN videos v ON v.video_id = c.video_id
ORDER BY c.created_at DESC
LIMIT 20;
```

Ver os últimos eventos de estilo:

```sql
SELECT v.title, s.event_type, s.start_time, s.end_time, LEFT(s.text, 200)
FROM style_events s
JOIN videos v ON v.video_id = s.video_id
ORDER BY s.created_at DESC
LIMIT 20;
```
