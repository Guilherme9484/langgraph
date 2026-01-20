from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import psycopg
from langchain_openai import OpenAIEmbeddings


@dataclass(frozen=True)
class VectorSearchSettings:
    vector_database_url: str
    openai_api_key: str
    embedding_model: str
    embedding_dimension: int


def _embeddings(settings: VectorSearchSettings) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        api_key=settings.openai_api_key,
        model=settings.embedding_model,
        dimensions=settings.embedding_dimension,
    )


def _to_pgvector_literal(values: Sequence[float]) -> str:
    return "[" + ",".join(f"{float(v):.10f}" for v in values) + "]"


def similarity_search_with_score(
    settings: VectorSearchSettings,
    query: str,
    collection_id: str,
    k: int,
) -> list[tuple[float, str]]:
    embedder = _embeddings(settings)
    query_vec = embedder.embed_query(query)
    vec_literal = _to_pgvector_literal(query_vec)

    with psycopg.connect(settings.vector_database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "\n".join(
                    [
                        "select e.document, (e.embedding <=> (%s)::vector) as distance",
                        "from langchain_pg_embedding e",
                        "where e.collection_id = (%s)::uuid",
                        "order by distance asc",
                        "limit %s",
                    ]
                ),
                (vec_literal, collection_id, k),
            )
            rows: Sequence[tuple[str, float]] = cur.fetchall()

    out: list[tuple[float, str]] = []
    for document, distance in rows:
        out.append((float(distance), document))
    return out


def search_many_collections(
    settings: VectorSearchSettings,
    query: str,
    collection_names: Iterable[str],
    k_per_collection: int = 4,
    k_final: int = 6,
) -> list[str]:
    results: list[tuple[float, str]] = []
    for collection_id in collection_names:
        docs_with_score = similarity_search_with_score(
            settings=settings,
            query=query,
            collection_id=collection_id,
            k=k_per_collection,
        )
        results.extend(docs_with_score)

    results.sort(key=lambda x: x[0])
    merged: list[str] = []
    for _, content in results:
        if not content:
            continue
        merged.append(content)
        if len(merged) >= k_final:
            break

    return merged
