from __future__ import annotations

from typing import Sequence

import psycopg


def list_collections(vector_database_url: str) -> list[tuple[str, str]]:
    with psycopg.connect(vector_database_url) as conn:
        with conn.cursor() as cur:
            cur.execute("select uuid::text, name from langchain_pg_collection order by name")
            rows: Sequence[tuple[str, str]] = cur.fetchall()
    return [(r[0], r[1]) for r in rows]
