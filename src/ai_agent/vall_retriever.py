from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import psycopg

from .portulan_embedder import embed_text


@dataclass(frozen=True)
class VallSearchSettings:
    database_url: str
    embedding_model: str
    embedding_dimension: int


def _to_pgvector_literal(values: Sequence[float]) -> str:
    return "[" + ",".join(f"{float(v):.10f}" for v in values) + "]"


def _embed_query(settings: VallSearchSettings, query: str) -> str:
    vec = embed_text(settings.embedding_model, query)
    if len(vec) != settings.embedding_dimension:
        raise RuntimeError(
            f"Embedding gerado com dimensao {len(vec)}, esperado {settings.embedding_dimension}."
        )
    return _to_pgvector_literal(vec)


def search_content_chunks(
    settings: VallSearchSettings,
    query: str,
    top_k: int = 10,
    min_score: float | None = 0.25,
) -> list[dict[str, Any]]:
    qvec = _embed_query(settings, query)

    with psycopg.connect(settings.database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "\n".join(
                    [
                        "select",
                        "  c.video_id,",
                        "  c.chunk_index,",
                        "  c.start_time,",
                        "  c.end_time,",
                        "  c.text,",
                        "  1 - (c.embedding <=> (%s)::vector) as score",
                        "from content_chunks c",
                        "where c.embedding is not null",
                        "order by c.embedding <=> (%s)::vector",
                        "limit %s",
                    ]
                ),
                (qvec, qvec, top_k),
            )
            rows: Sequence[tuple[str, int | None, float | None, float | None, str | None, float]] = cur.fetchall()

    out: list[dict[str, Any]] = []
    for video_id, chunk_index, start_time, end_time, text, score in rows:
        if not text:
            continue
        score_f = float(score)
        if min_score is not None and score_f < float(min_score):
            continue
        out.append(
            {
                "video_id": video_id,
                "chunk_index": chunk_index,
                "start_time": float(start_time) if start_time is not None else None,
                "end_time": float(end_time) if end_time is not None else None,
                "text": text,
                "score": score_f,
            }
        )
    return out


def search_style_events(
    settings: VallSearchSettings,
    query: str,
    top_m: int = 15,
) -> list[dict[str, Any]]:
    qvec = _embed_query(settings, query)

    with psycopg.connect(settings.database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "\n".join(
                    [
                        "select",
                        "  s.video_id,",
                        "  s.event_type,",
                        "  s.start_time,",
                        "  s.end_time,",
                        "  s.text,",
                        "  s.signals,",
                        "  1 - (s.embedding <=> (%s)::vector) as score",
                        "from style_events s",
                        "where s.embedding is not null",
                        "order by s.embedding <=> (%s)::vector",
                        "limit %s",
                    ]
                ),
                (qvec, qvec, top_m),
            )
            rows: Sequence[tuple[str, str | None, float | None, float | None, str | None, Any, float]] = cur.fetchall()

    out: list[dict[str, Any]] = []
    for video_id, event_type, start_time, end_time, text, signals, score in rows:
        if not text:
            continue
        out.append(
            {
                "video_id": video_id,
                "event_type": event_type or "",
                "start_time": float(start_time) if start_time is not None else None,
                "end_time": float(end_time) if end_time is not None else None,
                "text": text,
                "signals": signals,
                "score": float(score),
            }
        )
    return out


def get_latest_style_profile(settings: VallSearchSettings) -> dict[str, Any] | None:
    with psycopg.connect(settings.database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "\n".join(
                    [
                        "select profile_json",
                        "from style_profile_versions",
                        "where scope = 'global'",
                        "order by created_at desc",
                        "limit 1",
                    ]
                )
            )
            row = cur.fetchone()

    if not row:
        return None
    profile = row[0]
    if isinstance(profile, dict):
        return profile
    return {"profile": profile}


def get_videos_meta(settings: VallSearchSettings, video_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
    ids = [vid for vid in video_ids if vid]
    if not ids:
        return {}

    with psycopg.connect(settings.database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "\n".join(
                    [
                        "select video_id, title, url, uploader, duration_seconds",
                        "from videos",
                        "where video_id = any(%s)",
                    ]
                ),
                (ids,),
            )
            rows: Sequence[tuple[str, str | None, str | None, str | None, int | None]] = cur.fetchall()

    out: dict[str, dict[str, Any]] = {}
    for video_id, title, url, uploader, duration_seconds in rows:
        out[video_id] = {
            "video_id": video_id,
            "title": title or "",
            "url": url or "",
            "uploader": uploader or "",
            "duration_seconds": int(duration_seconds) if duration_seconds is not None else None,
        }
    return out


def retrieve_vall_context(
    *,
    settings: VallSearchSettings,
    query: str,
    top_k: int = 10,
    top_m: int = 15,
    style_examples: int = 6,
) -> dict[str, Any]:
    content_hits = search_content_chunks(settings=settings, query=query, top_k=top_k)
    style_hits = search_style_events(settings=settings, query=query, top_m=top_m)
    profile = get_latest_style_profile(settings)

    video_ids = {h["video_id"] for h in content_hits}
    video_ids.update({h["video_id"] for h in style_hits})
    videos = get_videos_meta(settings=settings, video_ids=video_ids)

    examples = [h["text"] for h in style_hits[: max(0, int(style_examples))] if h.get("text")]

    return {
        "content_hits": content_hits,
        "style_hits": style_hits,
        "style_profile": profile or {},
        "style_examples": examples,
        "videos": videos,
    }
