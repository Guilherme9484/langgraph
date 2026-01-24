from __future__ import annotations

from typing import Sequence

from sentence_transformers import SentenceTransformer


_MODEL: SentenceTransformer | None = None


def embed_text(model_name: str, text: str) -> list[float]:
    global _MODEL

    if _MODEL is None or getattr(_MODEL, "name_or_path", None) != model_name:
        _MODEL = SentenceTransformer(model_name)

    vec: Sequence[float] = _MODEL.encode([text], normalize_embeddings=True)[0]
    return [float(x) for x in vec]
