from __future__ import annotations


def pick_stage(user_input: str) -> str:
    text = (user_input or "").strip().lower()
    if not text:
        return "default"
    return "default"
