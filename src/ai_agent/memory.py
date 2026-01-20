from __future__ import annotations

import re


_NAME_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bme\s+chamo\s+([A-Za-zÀ-ÿ]+(?:\s+[A-Za-zÀ-ÿ]+){0,2})\b", re.IGNORECASE),
    re.compile(r"\bmeu\s+nome\s+e\s+([A-Za-zÀ-ÿ]+(?:\s+[A-Za-zÀ-ÿ]+){0,2})\b", re.IGNORECASE),
    re.compile(r"\bsou\s+o\s+([A-Za-zÀ-ÿ]+(?:\s+[A-Za-zÀ-ÿ]+){0,2})\b", re.IGNORECASE),
    re.compile(r"\bsou\s+a\s+([A-Za-zÀ-ÿ]+(?:\s+[A-Za-zÀ-ÿ]+){0,2})\b", re.IGNORECASE),
]


def extract_user_name(user_input: str) -> str:
    text = (user_input or "").strip()
    if not text:
        return ""

    for pat in _NAME_PATTERNS:
        m = pat.search(text)
        if m:
            name = (m.group(1) or "").strip()
            name = re.sub(r"\s+", " ", name)
            return name

    return ""
