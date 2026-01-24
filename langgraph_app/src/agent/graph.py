"""LangGraph single-node graph template.

Returns a predefined response. Replace logic and configuration as needed.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
_PARENT_SRC = _ROOT / "src"
if _PARENT_SRC.exists():
    sys.path.insert(0, str(_PARENT_SRC))

from ai_agent.graph import build_graph


graph = build_graph()
