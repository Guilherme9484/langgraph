from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_prompts() -> dict[str, Any]:
    prompts_path = Path(__file__).resolve().parent / "prompts" / "stages.yaml"
    data = yaml.safe_load(prompts_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise RuntimeError("Arquivo de prompts invalido")
    return data


def get_clara_system_prompt(stage: str) -> str:
    data = load_prompts()
    stages = data.get("stages") or {}
    stage_cfg = stages.get(stage) or stages.get("default") or {}
    prompt = stage_cfg.get("clara_system")
    if not isinstance(prompt, str) or not prompt.strip():
        raise RuntimeError("Prompt da Clara nao encontrado")
    return prompt


def get_retriever_system_prompt() -> str:
    data = load_prompts()
    retriever = data.get("retriever") or {}
    prompt = retriever.get("system")
    if not isinstance(prompt, str) or not prompt.strip():
        raise RuntimeError("Prompt do retriever nao encontrado")
    return prompt


def get_vall_draft_system_prompt() -> str:
    data = load_prompts()
    vall = data.get("vall") or {}
    prompt = vall.get("draft_system")
    if not isinstance(prompt, str) or not prompt.strip():
        raise RuntimeError("Prompt do Vall (draft_system) nao encontrado")
    return prompt


def get_vall_orchestrator_system_prompt() -> str:
    data = load_prompts()
    vall = data.get("vall") or {}
    prompt = vall.get("orchestrator_system")
    if not isinstance(prompt, str) or not prompt.strip():
        raise RuntimeError("Prompt do Vall (orchestrator_system) nao encontrado")
    return prompt
