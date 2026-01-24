from typing import TypedDict
from typing_extensions import NotRequired, Required

from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph

from .config import load_settings
from .prompts_loader import (
    get_clara_system_prompt,
    get_vall_draft_system_prompt,
    get_vall_orchestrator_system_prompt,
)
from .retriever_agent import retrieve_and_summarize, retrieve_and_summarize_collections
from .stage_classifier import classify_stage
from .memory import extract_user_name
from .vall_retriever import VallSearchSettings, retrieve_vall_context


class AgentState(TypedDict, total=False):
    user_input: Required[str]
    user_name: NotRequired[str]
    stage: NotRequired[str]
    chat_history: NotRequired[str]
    retrieved_summary: NotRequired[str]
    books_summary: NotRequired[str]
    videos_summary: NotRequired[str]
    vall_context: NotRequired[dict]
    vall_draft_answer: NotRequired[str]
    assistant_output: NotRequired[str]


def _wants_references(user_input: str) -> bool:
    text = (user_input or "").strip().lower()
    if not text:
        return False
    return any(
        kw in text
        for kw in (
            "link",
            "links",
            "video",
            "vídeo",
            "youtube",
            "referencia",
            "referência",
            "fonte",
            "fontes",
        )
    )


def _memory_node(state: AgentState) -> AgentState:
    user_input = (state.get("user_input") or state.get("input") or state.get("changeme") or "").strip()
    if not user_input:
        raise RuntimeError("Entrada invalida: 'user_input' nao informado.")
    user_name = (state.get("user_name") or "").strip()
    if not user_name:
        user_name = extract_user_name(user_input)

    prev_history = (state.get("chat_history") or "").strip()
    new_history = (prev_history + "\n\n" if prev_history else "") + f"Usuario: {user_input}"
    return {
        "user_input": user_input,
        "user_name": user_name,
        "stage": state.get("stage", ""),
        "chat_history": new_history,
        "retrieved_summary": state.get("retrieved_summary", ""),
        "books_summary": state.get("books_summary", ""),
        "videos_summary": state.get("videos_summary", ""),
        "vall_context": state.get("vall_context", {}) or {},
        "vall_draft_answer": state.get("vall_draft_answer", "") or "",
        "assistant_output": state.get("assistant_output", ""),
    }


def _stage_node(state: AgentState) -> AgentState:
    user_input = (state.get("user_input") or state.get("input") or state.get("changeme") or "").strip()
    if not user_input:
        raise RuntimeError("Entrada invalida: 'user_input' nao informado.")
    stage = classify_stage(user_input, state.get("user_name", ""))
    return {
        "user_input": user_input,
        "user_name": state.get("user_name", ""),
        "stage": stage,
        "chat_history": state.get("chat_history", ""),
        "retrieved_summary": state.get("retrieved_summary", ""),
        "books_summary": state.get("books_summary", ""),
        "videos_summary": state.get("videos_summary", ""),
        "vall_context": state.get("vall_context", {}) or {},
        "vall_draft_answer": state.get("vall_draft_answer", "") or "",
        "assistant_output": state.get("assistant_output", ""),
    }


def _retriever_node(state: AgentState) -> AgentState:
    user_input = (state.get("user_input") or state.get("input") or state.get("changeme") or "").strip()
    if not user_input:
        raise RuntimeError("Entrada invalida: 'user_input' nao informado.")
    summary = retrieve_and_summarize(user_input)
    return {
        "user_input": user_input,
        "user_name": state.get("user_name", ""),
        "stage": state.get("stage", ""),
        "chat_history": state.get("chat_history", ""),
        "retrieved_summary": summary,
        "books_summary": state.get("books_summary", ""),
        "videos_summary": state.get("videos_summary", ""),
        "vall_context": state.get("vall_context", {}) or {},
        "vall_draft_answer": state.get("vall_draft_answer", "") or "",
        "assistant_output": state.get("assistant_output", ""),
    }


def _clara_node(state: AgentState) -> AgentState:
    settings = load_settings()
    stage = state.get("stage") or "default"
    sys_prompt = get_clara_system_prompt(stage)

    if settings["provider"] == "openai":
        llm = ChatOpenAI(api_key=settings["openai_api_key"], model=settings["openai_model"], temperature=0)
    else:
        llm = ChatGroq(api_key=settings["groq_api_key"], model=settings["groq_model"], temperature=0)

    retrieved_summary = (state.get("retrieved_summary", "") or "").strip()
    if (not retrieved_summary) or ("Nao encontrei conteudo relevante" in retrieved_summary):
        retrieved_summary = retrieve_and_summarize((state.get("user_input") or state.get("input") or state.get("changeme") or "").strip())

    user_msg = (
        "Dados de contexto (nao mencionar ao usuario):\n"
        f"- Nome do usuario: {state.get('user_name','') or 'desconhecido'}\n"
        f"- Camada: {stage}\n\n"
        "Pergunta do usuario:\n"
        f"{(state.get('user_input') or state.get('input') or state.get('changeme') or '').strip()}\n\n"
        "Contexto interno (resumo do acervo):\n"
        f"{retrieved_summary.strip()}"
    )
    msg = llm.invoke([("system", sys_prompt), ("user", user_msg)])
    return {
        "user_input": (state.get("user_input") or state.get("input") or state.get("changeme") or "").strip(),
        "user_name": state.get("user_name", ""),
        "stage": stage,
        "chat_history": state.get("chat_history", ""),
        "retrieved_summary": retrieved_summary,
        "books_summary": state.get("books_summary", ""),
        "videos_summary": state.get("videos_summary", ""),
        "vall_context": state.get("vall_context", {}) or {},
        "vall_draft_answer": state.get("vall_draft_answer", "") or "",
        "assistant_output": (msg.content or "").strip(),
    }


def _compare_sources_node(state: AgentState) -> AgentState:
    settings = load_settings()
    user_input = (state.get("user_input") or state.get("input") or state.get("changeme") or "").strip()
    if not user_input:
        raise RuntimeError("Entrada invalida: 'user_input' nao informado.")

    books_summary = state.get("books_summary", "")
    videos_summary = state.get("videos_summary", "")

    if settings.get("compare_vector_sources"):
        books_vector_url = settings.get("vall_books_vector_database_url") or settings.get("vector_database_url")
        videos_vector_url = settings.get("vall_videos_vector_database_url") or settings.get("vector_database_url")
        if not books_summary:
            books_summary = retrieve_and_summarize_collections(
                user_input,
                [settings.get("vall_books_collection_name") or "langflow-vector"],
                vector_database_url=books_vector_url,
            )
        if not videos_summary:
            videos_summary = retrieve_and_summarize_collections(
                user_input,
                [settings.get("vall_videos_collection_name") or "embeddings"],
                vector_database_url=videos_vector_url,
            )

        if "Nao encontrei colecoes configuradas" in (books_summary or ""):
            books_summary = (
                "Nao encontrei a colecao de livros no pgvector. Ajuste VALL_BOOKS_VECTOR_DATABASE_URL e VALL_BOOKS_COLLECTION_NAME."
            )
        if "Nao encontrei colecoes configuradas" in (videos_summary or ""):
            videos_summary = (
                "Nao encontrei a colecao de videos no pgvector. Ajuste VALL_VIDEOS_VECTOR_DATABASE_URL e VALL_VIDEOS_COLLECTION_NAME."
            )

    return {
        "user_input": user_input,
        "user_name": state.get("user_name", ""),
        "stage": state.get("stage", ""),
        "chat_history": state.get("chat_history", ""),
        "retrieved_summary": state.get("retrieved_summary", ""),
        "books_summary": (books_summary or "").strip(),
        "videos_summary": (videos_summary or "").strip(),
        "vall_context": state.get("vall_context", {}) or {},
        "vall_draft_answer": state.get("vall_draft_answer", "") or "",
        "assistant_output": state.get("assistant_output", ""),
    }


def _format_vall_evidence(state: AgentState) -> str:
    ctx = state.get("vall_context") or {}
    content_hits = ctx.get("content_hits") or []
    videos = ctx.get("videos") or {}

    lines: list[str] = []
    for hit in content_hits:
        video_id = (hit.get("video_id") or "").strip()
        meta = videos.get(video_id) or {}
        title = (meta.get("title") or "").strip()
        url = (meta.get("url") or "").strip()
        start_time = hit.get("start_time")
        end_time = hit.get("end_time")
        score = hit.get("score")
        text = (hit.get("text") or "").strip()
        if not text:
            continue

        header = f"- video_id={video_id} score={score}"
        if title:
            header += f" title={title}"
        if url:
            header += f" url={url}"
        if start_time is not None and end_time is not None:
            header += f" trecho={start_time}s-{end_time}s"
        lines.append(header)
        lines.append(text)
        lines.append("")

    return "\n".join(lines).strip()


def _vall_retrieval_node(state: AgentState) -> AgentState:
    settings = load_settings()
    user_input = (state.get("user_input") or state.get("input") or state.get("changeme") or "").strip()
    if not user_input:
        raise RuntimeError("Entrada invalida: 'user_input' nao informado.")
    vs = VallSearchSettings(
        database_url=settings["vall_database_url"],
        embedding_model=settings["vall_embedding_model"],
        embedding_dimension=int(settings["vall_embedding_dimension"]),
    )

    ctx = retrieve_vall_context(settings=vs, query=user_input)
    return {
        "user_input": user_input,
        "user_name": state.get("user_name", ""),
        "stage": state.get("stage", ""),
        "chat_history": state.get("chat_history", ""),
        "retrieved_summary": state.get("retrieved_summary", ""),
        "books_summary": state.get("books_summary", ""),
        "videos_summary": state.get("videos_summary", ""),
        "vall_context": ctx,
        "vall_draft_answer": state.get("vall_draft_answer", "") or "",
        "assistant_output": state.get("assistant_output", ""),
    }


def _ask_vall_node(state: AgentState) -> AgentState:
    settings = load_settings()
    sys_prompt = get_vall_draft_system_prompt()
    user_input = (state.get("user_input") or state.get("input") or state.get("changeme") or "").strip()
    if not user_input:
        raise RuntimeError("Entrada invalida: 'user_input' nao informado.")

    if settings["provider"] == "openai":
        llm = ChatOpenAI(api_key=settings["openai_api_key"], model=settings["openai_model"], temperature=0)
    else:
        llm = ChatGroq(api_key=settings["groq_api_key"], model=settings["groq_model"], temperature=0)

    ctx = state.get("vall_context") or {}
    profile = ctx.get("style_profile") or {}
    examples = ctx.get("style_examples") or []
    evidence = _format_vall_evidence(state)

    user_msg = (
        "Perfil de estilo (JSON):\n"
        f"{profile}\n\n"
        "Exemplos de fala (curtos):\n"
        + "\n".join(f"- {ex}" for ex in examples if ex)
        + "\n\n"
        "Evidencias de conteudo (com timestamps):\n"
        f"{evidence}\n\n"
        "Contexto adicional (livros / base textual):\n"
        f"{(state.get('books_summary') or '').strip()}\n\n"
        "Contexto adicional (videos / fala):\n"
        f"{(state.get('videos_summary') or '').strip()}\n\n"
        "Historico do chat (mais recente no fim):\n"
        f"{(state.get('chat_history') or '').strip()}\n\n"
        "Pergunta do usuario:\n"
        f"{user_input}"
    )

    msg = llm.invoke([("system", sys_prompt), ("user", user_msg)])
    return {
        "user_input": user_input,
        "user_name": state.get("user_name", ""),
        "stage": state.get("stage", ""),
        "chat_history": state.get("chat_history", ""),
        "retrieved_summary": state.get("retrieved_summary", ""),
        "books_summary": state.get("books_summary", ""),
        "videos_summary": state.get("videos_summary", ""),
        "vall_context": ctx,
        "vall_draft_answer": (msg.content or "").strip(),
        "assistant_output": state.get("assistant_output", ""),
    }


def _clara_orchestrate_vall_node(state: AgentState) -> AgentState:
    settings = load_settings()
    sys_prompt = get_vall_orchestrator_system_prompt()
    user_input = (state.get("user_input") or state.get("input") or state.get("changeme") or "").strip()
    if not user_input:
        raise RuntimeError("Entrada invalida: 'user_input' nao informado.")

    if settings["provider"] == "openai":
        llm = ChatOpenAI(api_key=settings["openai_api_key"], model=settings["openai_model"], temperature=0)
    else:
        llm = ChatGroq(api_key=settings["groq_api_key"], model=settings["groq_model"], temperature=0)

    ctx = state.get("vall_context") or {}
    evidence = _format_vall_evidence(state)
    draft = (state.get("vall_draft_answer") or "").strip()
    include_refs = _wants_references(user_input)

    user_msg = (
        "Dados de contexto (nao mencionar ao usuario):\n"
        f"- Nome do usuario: {state.get('user_name','') or 'desconhecido'}\n"
        f"- Camada: {state.get('stage','') or 'default'}\n\n"
        "Historico do chat (mais recente no fim):\n"
        f"{(state.get('chat_history') or '').strip()}\n\n"
        "Pergunta do usuario:\n"
        f"{user_input}\n\n"
        "Rascunho do Vall (para orientar tom e cadencia):\n"
        f"{draft}\n\n"
        "Checagem de consistencia (livros / base textual):\n"
        f"{(state.get('books_summary') or '').strip()}\n\n"
        "Checagem de consistencia (videos / fala):\n"
        f"{(state.get('videos_summary') or '').strip()}\n\n"
        "Evidencias disponiveis (use para ancorar):\n"
        f"{evidence}\n\n"
        "Regra de referencias: so inclua links/referencias se o usuario pedir explicitamente.\n"
        f"Usuario pediu referencias? {'SIM' if include_refs else 'NAO'}\n"
    )

    msg = llm.invoke([("system", sys_prompt), ("user", user_msg)])

    prev_history = (state.get("chat_history") or "").strip()
    assistant_output = (msg.content or "").strip()
    new_history = (prev_history + "\n\n" if prev_history else "") + f"Assistente: {assistant_output}"
    return {
        "user_input": user_input,
        "user_name": state.get("user_name", ""),
        "stage": state.get("stage", ""),
        "chat_history": new_history,
        "retrieved_summary": state.get("retrieved_summary", ""),
        "books_summary": state.get("books_summary", ""),
        "videos_summary": state.get("videos_summary", ""),
        "vall_context": ctx,
        "vall_draft_answer": draft,
        "assistant_output": assistant_output,
    }


def build_graph():
    settings = load_settings()

    graph = StateGraph(AgentState)
    graph.add_node("memory", _memory_node)
    graph.add_node("stage", _stage_node)

    graph.set_entry_point("memory")
    graph.add_edge("memory", "stage")

    if settings.get("response_mode") == "vall":
        graph.add_node("compare_sources", _compare_sources_node)
        graph.add_node("vall_retrieval", _vall_retrieval_node)
        graph.add_node("ask_vall", _ask_vall_node)
        graph.add_node("clara_orchestrate", _clara_orchestrate_vall_node)
        graph.add_edge("stage", "compare_sources")
        graph.add_edge("compare_sources", "vall_retrieval")
        graph.add_edge("vall_retrieval", "ask_vall")
        graph.add_edge("ask_vall", "clara_orchestrate")
        graph.set_finish_point("clara_orchestrate")
        return graph.compile()

    graph.add_node("retriever", _retriever_node)
    graph.add_node("clara", _clara_node)
    graph.add_edge("stage", "retriever")
    graph.add_edge("retriever", "clara")
    graph.set_finish_point("clara")
    return graph.compile()
