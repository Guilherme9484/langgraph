from typing import TypedDict

from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph

from .config import load_settings
from .prompts_loader import get_clara_system_prompt
from .retriever_agent import retrieve_and_summarize
from .stage_classifier import classify_stage
from .memory import extract_user_name


class AgentState(TypedDict):
    user_input: str
    user_name: str
    stage: str
    retrieved_summary: str
    assistant_output: str


def _memory_node(state: AgentState) -> AgentState:
    user_name = (state.get("user_name") or "").strip()
    if not user_name:
        user_name = extract_user_name(state.get("user_input", ""))
    return {
        "user_input": state["user_input"],
        "user_name": user_name,
        "stage": state.get("stage", ""),
        "retrieved_summary": state.get("retrieved_summary", ""),
        "assistant_output": state.get("assistant_output", ""),
    }


def _stage_node(state: AgentState) -> AgentState:
    stage = classify_stage(state["user_input"], state.get("user_name", ""))
    return {
        "user_input": state["user_input"],
        "user_name": state.get("user_name", ""),
        "stage": stage,
        "retrieved_summary": state.get("retrieved_summary", ""),
        "assistant_output": state.get("assistant_output", ""),
    }


def _retriever_node(state: AgentState) -> AgentState:
    summary = retrieve_and_summarize(state["user_input"])
    return {
        "user_input": state["user_input"],
        "user_name": state.get("user_name", ""),
        "stage": state.get("stage", ""),
        "retrieved_summary": summary,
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
        retrieved_summary = retrieve_and_summarize(state["user_input"])

    user_msg = (
        "Dados de contexto (nao mencionar ao usuario):\n"
        f"- Nome do usuario: {state.get('user_name','') or 'desconhecido'}\n"
        f"- Camada: {stage}\n\n"
        "Pergunta do usuario:\n"
        f"{state['user_input']}\n\n"
        "Contexto interno (resumo do acervo):\n"
        f"{retrieved_summary.strip()}"
    )
    msg = llm.invoke([("system", sys_prompt), ("user", user_msg)])
    return {
        "user_input": state["user_input"],
        "user_name": state.get("user_name", ""),
        "stage": stage,
        "retrieved_summary": retrieved_summary,
        "assistant_output": (msg.content or "").strip(),
    }


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("memory", _memory_node)
    graph.add_node("stage", _stage_node)
    graph.add_node("retriever", _retriever_node)
    graph.add_node("clara", _clara_node)
    graph.set_entry_point("memory")
    graph.add_edge("memory", "stage")
    graph.add_edge("stage", "retriever")
    graph.add_edge("retriever", "clara")
    graph.set_finish_point("clara")
    return graph.compile()
