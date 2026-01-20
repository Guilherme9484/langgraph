from __future__ import annotations

from typing import TypedDict

from langchain_groq import ChatGroq

from .config import load_settings
from .db_readonly import list_collections
from .prompts_loader import get_retriever_system_prompt
from .vector_store import VectorSearchSettings, search_many_collections


class RetrieverResult(TypedDict):
    retrieved_summary: str


def retrieve_and_summarize(query: str) -> str:
    settings = load_settings()

    vector_url = settings["vector_database_url"]
    openai_key = settings["openai_api_key"]

    vs_settings = VectorSearchSettings(
        vector_database_url=vector_url,
        openai_api_key=openai_key,
        embedding_model=settings["embedding_model"],
        embedding_dimension=settings["embedding_dimension"],
    )

    collections = list_collections(vector_url)
    collection_ids = [cid for cid, _ in collections]
    docs = search_many_collections(
        settings=vs_settings,
        query=query,
        collection_names=collection_ids,
        k_per_collection=3,
        k_final=6,
    )

    joined = "\n\n".join(docs).strip()
    if not joined:
        return "Nao encontrei conteudo relevante no acervo para responder com seguranca."

    llm = ChatGroq(api_key=settings["groq_api_key"], model=settings["groq_model"], temperature=0)
    sys_prompt = get_retriever_system_prompt()

    msg = llm.invoke(
        [
            ("system", sys_prompt),
            ("user", f"Pergunta: {query}\n\nConteudo recuperado:\n{joined}"),
        ]
    )
    return (msg.content or "").strip()
