from __future__ import annotations

from langchain_groq import ChatGroq

from .config import load_settings


def classify_stage(user_input: str, user_name: str) -> str:
    settings = load_settings()
    llm = ChatGroq(api_key=settings["groq_api_key"], model=settings["groq_model"], temperature=0)

    sys_prompt = (
        "Voce classifica a camada de conversa para uma assistente de bem-estar. "
        "Retorne APENAS uma palavra: inicial, engajado, ou profundo.\n"
        "Regras rapidas:\n"
        "- inicial: primeira interacao, pedido vago, pouca informacao, ou quando precisa coletar contexto basico.\n"
        "- engajado: usuario quer entender o por que, conta mais contexto, explora emocao/corpo, faz perguntas.\n"
        "- profundo: usuario pede orientacao pratica direta, protocolo, o que fazer, como aplicar, tempo/metodo, ou urgencia nao emergencial.\n"
        "Nunca retorne nada alem dessas tres palavras."
    )

    user_msg = (
        f"Usuario (nome conhecido): {user_name or 'desconhecido'}\n"
        f"Entrada do usuario: {user_input}\n\n"
        "Classifique agora."
    )

    resp = llm.invoke([("system", sys_prompt), ("user", user_msg)])
    stage = (resp.content or "").strip().lower()
    if stage in {"inicial", "engajado", "profundo"}:
        return stage
    return "engajado"
