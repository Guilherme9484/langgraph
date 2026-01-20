import os
from pathlib import Path

from dotenv import load_dotenv


def load_settings() -> dict:
    project_root = Path(__file__).resolve().parents[2]
    dotenv_path = project_root / ".env"
    if not dotenv_path.exists():
        dotenv_path = project_root / "env"

    if dotenv_path.exists():
        load_dotenv(dotenv_path=dotenv_path)
    else:
        load_dotenv()

    if not os.getenv("LANGCHAIN_API_KEY") and os.getenv("LANGSMITH_API_KEY"):
        os.environ["LANGCHAIN_API_KEY"] = os.environ["LANGSMITH_API_KEY"]

    if os.getenv("LANGCHAIN_API_KEY") and not os.getenv("LANGCHAIN_TRACING_V2"):
        os.environ["LANGCHAIN_TRACING_V2"] = "true"

    if os.getenv("LANGSMITH_PROJECT") and not os.getenv("LANGCHAIN_PROJECT"):
        os.environ["LANGCHAIN_PROJECT"] = os.environ["LANGSMITH_PROJECT"]

    if os.getenv("LANGSMITH_ENDPOINT") and not os.getenv("LANGCHAIN_ENDPOINT"):
        os.environ["LANGCHAIN_ENDPOINT"] = os.environ["LANGSMITH_ENDPOINT"]

    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()

    vector_database_url = os.getenv("VECTOR_DATABASE_URL")
    embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")
    embedding_dimension = int(os.getenv("EMBEDDING_DIMENSION", "1536"))

    openai_api_key = os.getenv("OPENAI_API_KEY")
    openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    groq_api_key = os.getenv("GROQ_API_KEY")
    groq_model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    if provider == "openai":
        if not openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY nao encontrado. Copie .env.example para .env e preencha a chave."
            )
    elif provider == "groq":
        if not groq_api_key:
            raise RuntimeError(
                "GROQ_API_KEY nao encontrado. Copie .env.example para .env e preencha a chave."
            )
        if not groq_model:
            raise RuntimeError("GROQ_MODEL nao encontrado. Defina um modelo suportado no env.")
        if groq_model.strip().lower() == "llama-3.1-70b-versatile":
            raise RuntimeError(
                "GROQ_MODEL esta apontando para um modelo descomissionado (llama-3.1-70b-versatile). "
                "Troque para, por exemplo, 'llama-3.3-70b-versatile' ou 'llama-3.1-8b-instant'."
            )
    else:
        raise RuntimeError("LLM_PROVIDER invalido. Use 'openai' ou 'groq'.")

    if not vector_database_url:
        raise RuntimeError(
            "VECTOR_DATABASE_URL nao encontrado. Defina a URL do Postgres com pgvector (somente leitura)."
        )

    if not openai_api_key:
        raise RuntimeError(
            "OPENAI_API_KEY nao encontrado. Precisamos dele apenas para embeddings (text-embedding-3-large)."
        )

    return {
        "provider": provider,
        "vector_database_url": vector_database_url,
        "embedding_model": embedding_model,
        "embedding_dimension": embedding_dimension,
        "openai_api_key": openai_api_key,
        "openai_model": openai_model,
        "groq_api_key": groq_api_key,
        "groq_model": groq_model,
    }
