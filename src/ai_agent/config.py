import os
from pathlib import Path

from dotenv import load_dotenv


def load_settings() -> dict:
    project_root = Path(__file__).resolve().parents[2]
    root_dotenv_path = project_root / ".env"
    if not root_dotenv_path.exists():
        root_dotenv_path = project_root / "env"

    app_dotenv_path = project_root / "langgraph_app" / ".env"

    if root_dotenv_path.exists():
        load_dotenv(dotenv_path=root_dotenv_path, override=False)
    else:
        load_dotenv(override=False)

    if app_dotenv_path.exists():
        load_dotenv(dotenv_path=app_dotenv_path, override=True)

    if not os.getenv("LANGCHAIN_API_KEY") and os.getenv("LANGSMITH_API_KEY"):
        os.environ["LANGCHAIN_API_KEY"] = os.environ["LANGSMITH_API_KEY"]

    if os.getenv("LANGCHAIN_API_KEY") and not os.getenv("LANGCHAIN_TRACING_V2"):
        os.environ["LANGCHAIN_TRACING_V2"] = "true"

    if os.getenv("LANGSMITH_PROJECT") and not os.getenv("LANGCHAIN_PROJECT"):
        os.environ["LANGCHAIN_PROJECT"] = os.environ["LANGSMITH_PROJECT"]

    if os.getenv("LANGSMITH_ENDPOINT") and not os.getenv("LANGCHAIN_ENDPOINT"):
        os.environ["LANGCHAIN_ENDPOINT"] = os.environ["LANGSMITH_ENDPOINT"]

    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    response_mode = os.getenv("RESPONSE_MODE", "clara").strip().lower()

    vector_database_url = os.getenv("VECTOR_DATABASE_URL")
    embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")
    embedding_dimension = int(os.getenv("EMBEDDING_DIMENSION", "1536"))

    vall_books_vector_database_url = os.getenv("VALL_BOOKS_VECTOR_DATABASE_URL") or vector_database_url
    vall_videos_vector_database_url = os.getenv("VALL_VIDEOS_VECTOR_DATABASE_URL") or vector_database_url

    compare_vector_sources = os.getenv("VALL_COMPARE_VECTOR_SOURCES", "true").strip().lower() in (
        "1",
        "true",
        "yes",
        "y",
        "on",
    )
    vall_books_collection_name = os.getenv("VALL_BOOKS_COLLECTION_NAME", "langflow-vector").strip()
    vall_videos_collection_name = os.getenv("VALL_VIDEOS_COLLECTION_NAME", "embeddings").strip()

    vall_database_url = os.getenv("VALL_DATABASE_URL") or os.getenv("DATABASE_URL")
    vall_embedding_model = os.getenv(
        "VALL_EMBEDDING_MODEL",
        "PORTULAN/serafim-100m-portuguese-pt-sentence-encoder",
    )
    vall_embedding_dimension = int(os.getenv("VALL_EMBEDDING_DIMENSION", "768"))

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

    if response_mode == "clara":
        if not vector_database_url:
            raise RuntimeError(
                "VECTOR_DATABASE_URL nao encontrado. Defina a URL do Postgres com pgvector (somente leitura)."
            )

        if not openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY nao encontrado. Precisamos dele apenas para embeddings (text-embedding-3-large)."
            )
    elif response_mode == "vall":
        if not vall_database_url:
            raise RuntimeError(
                "VALL_DATABASE_URL/DATABASE_URL nao encontrado. Defina a URL do Postgres (embeddings Vall)."
            )

        if compare_vector_sources:
            if not vall_books_vector_database_url or not vall_videos_vector_database_url:
                raise RuntimeError(
                    "VECTOR_DATABASE_URL/VALL_*_VECTOR_DATABASE_URL nao encontrado. Necessario para comparar livros e videos no pgvector."
                )
            if not openai_api_key:
                raise RuntimeError(
                    "OPENAI_API_KEY nao encontrado. Necessario para embeddings ao consultar VECTOR_DATABASE_URL."
                )
    else:
        raise RuntimeError("RESPONSE_MODE invalido. Use 'clara' ou 'vall'.")

    return {
        "response_mode": response_mode,
        "provider": provider,
        "compare_vector_sources": compare_vector_sources,
        "vall_books_collection_name": vall_books_collection_name,
        "vall_videos_collection_name": vall_videos_collection_name,
        "vector_database_url": vector_database_url,
        "vall_books_vector_database_url": vall_books_vector_database_url,
        "vall_videos_vector_database_url": vall_videos_vector_database_url,
        "embedding_model": embedding_model,
        "embedding_dimension": embedding_dimension,
        "vall_database_url": vall_database_url,
        "vall_embedding_model": vall_embedding_model,
        "vall_embedding_dimension": vall_embedding_dimension,
        "openai_api_key": openai_api_key,
        "openai_model": openai_model,
        "groq_api_key": groq_api_key,
        "groq_model": groq_model,
    }
