from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    DOCUMENTS_DIR: Path = DATA_DIR / "documents"
    VECTORSTORE_DIR: Path = DATA_DIR / "vectorstore"

    GOOGLE_API_KEY: str = ""

    LLM_MODEL: str = "gemini-2.5-flash"
    LLM_TEMPERATURE: float = 0.3
    LLM_MAX_OUTPUT_TOKENS: int = 2048

    # Мультиязычная модель для русского текста
    EMBEDDING_MODEL: str = "intfloat/multilingual-e5-base"

    CHROMA_COLLECTION_NAME: str = "education_knowledge_base"

    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200

    RETRIEVER_K: int = 5

    STREAMLIT_PAGE_TITLE: str = "Учебный ассистент"
    STREAMLIT_PAGE_ICON: str = "book"


settings = Settings()
