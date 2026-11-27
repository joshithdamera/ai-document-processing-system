from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import computed_field
import os


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    APP_NAME: str = "AI Document Processing & Extraction System"
    APP_ENV: str = "development"
    DEBUG: bool = True
    API_V1_PREFIX: str = "/api/v1"

    # PostgreSQL
    POSTGRES_SERVER: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_USER: str = "postgres"
    POSTGRES_PASSWORD: str = "postgres"
    POSTGRES_DB: str = "document_processing_db"

    # Storage
    UPLOAD_DIR: str = "./data/uploads"
    PROCESSED_DIR: str = "./data/processed"
    MAX_UPLOAD_SIZE_MB: int = 25

    # OCR
    DEFAULT_OCR_ENGINE: str = "easyocr"  # "easyocr" or "tesseract"
    OCR_LANGUAGES: str = "en"
    ENABLE_GPU: bool = False

    # NLP
    SPACY_MODEL: str = "en_core_web_sm"
    CONFIDENCE_THRESHOLD: float = 0.60

    @computed_field
    @property
    def SQLALCHEMY_DATABASE_URI(self) -> str:
        # SQLite fallback for quick local testing if postgres is not configured
        if os.getenv("USE_SQLITE", "false").lower() == "true":
            return "sqlite+aiosqlite:///./data/documents.db"
        return f"postgresql+asyncpg://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}@{self.POSTGRES_SERVER}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"

    @property
    def ocr_lang_list(self) -> List[str]:
        return [lang.strip() for lang in self.OCR_LANGUAGES.split(",")]


settings = Settings()
