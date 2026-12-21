from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "medical-research-rag"
    app_version: str = "0.1.0"
    app_env: str = "dev"
    app_port: int = 8000
    debug: bool = True


class JwtSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="JWT_", env_file_encoding="utf-8", extra="ignore")

    secret: str = "change-me"
    algorithm: str = "HS256"
    expire_hours: int = 24


class LlmSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_provider: str = "deepseek"
    deepseek_api_key: str = ""
    deepseek_model: str = "deepseek-chat"
    deepseek_model_r1: str = "deepseek-reasoner"
    llm_timeout: int = 30
    llm_max_retries: int = 3


class EmbeddingSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    embedding_model: str = "bge-m3"
    embedding_dim: int = 1024
    embedding_provider: str = "local"

    rerank_model: str = "bge-reranker-v2-m3"
    rerank_provider: str = "local"


class VectorStoreSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    vector_store: str = "chroma"
    chroma_persist_dir: str = "./data/chroma"
    milvus_host: str = "localhost"
    milvus_port: int = 19530
    milvus_user: str = "root"
    milvus_password: str = ""
    collection_name: str = "medical_docs"


class Neo4jSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""
    neo4j_database: str = "neo4j"


class ESSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    es_host: str = "localhost:9200"
    bm25_index: str = "medical-docs-bm25"


class DatabaseSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    db_host: str = "localhost"
    db_port: int = 5432
    db_name: str = "medical_rag"
    db_user: str = "postgres"
    db_password: str = ""
    sqlite_fallback: str = "./data/medical_rag.db"

    @property
    def database_url(self) -> str:
        import os

        override = os.environ.get("DATABASE_URL", "").strip()
        if override:
            return override
        return (
            f"postgresql://{self.db_user}:{self.db_password}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
        )


class RedisSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_password: str = ""
    redis_db: int = 0


class MinerUSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    mineru_endpoint: str = "http://localhost:8848"
    mineru_api_key: str = ""


class LangSmithSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    langsmith_api_key: str = ""
    langchain_tracing_v2: bool = True
    langchain_project: str = "medical-research-rag"


class RateLimitSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    rate_limit_capacity: int = 100
    rate_limit_refill_rate: float = 10.0


class LogSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    log_level: str = "INFO"
    log_file: str = "./logs/app.log"


class Settings:
    def __init__(self) -> None:
        self.app = AppSettings()
        self.jwt = JwtSettings()
        self.llm = LlmSettings()
        self.embedding = EmbeddingSettings()
        self.vector_store = VectorStoreSettings()
        self.neo4j = Neo4jSettings()
        self.es = ESSettings()
        self.db = DatabaseSettings()
        self.redis = RedisSettings()
        self.mineru = MinerUSettings()
        self.langsmith = LangSmithSettings()
        self.rate_limit = RateLimitSettings()
        self.log = LogSettings()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = get_settings()