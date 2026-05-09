import os
from dataclasses import dataclass

from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
ENV_FILE = os.path.join(BASE_DIR, ".env")


load_dotenv(ENV_FILE)


@dataclass
class Settings:
    app_name: str = "RAG Demo"
    upload_dir: str = os.path.join(DATA_DIR, "uploads")
    chroma_dir: str = os.path.join(DATA_DIR, "chroma")
    registry_path: str = os.path.join(DATA_DIR, "knowledge_registry.json")
    session_memory_turns: int = 6
    vector_candidate_k: int = 8
    bm25_candidate_k: int = 8
    mmr_candidate_k: int = 8
    final_top_k: int = 4
    query_expansion_count: int = 3
    parent_chunk_size: int = 1800
    parent_chunk_overlap: int = 240
    child_chunk_size: int = 420
    child_chunk_overlap: int = 80
    compression_chunk_size: int = 320
    compression_chunk_overlap: int = 60
    compression_top_segments: int = 3
    provider_api_key: str = (
        os.getenv("PROVIDER_API_KEY", "")
        or os.getenv("DASHSCOPE_API_KEY", "")
        or os.getenv("OPENAI_API_KEY", "")
    )
    provider_base_url: str = (
        os.getenv("PROVIDER_BASE_URL", "")
        or os.getenv("DASHSCOPE_BASE_URL", "")
        or os.getenv("OPENAI_BASE_URL", "")
        or "https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    generator_model: str = (
        os.getenv("GENERATOR_MODEL", "")
        or os.getenv("DASHSCOPE_CHAT_MODEL", "")
        or os.getenv("OPENAI_MODEL", "")
        or "qwen-plus"
    )
    embedding_model: str = (
        os.getenv("EMBEDDING_MODEL", "")
        or os.getenv("DASHSCOPE_EMBEDDING_MODEL", "")
        or os.getenv("OPENAI_EMBEDDING_MODEL", "")
        or "text-embedding-v3"
    )


settings = Settings()
