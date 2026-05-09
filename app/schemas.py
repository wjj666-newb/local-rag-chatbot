from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    parent_chunk_count: int
    chunk_count: int
    preview: str


class SessionCreateResponse(BaseModel):
    session_id: str


class SessionMessage(BaseModel):
    role: str
    content: str


class SessionHistoryResponse(BaseModel):
    session_id: str
    messages: List[SessionMessage]


class ChatRequest(BaseModel):
    session_id: str
    question: str = Field(..., min_length=1)
    top_k: Optional[int] = None
    document_id: Optional[str] = None


class SourceChunk(BaseModel):
    content: str
    metadata: Dict[str, Any]


class CompressedContext(BaseModel):
    source_file: str
    parent_index: int
    compressed_content: str
    selected_passages: List[str]
    rerank_score: float


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    expanded_queries: List[str]
    history: List[SessionMessage]
    compressed_contexts: List[CompressedContext]
    sources: List[SourceChunk]


class DocumentSummary(BaseModel):
    document_id: str
    filename: str
    preview: str
    char_count: int
    uploaded_at: str


class SystemStatusResponse(BaseModel):
    embedding_ready: bool
    chat_ready: bool
    document_count: int
    generator_model: str
    embedding_model: str
