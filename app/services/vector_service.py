from typing import List, Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from app.config import settings


class VectorService:
    def __init__(self) -> None:
        self._vector_store = None
        self._embeddings = None

    def is_ready(self) -> bool:
        return bool(settings.provider_api_key)

    def _build_embeddings(self) -> OpenAIEmbeddings:
        if not self.is_ready():
            raise RuntimeError(
                "Missing API key. Set PROVIDER_API_KEY or DASHSCOPE_API_KEY for embeddings."
            )
        kwargs = {
            "api_key": settings.provider_api_key,
            "model": settings.embedding_model,
            "chunk_size": 10,
            "check_embedding_ctx_length": False,
            "tiktoken_enabled": False,
        }
        if settings.provider_base_url:
            kwargs["base_url"] = settings.provider_base_url
        return OpenAIEmbeddings(**kwargs)

    def get_embeddings(self) -> OpenAIEmbeddings:
        if self._embeddings is None:
            self._embeddings = self._build_embeddings()
        return self._embeddings

    def _get_store(self) -> Chroma:
        if self._vector_store is None:
            self._vector_store = Chroma(
                collection_name="rag_child_chunks",
                persist_directory=settings.chroma_dir,
                embedding_function=self.get_embeddings(),
            )
        return self._vector_store

    def add_documents(self, documents: List[Document]) -> None:
        if not documents:
            return
        ids = [doc.metadata["child_id"] for doc in documents]
        self._get_store().add_documents(documents=documents, ids=ids)

    def similarity_search(
        self,
        query: str,
        top_k: int,
        document_id: Optional[str] = None,
    ) -> List[tuple]:
        metadata_filter = None
        if document_id:
            metadata_filter = {"document_id": document_id}
        return self._get_store().similarity_search_with_relevance_scores(
            query=query,
            k=top_k,
            filter=metadata_filter,
        )

    def embed_query(self, text: str) -> List[float]:
        return self.get_embeddings().embed_query(text)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.get_embeddings().embed_documents(texts)


vector_service = VectorService()
