from typing import List

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.schemas import (
    ChatRequest,
    ChatResponse,
    CompressedContext,
    DocumentSummary,
    SessionCreateResponse,
    SessionHistoryResponse,
    SessionMessage,
    SourceChunk,
    SystemStatusResponse,
    UploadResponse,
)
from app.config import settings
from app.services.chat_service import chat_service
from app.services.document_service import DocumentService
from app.services.registry_service import registry_service
from app.services.retrieval_service import retrieval_service
from app.services.session_service import session_service
from app.services.vector_service import vector_service


router = APIRouter(prefix="/api")
document_service = DocumentService()


@router.get("/health")
def health_check() -> dict:
    return {"status": "ok"}


@router.get("/system/status", response_model=SystemStatusResponse)
def system_status() -> SystemStatusResponse:
    return SystemStatusResponse(
        embedding_ready=vector_service.is_ready(),
        chat_ready=chat_service.is_ready(),
        document_count=registry_service.get_document_count(),
        generator_model=settings.generator_model,
        embedding_model=settings.embedding_model,
    )


@router.get("/documents", response_model=List[DocumentSummary])
def list_documents() -> List[DocumentSummary]:
    return [DocumentSummary(**item) for item in registry_service.list_documents()]


@router.post("/sessions", response_model=SessionCreateResponse)
def create_session() -> SessionCreateResponse:
    return SessionCreateResponse(session_id=session_service.create_session())


@router.get("/sessions/{session_id}/history", response_model=SessionHistoryResponse)
def session_history(session_id: str) -> SessionHistoryResponse:
    messages = [SessionMessage(**item) for item in session_service.get_history(session_id)]
    return SessionHistoryResponse(session_id=session_id, messages=messages)


@router.post("/documents/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    filename = file.filename or "uploaded_document.txt"
    try:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        document_id, saved_path = document_service.save_upload(filename, content)
        text = document_service.parse_file(saved_path)
        (
            document_record,
            parent_records,
            child_documents,
            child_records,
        ) = document_service.build_document_index(document_id, filename, text)

        vector_service.add_documents(child_documents)
        registry_service.add_document_index(document_record, parent_records, child_records)
        retrieval_service.refresh_indexes()

        return UploadResponse(
            document_id=document_id,
            filename=filename,
            parent_chunk_count=len(parent_records),
            chunk_count=len(child_documents),
            preview=document_record["preview"],
        )
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Upload failed: {0}".format(exc))


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    try:
        result = chat_service.answer_question(
            session_id=request.session_id,
            question=request.question,
            top_k=request.top_k,
            document_id=request.document_id,
        )
        sources = []
        for item in result["sources"]:
            metadata = {
                "document_id": item["document_id"],
                "source_file": item["source_file"],
                "parent_id": item["parent_id"],
                "parent_index": item["parent_index"],
                "rerank_score": item.get("rerank_score", 0),
                "semantic_score": item.get("semantic_score", 0),
                "matched_child_count": len(item["child_hits"]),
                "compression_scores": item.get("compression_scores", []),
                "matched_child_excerpt": [
                    str(child["content"])[:120] for child in item["child_hits"][:2]
                ],
            }
            sources.append(SourceChunk(content=item["compressed_content"], metadata=metadata))

        compressed_contexts = [
            CompressedContext(
                source_file=item["source_file"],
                parent_index=item["parent_index"],
                compressed_content=item["compressed_content"],
                selected_passages=item["selected_passages"],
                rerank_score=item.get("rerank_score", 0),
            )
            for item in result["compressed_contexts"]
        ]

        return ChatResponse(
            session_id=request.session_id,
            answer=result["answer"],
            expanded_queries=result["expanded_queries"],
            history=[SessionMessage(**item) for item in result["history"]],
            compressed_contexts=compressed_contexts,
            sources=sources,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Chat failed: {0}".format(exc))
