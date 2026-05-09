from typing import Dict, List, Optional

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings
from app.services.retrieval_service import retrieval_service
from app.services.session_service import session_service
from app.services.vector_service import vector_service


class ChatService:
    def __init__(self) -> None:
        self._llm = None
        self.compression_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.compression_chunk_size,
            chunk_overlap=settings.compression_chunk_overlap,
            separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", "；", ";", "，", ",", " "],
        )
        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a retrieval-augmented assistant. "
                    "Answer in Chinese. Use the retrieved context first, keep the answer accurate and concise. "
                    "If the context is insufficient, explicitly say you do not know. Do not fabricate facts.",
                ),
                (
                    "human",
                    "Conversation history:\n{history}\n\n"
                    "Retrieved context:\n{context}\n\n"
                    "User question:\n{question}",
                ),
            ]
        )

    def is_ready(self) -> bool:
        return bool(settings.provider_api_key)

    def answer_question(
        self,
        session_id: str,
        question: str,
        top_k: Optional[int],
        document_id: Optional[str],
    ) -> Dict[str, object]:
        retrieval_result = retrieval_service.retrieve(
            question=question,
            top_k=top_k,
            document_id=document_id,
        )
        parent_hits = retrieval_result["parent_hits"]
        history_text = session_service.format_history(session_id)
        compressed_contexts = self._compress_context(question, parent_hits)
        context_text = self._format_context(compressed_contexts)
        prompt_value = self.prompt.invoke(
            {
                "history": history_text,
                "context": context_text,
                "question": question,
            }
        )
        answer = self._get_llm().invoke(prompt_value).content
        session_service.append_message(session_id, "user", question)
        session_service.append_message(session_id, "assistant", answer)
        return {
            "answer": answer,
            "sources": compressed_contexts,
            "expanded_queries": retrieval_result["expanded_queries"],
            "history": session_service.get_history(session_id),
            "compressed_contexts": compressed_contexts,
        }

    def _compress_context(
        self, question: str, parent_hits: List[Dict[str, object]]
    ) -> List[Dict[str, object]]:
        if not parent_hits:
            return []

        query_embedding = vector_service.embed_query(question)
        compressed_items = []

        for item in parent_hits:
            passages = self.compression_splitter.split_text(str(item["content"]))
            if not passages:
                passages = [str(item["content"])]

            passage_embeddings = vector_service.embed_documents(passages)
            scored_passages = []
            for index, passage in enumerate(passages):
                similarity = retrieval_service._cosine_similarity(
                    query_embedding,
                    passage_embeddings[index],
                )
                evidence_bonus = self._evidence_bonus(passage, item["child_hits"])
                score = 0.8 * similarity + 0.2 * evidence_bonus
                scored_passages.append(
                    {
                        "index": index,
                        "content": passage,
                        "score": round(score, 4),
                    }
                )

            selected_passages = sorted(
                sorted(scored_passages, key=lambda candidate: candidate["score"], reverse=True)[
                    : settings.compression_top_segments
                ],
                key=lambda candidate: candidate["index"],
            )
            compressed_text = "\n".join(
                candidate["content"] for candidate in selected_passages
            )
            compressed_item = dict(item)
            compressed_item["selected_passages"] = [
                candidate["content"] for candidate in selected_passages
            ]
            compressed_item["compressed_content"] = compressed_text
            compressed_item["compression_scores"] = [
                candidate["score"] for candidate in selected_passages
            ]
            compressed_items.append(compressed_item)

        return compressed_items

    def _evidence_bonus(
        self, passage: str, child_hits: List[Dict[str, object]]
    ) -> float:
        bonus = 0.0
        lowered_passage = passage.lower()
        for child in child_hits[:2]:
            excerpt = str(child["content"])[:80].lower()
            if excerpt and excerpt[:30] in lowered_passage:
                bonus = max(bonus, float(child["hybrid_score"]))
        return min(bonus, 1.0)

    def _get_llm(self) -> ChatOpenAI:
        if self._llm is None:
            if not self.is_ready():
                raise RuntimeError(
                    "Missing API key. Set PROVIDER_API_KEY or DASHSCOPE_API_KEY for chat generation."
                )
            kwargs = {
                "api_key": settings.provider_api_key,
                "model": settings.generator_model,
                "temperature": 0,
            }
            if settings.provider_base_url:
                kwargs["base_url"] = settings.provider_base_url
            self._llm = ChatOpenAI(**kwargs)
        return self._llm

    def _format_context(self, compressed_contexts: List[Dict[str, object]]) -> str:
        if not compressed_contexts:
            return "No relevant context was retrieved."

        parts = []
        for index, item in enumerate(compressed_contexts, start=1):
            child_hit_lines = []
            for child in item["child_hits"][:2]:
                child_hit_lines.append(
                    "- child {0}, score {1:.3f}, excerpt: {2}".format(
                        child["child_index"],
                        float(child["hybrid_score"]),
                        str(child["content"])[:120],
                    )
                )
            parts.append(
                "[Parent {0}] file={1}, parent_index={2}, rerank_score={3}\n"
                "Matched child evidence:\n{4}\n\n"
                "Compressed parent content:\n{5}".format(
                    index,
                    item["source_file"],
                    item["parent_index"],
                    item.get("rerank_score", 0),
                    "\n".join(child_hit_lines) or "- no child evidence",
                    item["compressed_content"],
                )
            )
        return "\n\n".join(parts)


chat_service = ChatService()
