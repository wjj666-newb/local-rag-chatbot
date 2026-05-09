import math
import re
from typing import Dict, List, Optional

from langchain_openai import ChatOpenAI
from rank_bm25 import BM25Okapi

from app.config import settings
from app.services.registry_service import registry_service
from app.services.vector_service import vector_service


class RetrievalService:
    def __init__(self) -> None:
        self._bm25 = None
        self._bm25_records = []
        self._tokenized_corpus = []
        self._indexed_child_count = -1
        self._query_llm = None

    def refresh_indexes(self) -> None:
        records = registry_service.get_child_records()
        self._bm25_records = records
        self._tokenized_corpus = [self._tokenize(item["content"]) for item in records]
        self._bm25 = BM25Okapi(self._tokenized_corpus) if self._tokenized_corpus else None
        self._indexed_child_count = len(records)

    def retrieve(
        self,
        question: str,
        top_k: Optional[int] = None,
        document_id: Optional[str] = None,
    ) -> Dict[str, object]:
        if self._indexed_child_count != len(registry_service.get_child_records()):
            self.refresh_indexes()

        final_top_k = top_k or settings.final_top_k
        expanded_queries = self.expand_query(question)
        child_candidates = self._hybrid_search(expanded_queries, document_id)
        mmr_children = self._apply_mmr(question, child_candidates)
        parent_candidates = self._collect_parent_candidates(mmr_children)
        reranked_parents = self._rerank_parents(question, parent_candidates)
        return {
            "expanded_queries": expanded_queries,
            "child_hits": mmr_children,
            "parent_hits": reranked_parents[:final_top_k],
        }

    def expand_query(self, question: str) -> List[str]:
        if not settings.provider_api_key:
            return [question]
        try:
            prompt = (
                "You expand user search queries for RAG.\n"
                "Return {0} concise alternative retrieval queries for the input.\n"
                "Keep the original intent, vary wording, no numbering, one query per line.\n"
                "Question: {1}"
            ).format(settings.query_expansion_count, question)
            result = self._get_query_llm().invoke(prompt).content
            candidates = [item.strip("- ").strip() for item in result.splitlines() if item.strip()]
            unique = []
            for item in [question] + candidates:
                if item and item not in unique:
                    unique.append(item)
            return unique[: settings.query_expansion_count + 1]
        except Exception:
            return [question]

    def _hybrid_search(
        self, expanded_queries: List[str], document_id: Optional[str]
    ) -> List[Dict[str, object]]:
        candidates: Dict[str, Dict[str, object]] = {}

        for query in expanded_queries:
            vector_hits = vector_service.similarity_search(
                query=query,
                top_k=settings.vector_candidate_k,
                document_id=document_id,
            )
            for document, raw_score in vector_hits:
                child_id = document.metadata["child_id"]
                candidate = candidates.setdefault(
                    child_id,
                    {
                        "child_id": child_id,
                        "parent_id": document.metadata["parent_id"],
                        "document_id": document.metadata["document_id"],
                        "source_file": document.metadata["source_file"],
                        "parent_index": document.metadata["parent_index"],
                        "child_index": document.metadata["child_index"],
                        "content": document.page_content,
                        "vector_score": 0.0,
                        "bm25_score": 0.0,
                        "matched_queries": [],
                    },
                )
                candidate["vector_score"] = max(float(candidate["vector_score"]), self._clamp_score(raw_score))
                if query not in candidate["matched_queries"]:
                    candidate["matched_queries"].append(query)

        bm25_hits = self._bm25_search(expanded_queries, document_id, settings.bm25_candidate_k)
        for hit in bm25_hits:
            candidate = candidates.setdefault(
                hit["child_id"],
                {
                    "child_id": hit["child_id"],
                    "parent_id": hit["parent_id"],
                    "document_id": hit["document_id"],
                    "source_file": hit["source_file"],
                    "parent_index": hit["parent_index"],
                    "child_index": hit["child_index"],
                    "content": hit["content"],
                    "vector_score": 0.0,
                    "bm25_score": 0.0,
                    "matched_queries": [],
                },
            )
            candidate["bm25_score"] = max(float(candidate["bm25_score"]), float(hit["bm25_score"]))
            for query in hit["matched_queries"]:
                if query not in candidate["matched_queries"]:
                    candidate["matched_queries"].append(query)

        merged = list(candidates.values())
        for item in merged:
            item["hybrid_score"] = (
                0.6 * float(item["vector_score"]) + 0.4 * float(item["bm25_score"])
            )
        return sorted(merged, key=lambda record: float(record["hybrid_score"]), reverse=True)

    def _bm25_search(
        self,
        expanded_queries: List[str],
        document_id: Optional[str],
        top_k: int,
    ) -> List[Dict[str, object]]:
        if document_id:
            records = registry_service.get_child_records(document_id=document_id)
            tokenized = [self._tokenize(item["content"]) for item in records]
            bm25 = BM25Okapi(tokenized) if tokenized else None
        else:
            records = self._bm25_records
            bm25 = self._bm25

        if not bm25 or not records:
            return []

        score_map: Dict[str, Dict[str, object]] = {}
        for query in expanded_queries:
            tokens = self._tokenize(query)
            if not tokens:
                continue
            scores = bm25.get_scores(tokens)
            ranked_indices = sorted(
                range(len(scores)),
                key=lambda index: float(scores[index]),
                reverse=True,
            )[:top_k]

            max_score = max([float(scores[index]) for index in ranked_indices], default=0.0)
            for index in ranked_indices:
                raw_score = float(scores[index])
                if raw_score <= 0:
                    continue
                normalized = raw_score / max_score if max_score else 0.0
                record = records[index]
                hit = score_map.setdefault(
                    record["child_id"],
                    {
                        **record,
                        "bm25_score": 0.0,
                        "matched_queries": [],
                    },
                )
                hit["bm25_score"] = max(float(hit["bm25_score"]), normalized)
                if query not in hit["matched_queries"]:
                    hit["matched_queries"].append(query)

        return sorted(
            score_map.values(),
            key=lambda item: float(item["bm25_score"]),
            reverse=True,
        )[:top_k]

    def _apply_mmr(self, question: str, candidates: List[Dict[str, object]]) -> List[Dict[str, object]]:
        if not candidates:
            return []

        pool = candidates[: max(settings.mmr_candidate_k * 2, settings.mmr_candidate_k)]
        query_embedding = vector_service.embed_query(question)
        candidate_embeddings = vector_service.embed_documents([item["content"] for item in pool])

        selected_indices = []
        remaining_indices = list(range(len(pool)))
        lambda_mult = 0.7
        target_size = min(settings.mmr_candidate_k, len(pool))

        while remaining_indices and len(selected_indices) < target_size:
            best_index = None
            best_score = None
            for candidate_index in remaining_indices:
                query_similarity = self._cosine_similarity(
                    query_embedding,
                    candidate_embeddings[candidate_index],
                )
                diversity_penalty = 0.0
                if selected_indices:
                    diversity_penalty = max(
                        self._cosine_similarity(
                            candidate_embeddings[candidate_index],
                            candidate_embeddings[selected_index],
                        )
                        for selected_index in selected_indices
                    )

                score = (
                    lambda_mult * query_similarity
                    + 0.2 * float(pool[candidate_index]["hybrid_score"])
                    - (1 - lambda_mult) * diversity_penalty
                )
                if best_score is None or score > best_score:
                    best_score = score
                    best_index = candidate_index

            if best_index is None:
                break
            selected_indices.append(best_index)
            remaining_indices.remove(best_index)

        selected = []
        for rank, index in enumerate(selected_indices):
            item = dict(pool[index])
            item["mmr_rank"] = rank + 1
            selected.append(item)
        return selected

    def _collect_parent_candidates(
        self, child_hits: List[Dict[str, object]]
    ) -> List[Dict[str, object]]:
        grouped: Dict[str, Dict[str, object]] = {}
        for child in child_hits:
            parent_id = str(child["parent_id"])
            parent_record = registry_service.get_parent_record(parent_id)
            if not parent_record:
                continue
            candidate = grouped.setdefault(
                parent_id,
                {
                    "parent_id": parent_id,
                    "document_id": parent_record["document_id"],
                    "source_file": parent_record["source_file"],
                    "parent_index": parent_record["parent_index"],
                    "content": parent_record["content"],
                    "child_hits": [],
                    "best_child_score": 0.0,
                },
            )
            candidate["child_hits"].append(child)
            candidate["best_child_score"] = max(
                float(candidate["best_child_score"]),
                float(child["hybrid_score"]),
            )

        for candidate in grouped.values():
            candidate["child_hits"] = sorted(
                candidate["child_hits"],
                key=lambda item: float(item["hybrid_score"]),
                reverse=True,
            )
        return list(grouped.values())

    def _rerank_parents(
        self,
        question: str,
        parent_candidates: List[Dict[str, object]],
    ) -> List[Dict[str, object]]:
        if not parent_candidates:
            return []

        query_embedding = vector_service.embed_query(question)
        parent_embeddings = vector_service.embed_documents(
            [candidate["content"] for candidate in parent_candidates]
        )

        reranked = []
        for index, candidate in enumerate(parent_candidates):
            semantic_score = self._cosine_similarity(query_embedding, parent_embeddings[index])
            coverage_score = min(len(candidate["child_hits"]) / 3.0, 1.0)
            final_score = (
                0.55 * semantic_score
                + 0.35 * float(candidate["best_child_score"])
                + 0.10 * coverage_score
            )
            item = dict(candidate)
            item["rerank_score"] = round(final_score, 4)
            item["semantic_score"] = round(semantic_score, 4)
            reranked.append(item)

        return sorted(reranked, key=lambda item: float(item["rerank_score"]), reverse=True)

    def _get_query_llm(self) -> ChatOpenAI:
        if self._query_llm is None:
            kwargs = {
                "api_key": settings.provider_api_key,
                "model": settings.generator_model,
                "temperature": 0,
            }
            if settings.provider_base_url:
                kwargs["base_url"] = settings.provider_base_url
            self._query_llm = ChatOpenAI(**kwargs)
        return self._query_llm

    def _tokenize(self, text: str) -> List[str]:
        lowered = text.lower()
        latin_tokens = re.findall(r"[a-z0-9_]+", lowered)
        cjk_tokens = [char for char in lowered if "\u4e00" <= char <= "\u9fff"]
        return latin_tokens + cjk_tokens

    def _cosine_similarity(self, left: List[float], right: List[float]) -> float:
        denominator = self._norm(left) * self._norm(right)
        if denominator == 0:
            return 0.0
        return sum(l * r for l, r in zip(left, right)) / denominator

    def _norm(self, values: List[float]) -> float:
        return math.sqrt(sum(value * value for value in values))

    def _clamp_score(self, value: float) -> float:
        if value < 0:
            return 0.0
        if value > 1:
            return 1.0
        return float(value)


retrieval_service = RetrievalService()
