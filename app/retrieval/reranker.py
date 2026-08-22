"""Lightweight deterministic reranking for retrieval results."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import math
import re
from typing import Any

from app.retrieval.vector_store import VectorSearchResult


DEFAULT_RERANK_LIMIT = 10
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
ENTITY_PATTERN = re.compile(
    r"\b(?:ACCT-\d+|ORD-\d+|TKT-\d+|P[1-3])\b",
    flags=re.IGNORECASE,
)
SCORE_WEIGHTS: Mapping[str, float] = {
    "semantic": 0.45,
    "lexical": 0.25,
    "entity": 0.15,
    "metadata": 0.10,
    "status": 0.05,
}


class RerankerError(Exception):
    """Raised when retrieval results cannot be reranked safely."""


@dataclass(frozen=True, slots=True)
class RerankContext:
    """Optional known context used to assess metadata applicability."""

    account_id: str | None = None
    customer_name: str | None = None
    document_type: str | None = None
    document_name: str | None = None
    entities: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True, slots=True)
class RerankScoreComponents:
    """Transparent deterministic score components for one result."""

    semantic: float
    lexical: float
    entity: float
    metadata: float
    status: float

    def weighted_total(self) -> float:
        """Return the configured weighted score."""

        return (
            self.semantic * SCORE_WEIGHTS["semantic"]
            + self.lexical * SCORE_WEIGHTS["lexical"]
            + self.entity * SCORE_WEIGHTS["entity"]
            + self.metadata * SCORE_WEIGHTS["metadata"]
            + self.status * SCORE_WEIGHTS["status"]
        )


@dataclass(frozen=True, slots=True)
class RerankedSearchResult:
    """A vector search result with deterministic reranking scores attached."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]
    distance: float | None
    original_score: float | None
    rerank_score: float
    score_components: RerankScoreComponents
    original_rank: int
    reranked_rank: int


def rerank_results(
    query: str,
    results: Iterable[VectorSearchResult],
    *,
    context: RerankContext | Mapping[str, Any] | None = None,
    limit: int | None = DEFAULT_RERANK_LIMIT,
) -> tuple[RerankedSearchResult, ...]:
    """Rerank semantic results with deterministic hybrid relevance signals."""

    normalized_query = _validate_query(query)
    result_list = list(results)
    if not result_list:
        return ()

    normalized_limit = _validate_limit(limit, len(result_list))
    rerank_context = _normalize_context(context)
    lexical_scores = _lexical_scores(normalized_query, [result.text for result in result_list])
    query_entities = _extract_query_entities(normalized_query, rerank_context)

    scored_results: list[RerankedSearchResult] = []
    for original_index, result in enumerate(result_list, start=1):
        components = RerankScoreComponents(
            semantic=_semantic_score(result),
            lexical=lexical_scores[original_index - 1],
            entity=_entity_score(result, query_entities, rerank_context),
            metadata=_metadata_score(result.metadata, rerank_context),
            status=_status_score(result.metadata),
        )
        scored_results.append(
            RerankedSearchResult(
                chunk_id=result.chunk_id,
                text=result.text,
                metadata=dict(result.metadata),
                distance=result.distance,
                original_score=result.score,
                rerank_score=components.weighted_total(),
                score_components=components,
                original_rank=original_index,
                reranked_rank=0,
            )
        )

    ordered_results = sorted(
        scored_results,
        key=lambda item: (-item.rerank_score, item.original_rank),
    )
    return tuple(
        _with_rank(result, reranked_rank=index)
        for index, result in enumerate(ordered_results[:normalized_limit], start=1)
    )


def _validate_query(query: str) -> str:
    if not isinstance(query, str):
        raise RerankerError("query must be a string.")

    normalized_query = query.strip()
    if not normalized_query:
        raise RerankerError("query must not be empty.")
    return normalized_query


def _validate_limit(limit: int | None, result_count: int) -> int:
    if limit is None:
        return result_count
    if not isinstance(limit, int) or limit < 1:
        raise RerankerError("limit must be a positive integer or None.")
    return min(limit, result_count)


def _normalize_context(context: RerankContext | Mapping[str, Any] | None) -> RerankContext:
    if context is None:
        return RerankContext()
    if isinstance(context, RerankContext):
        return context

    raw_entities = context.get("entities", ())
    entities = frozenset(str(entity).strip() for entity in raw_entities if str(entity).strip())
    return RerankContext(
        account_id=_optional_str(context.get("account_id")),
        customer_name=_optional_str(context.get("customer_name")),
        document_type=_optional_str(context.get("document_type")),
        document_name=_optional_str(context.get("document_name")),
        entities=entities,
    )


def _lexical_scores(query: str, documents: Sequence[str]) -> list[float]:
    tokenized_query = _tokenize(query)
    tokenized_documents = [_tokenize(document) for document in documents]
    if not tokenized_query or not any(tokenized_documents):
        return [0.0 for _ in documents]

    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        return _token_overlap_scores(tokenized_query, tokenized_documents)

    raw_scores = BM25Okapi(tokenized_documents).get_scores(tokenized_query)
    return _normalize_numeric_scores(raw_scores)


def _token_overlap_scores(
    tokenized_query: Sequence[str],
    tokenized_documents: Sequence[Sequence[str]],
) -> list[float]:
    query_terms = set(tokenized_query)
    if not query_terms:
        return [0.0 for _ in tokenized_documents]

    scores: list[float] = []
    for document_tokens in tokenized_documents:
        document_terms = set(document_tokens)
        scores.append(len(query_terms.intersection(document_terms)) / len(query_terms))
    return scores


def _normalize_numeric_scores(scores: Sequence[float]) -> list[float]:
    numeric_scores = [float(score) if math.isfinite(float(score)) else 0.0 for score in scores]
    max_score = max(numeric_scores, default=0.0)
    min_score = min(numeric_scores, default=0.0)
    if max_score <= 0.0:
        return [0.0 for _ in numeric_scores]
    if math.isclose(max_score, min_score):
        return [1.0 if score > 0.0 else 0.0 for score in numeric_scores]
    return [(score - min_score) / (max_score - min_score) for score in numeric_scores]


def _semantic_score(result: VectorSearchResult) -> float:
    if result.score is None:
        return 0.0
    return _clamp(result.score)


def _entity_score(
    result: VectorSearchResult,
    query_entities: frozenset[str],
    context: RerankContext,
) -> float:
    entity_terms = set(query_entities)
    if context.account_id:
        entity_terms.add(context.account_id.upper())
    if context.customer_name:
        entity_terms.update(_tokenize(context.customer_name))

    if not entity_terms:
        return 0.0

    searchable_text = _searchable_result_text(result)
    matches = sum(1 for entity in entity_terms if entity.lower() in searchable_text)
    return _clamp(matches / len(entity_terms))


def _metadata_score(metadata: Mapping[str, Any], context: RerankContext) -> float:
    score = 0.5

    metadata_account_id = _optional_str(metadata.get("account_id"))
    metadata_customer_name = _optional_str(metadata.get("customer_name"))
    metadata_document_type = _optional_str(metadata.get("document_type"))
    metadata_document_name = _optional_str(metadata.get("document_name"))

    if context.account_id and metadata_account_id:
        score += 0.35 if metadata_account_id.upper() == context.account_id.upper() else -0.35
    elif context.account_id and metadata_document_type == "customer_agreement":
        score -= 0.25

    if context.customer_name and metadata_customer_name:
        score += 0.15 if _same_text(metadata_customer_name, context.customer_name) else -0.10

    if context.document_type and metadata_document_type:
        score += 0.20 if metadata_document_type.lower() == context.document_type.lower() else -0.10

    if context.document_name and metadata_document_name:
        score += 0.20 if metadata_document_name.lower() == context.document_name.lower() else -0.10

    return _clamp(score)


def _status_score(metadata: Mapping[str, Any]) -> float:
    status = str(metadata.get("status", "unknown")).strip().lower()
    if status == "current":
        return 1.0
    if status == "deprecated":
        return 0.15
    return 0.5


def _extract_query_entities(query: str, context: RerankContext) -> frozenset[str]:
    entities = {match.group(0).upper() for match in ENTITY_PATTERN.finditer(query)}
    entities.update(entity.upper() for entity in context.entities)
    return frozenset(entities)


def _searchable_result_text(result: VectorSearchResult) -> str:
    metadata_values = " ".join(str(value) for value in result.metadata.values() if value is not None)
    return f"{result.text} {metadata_values}".lower()


def _tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in TOKEN_PATTERN.finditer(text)]


def _same_text(left: str, right: str) -> bool:
    return " ".join(_tokenize(left)) == " ".join(_tokenize(right))


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip()
    return normalized or None


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _with_rank(result: RerankedSearchResult, *, reranked_rank: int) -> RerankedSearchResult:
    return RerankedSearchResult(
        chunk_id=result.chunk_id,
        text=result.text,
        metadata=result.metadata,
        distance=result.distance,
        original_score=result.original_score,
        rerank_score=result.rerank_score,
        score_components=result.score_components,
        original_rank=result.original_rank,
        reranked_rank=reranked_rank,
    )


__all__ = [
    "DEFAULT_RERANK_LIMIT",
    "RerankContext",
    "RerankScoreComponents",
    "RerankedSearchResult",
    "RerankerError",
    "SCORE_WEIGHTS",
    "rerank_results",
]
