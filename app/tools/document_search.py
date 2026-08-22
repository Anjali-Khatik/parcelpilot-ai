"""Agent-callable document retrieval tool for ParcelPilot sources."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import re
from typing import Any

from app.data.access_control import AccessDeniedError
from app.reliability.source_priority import (
    SourceApplicabilityContext,
    SourceAuthorityAssessment,
    assess_source_authority,
)
from app.retrieval.embeddings import embed_query
from app.retrieval.reranker import RerankContext, RerankedSearchResult, rerank_results
from app.retrieval.vector_store import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_TOP_K,
    MAX_TOP_K,
    VectorSearchResult,
    initialize_vector_store,
)
from app.security.authentication import UserContext
from app.security.roles import Role


DEFAULT_RETRIEVAL_MULTIPLIER = 4
ALLOWED_DOCUMENT_TYPES: frozenset[str] = frozenset(
    {
        "customer_agreement",
        "policy",
        "sop",
        "product_documentation",
        "other",
    }
)
SUBJECT_STOP_WORDS: frozenset[str] = frozenset(
    {
        "about",
        "after",
        "allow",
        "allowed",
        "before",
        "does",
        "from",
        "have",
        "their",
        "there",
        "this",
        "what",
        "when",
        "where",
        "which",
        "with",
        "would",
    }
)


class DocumentSearchToolError(Exception):
    """Raised when the document search tool receives invalid input."""


@dataclass(frozen=True, slots=True)
class DocumentSearchInput:
    """Input schema for ParcelPilot document retrieval."""

    query: str
    user_context: UserContext
    account_id: str | None = None
    customer_name: str | None = None
    document_type: str | None = None
    include_deprecated: bool = False
    top_k: int = DEFAULT_TOP_K
    collection_name: str = DEFAULT_COLLECTION_NAME


@dataclass(frozen=True, slots=True)
class EvidenceItem:
    """One retrieved evidence item with retrieval and authority metadata."""

    source_id: str
    text: str
    metadata: dict[str, Any]
    vector_score: float | None
    rerank_score: float
    authority: SourceAuthorityAssessment


@dataclass(frozen=True, slots=True)
class ToolResult:
    """Document-search tool result for downstream agent nodes."""

    query: str
    evidence_items: tuple[EvidenceItem, ...]
    filters_applied: dict[str, Any] = field(default_factory=dict)
    include_deprecated: bool = False


def search_documents(
    tool_input: DocumentSearchInput | Mapping[str, Any],
) -> ToolResult:
    """Retrieve relevant document evidence without answering the user."""

    normalized_input = _normalize_input(tool_input)
    query = _validate_query(normalized_input.query)
    top_k = _validate_top_k(normalized_input.top_k)
    document_type = _normalize_document_type(normalized_input.document_type)
    account_id = _resolve_requested_account(normalized_input)
    customer_name = _optional_str(normalized_input.customer_name)

    chroma_filters = _build_chroma_filters(
        account_id=account_id,
        document_type=document_type,
        include_deprecated=normalized_input.include_deprecated,
    )
    query_embedding = embed_query(query)
    vector_results = initialize_vector_store(
        collection_name=normalized_input.collection_name
    ).search(
        query_embedding,
        top_k=_expanded_top_k(top_k),
        filters=chroma_filters,
    )
    scoped_results = _post_filter_results(
        vector_results,
        user_context=normalized_input.user_context,
        account_id=account_id,
        document_type=document_type,
        include_deprecated=normalized_input.include_deprecated,
    )
    reranked_results = rerank_results(
        query,
        scoped_results,
        context=RerankContext(
            account_id=account_id,
            customer_name=customer_name,
            document_type=document_type,
        ),
        limit=top_k,
    )
    evidence_items = tuple(
        _build_evidence_item(
            result,
            query=query,
            account_id=account_id,
            customer_name=customer_name,
            document_type=document_type,
        )
        for result in reranked_results
    )

    return ToolResult(
        query=query,
        evidence_items=evidence_items,
        filters_applied=_public_filters(
            account_id=account_id,
            document_type=document_type,
            include_deprecated=normalized_input.include_deprecated,
        ),
        include_deprecated=normalized_input.include_deprecated,
    )


def _normalize_input(tool_input: DocumentSearchInput | Mapping[str, Any]) -> DocumentSearchInput:
    if isinstance(tool_input, DocumentSearchInput):
        return tool_input
    if not isinstance(tool_input, Mapping):
        raise DocumentSearchToolError("document search input must be a mapping or DocumentSearchInput.")

    try:
        return DocumentSearchInput(
            query=tool_input["query"],
            user_context=tool_input["user_context"],
            account_id=_optional_str(tool_input.get("account_id")),
            customer_name=_optional_str(tool_input.get("customer_name")),
            document_type=_optional_str(tool_input.get("document_type")),
            include_deprecated=bool(tool_input.get("include_deprecated", False)),
            top_k=int(tool_input.get("top_k", DEFAULT_TOP_K)),
            collection_name=str(tool_input.get("collection_name", DEFAULT_COLLECTION_NAME)),
        )
    except KeyError as exc:
        raise DocumentSearchToolError(f"Missing document search input field: {exc.args[0]}") from exc


def _build_evidence_item(
    result: RerankedSearchResult,
    *,
    query: str,
    account_id: str | None,
    customer_name: str | None,
    document_type: str | None,
) -> EvidenceItem:
    authority = assess_source_authority(
        {
            "chunk_id": result.chunk_id,
            "text": result.text,
            "metadata": result.metadata,
        },
        context=SourceApplicabilityContext(
            account_id=account_id,
            customer_name=customer_name,
            subject_terms=_subject_terms(query),
            preferred_document_types=frozenset({document_type} if document_type else ()),
        ),
    )
    return EvidenceItem(
        source_id=result.chunk_id,
        text=result.text,
        metadata=dict(result.metadata),
        vector_score=result.original_score,
        rerank_score=result.rerank_score,
        authority=authority,
    )


def _build_chroma_filters(
    *,
    account_id: str | None,
    document_type: str | None,
    include_deprecated: bool,
) -> dict[str, Any] | None:
    filters: dict[str, Any] = {}
    if document_type:
        filters["document_type"] = document_type
    if not include_deprecated:
        filters["status"] = "current"
    if document_type == "customer_agreement" and account_id:
        filters["account_id"] = account_id
    return filters or None


def _post_filter_results(
    results: Sequence[VectorSearchResult],
    *,
    user_context: UserContext,
    account_id: str | None,
    document_type: str | None,
    include_deprecated: bool,
) -> tuple[VectorSearchResult, ...]:
    return tuple(
        result
        for result in results
        if _result_allowed(
            result,
            user_context=user_context,
            account_id=account_id,
            document_type=document_type,
            include_deprecated=include_deprecated,
        )
    )


def _result_allowed(
    result: VectorSearchResult,
    *,
    user_context: UserContext,
    account_id: str | None,
    document_type: str | None,
    include_deprecated: bool,
) -> bool:
    metadata = result.metadata
    result_document_type = _optional_str(metadata.get("document_type"))
    result_status = _optional_str(metadata.get("status"))
    result_account_id = _optional_str(metadata.get("account_id"))

    if document_type and result_document_type != document_type:
        return False
    if not include_deprecated and result_status == "deprecated":
        return False

    if result_document_type == "customer_agreement":
        if result_account_id is None:
            return False
        if account_id is not None and result_account_id != account_id:
            return False
        return result_account_id in user_context.authorized_account_ids

    if result_account_id is not None and result_account_id not in user_context.authorized_account_ids:
        return False

    return True


def _resolve_requested_account(tool_input: DocumentSearchInput) -> str | None:
    requested_account_id = _optional_str(tool_input.account_id)
    if tool_input.user_context.role is Role.CUSTOMER:
        if requested_account_id and requested_account_id != tool_input.user_context.account_id:
            raise AccessDeniedError()
        return tool_input.user_context.account_id

    if requested_account_id and requested_account_id not in tool_input.user_context.authorized_account_ids:
        raise AccessDeniedError()
    return requested_account_id


def _expanded_top_k(top_k: int) -> int:
    return min(MAX_TOP_K, max(top_k, top_k * DEFAULT_RETRIEVAL_MULTIPLIER))


def _public_filters(
    *,
    account_id: str | None,
    document_type: str | None,
    include_deprecated: bool,
) -> dict[str, Any]:
    filters: dict[str, Any] = {"include_deprecated": include_deprecated}
    if account_id:
        filters["account_id"] = account_id
    if document_type:
        filters["document_type"] = document_type
    return filters


def _subject_terms(query: str) -> frozenset[str]:
    tokens = [
        token
        for token in re.findall(r"[A-Za-z0-9_-]+", query)
        if len(token) > 2 and token.lower() not in SUBJECT_STOP_WORDS
    ]
    return frozenset(tokens[:12])


def _validate_query(query: str) -> str:
    if not isinstance(query, str):
        raise DocumentSearchToolError("query must be a string.")
    normalized = query.strip()
    if not normalized:
        raise DocumentSearchToolError("query must not be empty.")
    return normalized


def _validate_top_k(top_k: int) -> int:
    if not isinstance(top_k, int):
        raise DocumentSearchToolError("top_k must be an integer.")
    if top_k < 1:
        raise DocumentSearchToolError("top_k must be at least 1.")
    if top_k > MAX_TOP_K:
        raise DocumentSearchToolError(f"top_k cannot exceed {MAX_TOP_K}.")
    return top_k


def _normalize_document_type(document_type: str | None) -> str | None:
    if document_type is None:
        return None
    normalized = document_type.strip().lower()
    if normalized not in ALLOWED_DOCUMENT_TYPES:
        raise DocumentSearchToolError(f"Unsupported document_type: {document_type}")
    return normalized


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip()
    return normalized or None


__all__ = [
    "ALLOWED_DOCUMENT_TYPES",
    "DEFAULT_RETRIEVAL_MULTIPLIER",
    "DocumentSearchInput",
    "DocumentSearchToolError",
    "EvidenceItem",
    "ToolResult",
    "search_documents",
]
