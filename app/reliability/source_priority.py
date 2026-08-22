"""Deterministic source authority and applicability assessment.

This module evaluates source metadata independently of vector similarity. It
does not create final answers or resolve semantic conflicts between clauses.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
import re
from typing import Any


class AuthorityPriority(str, Enum):
    """Ordered source-authority bands used by reliability code."""

    CUSTOMER_AGREEMENT = "customer_agreement"
    CURRENT_POLICY_OR_SOP = "current_policy_or_sop"
    CURRENT_PRODUCT_DOCUMENTATION = "current_product_documentation"
    DEPRECATED_REFERENCE = "deprecated_reference"
    HISTORICAL_CONTEXT = "historical_context"
    UNKNOWN = "unknown"


class ApplicabilityStatus(str, Enum):
    """Deterministic applicability state for a source."""

    APPLICABLE = "applicable"
    NOT_APPLICABLE = "not_applicable"
    UNKNOWN = "unknown"


PRIORITY_ORDER: Mapping[AuthorityPriority, int] = {
    AuthorityPriority.CUSTOMER_AGREEMENT: 100,
    AuthorityPriority.CURRENT_POLICY_OR_SOP: 80,
    AuthorityPriority.CURRENT_PRODUCT_DOCUMENTATION: 65,
    AuthorityPriority.DEPRECATED_REFERENCE: 25,
    AuthorityPriority.HISTORICAL_CONTEXT: 10,
    AuthorityPriority.UNKNOWN: 0,
}
"""Coarse ordering for source authority, separate from retrieval relevance."""


CONTEXT_ONLY_DOCUMENT_TYPES: frozenset[str] = frozenset(
    {
        "historical_ticket",
        "ticket_resolution",
        "internal_note",
    }
)


@dataclass(frozen=True, slots=True)
class SourceApplicabilityContext:
    """Known request context for deterministic applicability checks."""

    account_id: str | None = None
    customer_name: str | None = None
    subject_terms: frozenset[str] = field(default_factory=frozenset)
    preferred_document_types: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True, slots=True)
class SourceAuthorityAssessment:
    """Authority and applicability assessment for one retrieved source."""

    source_id: str
    authority_category: str
    freshness: str
    customer_specific: bool
    applicable: bool
    applicability_status: ApplicabilityStatus
    priority: AuthorityPriority
    priority_rank: int
    reason: str
    metadata: dict[str, Any] = field(default_factory=dict)


def assess_source_authority(
    source: Mapping[str, Any] | Any,
    *,
    context: SourceApplicabilityContext | Mapping[str, Any] | None = None,
    text: str | None = None,
    source_id: str | None = None,
) -> SourceAuthorityAssessment:
    """Assess authority and applicability for one source-like object."""

    metadata = _extract_metadata(source)
    normalized_context = _normalize_context(context)
    normalized_source_id = source_id or _extract_source_id(source, metadata)
    source_text = text if text is not None else _extract_text(source)

    document_type = _normalized(metadata.get("document_type"))
    status = _normalized(metadata.get("status")) or "unknown"
    authority_category = (
        _normalized(metadata.get("authority_category"))
        or _authority_category(document_type, status)
    )
    customer_specific = _is_customer_specific(metadata, document_type)
    priority = _priority_for_source(document_type, status, authority_category)

    applicability_status, applicability_reason = _assess_applicability(
        metadata=metadata,
        document_type=document_type,
        status=status,
        context=normalized_context,
        text=source_text,
    )
    priority_rank = _priority_rank(priority, document_type, normalized_context)
    if applicability_status is ApplicabilityStatus.NOT_APPLICABLE:
        priority_rank = 0

    return SourceAuthorityAssessment(
        source_id=normalized_source_id,
        authority_category=authority_category,
        freshness=status,
        customer_specific=customer_specific,
        applicable=applicability_status is ApplicabilityStatus.APPLICABLE,
        applicability_status=applicability_status,
        priority=priority,
        priority_rank=priority_rank,
        reason=_build_reason(priority, status, customer_specific, applicability_reason),
        metadata=dict(metadata),
    )


def assess_sources(
    sources: Iterable[Mapping[str, Any] | Any],
    *,
    context: SourceApplicabilityContext | Mapping[str, Any] | None = None,
) -> tuple[SourceAuthorityAssessment, ...]:
    """Assess multiple sources in input order."""

    return tuple(assess_source_authority(source, context=context) for source in sources)


def sort_by_authority(
    assessments: Iterable[SourceAuthorityAssessment],
) -> tuple[SourceAuthorityAssessment, ...]:
    """Sort assessments by deterministic source authority only."""

    return tuple(
        sorted(
            assessments,
            key=lambda assessment: (
                -assessment.priority_rank,
                assessment.source_id,
            ),
        )
    )


def highest_authority_sources(
    assessments: Iterable[SourceAuthorityAssessment],
) -> tuple[SourceAuthorityAssessment, ...]:
    """Return all applicable sources tied for highest authority rank."""

    applicable = [
        assessment
        for assessment in assessments
        if assessment.applicability_status is ApplicabilityStatus.APPLICABLE
    ]
    if not applicable:
        return ()

    highest_rank = max(assessment.priority_rank for assessment in applicable)
    return tuple(
        assessment for assessment in applicable if assessment.priority_rank == highest_rank
    )


def _priority_for_source(
    document_type: str,
    status: str,
    authority_category: str,
) -> AuthorityPriority:
    if document_type in CONTEXT_ONLY_DOCUMENT_TYPES:
        return AuthorityPriority.HISTORICAL_CONTEXT
    if status == "deprecated" or "deprecated" in authority_category:
        return AuthorityPriority.DEPRECATED_REFERENCE
    if document_type == "customer_agreement":
        return AuthorityPriority.CUSTOMER_AGREEMENT
    if document_type in {"policy", "sop"} and status == "current":
        return AuthorityPriority.CURRENT_POLICY_OR_SOP
    if document_type == "product_documentation" and status == "current":
        return AuthorityPriority.CURRENT_PRODUCT_DOCUMENTATION
    return AuthorityPriority.UNKNOWN


def _priority_rank(
    priority: AuthorityPriority,
    document_type: str,
    context: SourceApplicabilityContext,
) -> int:
    base_rank = PRIORITY_ORDER[priority]
    if document_type in context.preferred_document_types and base_rank > 0:
        return min(95, base_rank + 20)
    return base_rank


def _assess_applicability(
    *,
    metadata: Mapping[str, Any],
    document_type: str,
    status: str,
    context: SourceApplicabilityContext,
    text: str | None,
) -> tuple[ApplicabilityStatus, str]:
    if document_type in CONTEXT_ONLY_DOCUMENT_TYPES:
        return (
            ApplicabilityStatus.UNKNOWN,
            "Historical ticket or note is context only and may contain incorrect guidance.",
        )

    account_status, account_reason = _account_applicability(metadata, document_type, context)
    if account_status is ApplicabilityStatus.NOT_APPLICABLE:
        return account_status, account_reason

    subject_status, subject_reason = _subject_applicability(
        text=text,
        context=context,
        document_type=document_type,
    )
    if subject_status is ApplicabilityStatus.NOT_APPLICABLE:
        return subject_status, subject_reason

    if status == "deprecated":
        return (
            ApplicabilityStatus.UNKNOWN,
            "Deprecated source may identify conflicts but should not normally determine the answer.",
        )

    if account_status is ApplicabilityStatus.UNKNOWN or subject_status is ApplicabilityStatus.UNKNOWN:
        return (
            ApplicabilityStatus.UNKNOWN,
            _join_reasons(account_reason, subject_reason)
            or "Applicability cannot be fully determined from metadata alone.",
        )

    return ApplicabilityStatus.APPLICABLE, _join_reasons(account_reason, subject_reason)


def _account_applicability(
    metadata: Mapping[str, Any],
    document_type: str,
    context: SourceApplicabilityContext,
) -> tuple[ApplicabilityStatus, str]:
    source_account_id = _optional_str(metadata.get("account_id"))
    source_customer_name = _optional_str(metadata.get("customer_name"))

    if document_type != "customer_agreement" and not source_account_id:
        return ApplicabilityStatus.APPLICABLE, "General source is not customer-specific."

    if source_account_id:
        if not context.account_id:
            return (
                ApplicabilityStatus.UNKNOWN,
                "Customer-specific source requires account context.",
            )
        if source_account_id.upper() != context.account_id.upper():
            return (
                ApplicabilityStatus.NOT_APPLICABLE,
                "Customer-specific source applies to a different account.",
            )
        return ApplicabilityStatus.APPLICABLE, "Customer-specific source matches account."

    if source_customer_name:
        if not context.customer_name:
            return (
                ApplicabilityStatus.UNKNOWN,
                "Customer-specific source requires customer context.",
            )
        if _normalize_text(source_customer_name) != _normalize_text(context.customer_name):
            return (
                ApplicabilityStatus.NOT_APPLICABLE,
                "Customer-specific source applies to a different customer.",
            )
        return ApplicabilityStatus.APPLICABLE, "Customer-specific source matches customer."

    if document_type == "customer_agreement":
        return (
            ApplicabilityStatus.UNKNOWN,
            "Customer agreement is missing account/customer metadata.",
        )

    return ApplicabilityStatus.APPLICABLE, "Source has no customer-specific scope."


def _subject_applicability(
    *,
    text: str | None,
    context: SourceApplicabilityContext,
    document_type: str,
) -> tuple[ApplicabilityStatus, str]:
    if not context.subject_terms:
        if document_type == "customer_agreement":
            return (
                ApplicabilityStatus.UNKNOWN,
                "No subject terms were provided to confirm clause-level agreement applicability.",
            )
        return (
            ApplicabilityStatus.APPLICABLE,
            "No subject terms were provided for clause-level applicability checks.",
        )

    if not text:
        return (
            ApplicabilityStatus.UNKNOWN,
            "Subject terms were provided but source text was unavailable.",
        )

    searchable_text = _normalize_text(text)
    matched_terms = [
        term
        for term in context.subject_terms
        if _normalize_text(term) and _normalize_text(term) in searchable_text
    ]
    if matched_terms:
        return (
            ApplicabilityStatus.APPLICABLE,
            "Source text matches subject term(s): " + ", ".join(sorted(matched_terms)),
        )

    return (
        ApplicabilityStatus.UNKNOWN,
        "No deterministic subject-term match found in source text.",
    )


def _authority_category(document_type: str, status: str) -> str:
    if status == "deprecated":
        return "deprecated_reference"
    if document_type == "customer_agreement":
        return "customer_agreement"
    if document_type == "policy":
        return "current_policy" if status == "current" else "policy"
    if document_type == "sop":
        return "current_sop" if status == "current" else "sop"
    if document_type == "product_documentation":
        return "current_product_documentation" if status == "current" else document_type
    if document_type in CONTEXT_ONLY_DOCUMENT_TYPES:
        return "historical_context"
    return "unknown"


def _is_customer_specific(metadata: Mapping[str, Any], document_type: str) -> bool:
    return bool(
        document_type == "customer_agreement"
        or metadata.get("account_id")
        or metadata.get("customer_name")
    )


def _build_reason(
    priority: AuthorityPriority,
    status: str,
    customer_specific: bool,
    applicability_reason: str,
) -> str:
    parts: list[str] = []
    if priority is AuthorityPriority.CUSTOMER_AGREEMENT:
        parts.append("Customer agreements are highest authority when they apply.")
    elif priority is AuthorityPriority.CURRENT_POLICY_OR_SOP:
        parts.append("Current policies and SOPs govern general support/process rules.")
    elif priority is AuthorityPriority.CURRENT_PRODUCT_DOCUMENTATION:
        parts.append("Product documentation is authoritative for product behavior and known issues.")
    elif priority is AuthorityPriority.DEPRECATED_REFERENCE:
        parts.append("Deprecated sources are reference material and normally should not govern.")
    elif priority is AuthorityPriority.HISTORICAL_CONTEXT:
        parts.append("Historical ticket material is context only and may be wrong.")
    else:
        parts.append("Source authority could not be determined from metadata.")

    parts.append(f"Freshness/status: {status}.")
    parts.append("Customer-specific source." if customer_specific else "General source.")
    if applicability_reason:
        parts.append(applicability_reason)
    return " ".join(parts)


def _extract_metadata(source: Mapping[str, Any] | Any) -> Mapping[str, Any]:
    if isinstance(source, Mapping):
        metadata = source.get("metadata")
        if isinstance(metadata, Mapping):
            return metadata
        return source

    metadata = getattr(source, "metadata", None)
    if isinstance(metadata, Mapping):
        return metadata
    return {}


def _extract_source_id(source: Mapping[str, Any] | Any, metadata: Mapping[str, Any]) -> str:
    if not isinstance(source, Mapping):
        chunk_id = getattr(source, "chunk_id", None)
        if chunk_id:
            return str(chunk_id)

    for key in ("chunk_id", "source_id", "document_name", "source_path"):
        value = metadata.get(key)
        if value:
            return str(value)

    if isinstance(source, Mapping):
        for key in ("chunk_id", "source_id", "id"):
            value = source.get(key)
            if value:
                return str(value)

    return "unknown_source"


def _extract_text(source: Mapping[str, Any] | Any) -> str | None:
    if isinstance(source, Mapping):
        value = source.get("text")
        return str(value) if value is not None else None

    value = getattr(source, "text", None)
    return str(value) if value is not None else None


def _normalize_context(
    context: SourceApplicabilityContext | Mapping[str, Any] | None,
) -> SourceApplicabilityContext:
    if context is None:
        return SourceApplicabilityContext()
    if isinstance(context, SourceApplicabilityContext):
        return context

    return SourceApplicabilityContext(
        account_id=_optional_str(context.get("account_id")),
        customer_name=_optional_str(context.get("customer_name")),
        subject_terms=frozenset(
            str(term).strip()
            for term in context.get("subject_terms", ())
            if str(term).strip()
        ),
        preferred_document_types=frozenset(
            _normalized(term)
            for term in context.get("preferred_document_types", ())
            if _normalized(term)
        ),
    )


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip()
    return normalized or None


def _normalized(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip().lower()


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def _join_reasons(*reasons: str) -> str:
    return " ".join(reason for reason in reasons if reason)


__all__ = [
    "ApplicabilityStatus",
    "AuthorityPriority",
    "CONTEXT_ONLY_DOCUMENT_TYPES",
    "PRIORITY_ORDER",
    "SourceApplicabilityContext",
    "SourceAuthorityAssessment",
    "assess_source_authority",
    "assess_sources",
    "highest_authority_sources",
    "sort_by_authority",
]
