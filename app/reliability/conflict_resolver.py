"""Organize conflicts among retrieved evidence with authority annotations."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
import re
from typing import Any

from app.reliability.source_priority import (
    ApplicabilityStatus,
    AuthorityPriority,
    SourceAuthorityAssessment,
    sort_by_authority,
)


class ConflictResolverError(Exception):
    """Raised when conflict resolution input is malformed."""


@dataclass(frozen=True, slots=True)
class EvidenceClaim:
    """A deterministic claim signature extracted from evidence."""

    claim_key: str
    stance: str
    reason: str


@dataclass(frozen=True, slots=True)
class EvidenceWithAuthority:
    """Retrieved evidence plus its source authority assessment."""

    assessment: SourceAuthorityAssessment
    text: str = ""
    claim: EvidenceClaim | None = None
    raw_source: Any = None


@dataclass(frozen=True, slots=True)
class ConflictResolutionResult:
    """Organized evidence groups for downstream answer/evidence handling."""

    authoritative_sources: tuple[EvidenceWithAuthority, ...]
    supporting_sources: tuple[EvidenceWithAuthority, ...]
    conflicting_sources: tuple[EvidenceWithAuthority, ...]
    deprecated_sources: tuple[EvidenceWithAuthority, ...]
    context_only_sources: tuple[EvidenceWithAuthority, ...]
    unresolved_conflict: bool
    conflict_reasons: tuple[str, ...] = field(default_factory=tuple)


def resolve_conflicts(
    evidence: Iterable[EvidenceWithAuthority | SourceAuthorityAssessment | Mapping[str, Any]],
) -> ConflictResolutionResult:
    """Organize authority-annotated evidence and identify conflicts."""

    evidence_items = tuple(_normalize_evidence_item(item) for item in evidence)
    if not evidence_items:
        return ConflictResolutionResult(
            authoritative_sources=(),
            supporting_sources=(),
            conflicting_sources=(),
            deprecated_sources=(),
            context_only_sources=(),
            unresolved_conflict=False,
        )

    deprecated_sources = tuple(
        item for item in evidence_items if _is_deprecated(item.assessment)
    )
    context_only_sources = tuple(
        item for item in evidence_items if _is_context_only(item.assessment)
    )
    applicable_sources = tuple(
        item
        for item in evidence_items
        if _is_applicable_authoritative_candidate(item.assessment)
    )

    authoritative_sources = _highest_authority_evidence(applicable_sources)
    conflict_reasons: list[str] = []
    conflicting_sources: list[EvidenceWithAuthority] = []

    _collect_lower_authority_conflicts(
        authoritative_sources,
        applicable_sources,
        conflicting_sources,
        conflict_reasons,
    )
    _collect_deprecated_conflicts(
        authoritative_sources,
        deprecated_sources,
        conflicting_sources,
        conflict_reasons,
    )
    _collect_context_only_conflicts(
        authoritative_sources,
        context_only_sources,
        conflicting_sources,
        conflict_reasons,
    )
    unresolved_conflict = _collect_equal_authority_conflicts(
        authoritative_sources,
        conflicting_sources,
        conflict_reasons,
    )

    supporting_sources = tuple(
        item
        for item in applicable_sources
        if item not in authoritative_sources and item not in conflicting_sources
    )

    return ConflictResolutionResult(
        authoritative_sources=authoritative_sources,
        supporting_sources=_sort_evidence_by_authority(supporting_sources),
        conflicting_sources=_sort_evidence_by_authority(conflicting_sources),
        deprecated_sources=_sort_evidence_by_authority(deprecated_sources),
        context_only_sources=_sort_evidence_by_authority(context_only_sources),
        unresolved_conflict=unresolved_conflict,
        conflict_reasons=tuple(dict.fromkeys(conflict_reasons)),
    )


def _collect_lower_authority_conflicts(
    authoritative_sources: tuple[EvidenceWithAuthority, ...],
    applicable_sources: tuple[EvidenceWithAuthority, ...],
    conflicting_sources: list[EvidenceWithAuthority],
    conflict_reasons: list[str],
) -> None:
    authoritative_ids = {
        item.assessment.source_id for item in authoritative_sources
    }
    lower_authority_sources = tuple(
        item
        for item in applicable_sources
        if item.assessment.source_id not in authoritative_ids
    )

    for lower_authority in lower_authority_sources:
        if not lower_authority.claim:
            continue
        for authoritative in authoritative_sources:
            if _claims_conflict(authoritative.claim, lower_authority.claim):
                _append_unique(conflicting_sources, lower_authority)
                conflict_reasons.append(
                    "Lower-authority applicable source conflicts with higher-authority "
                    "evidence and is organized as overridden, not discarded: "
                    f"{lower_authority.assessment.source_id} conflicts with "
                    f"{authoritative.assessment.source_id}."
                )


def _collect_deprecated_conflicts(
    authoritative_sources: tuple[EvidenceWithAuthority, ...],
    deprecated_sources: tuple[EvidenceWithAuthority, ...],
    conflicting_sources: list[EvidenceWithAuthority],
    conflict_reasons: list[str],
) -> None:
    for deprecated in deprecated_sources:
        if not deprecated.claim:
            continue
        for authoritative in authoritative_sources:
            if _claims_conflict(authoritative.claim, deprecated.claim):
                _append_unique(conflicting_sources, deprecated)
                conflict_reasons.append(
                    "Deprecated source conflicts with higher-authority current evidence: "
                    f"{deprecated.assessment.source_id} conflicts with "
                    f"{authoritative.assessment.source_id}."
                )


def _collect_context_only_conflicts(
    authoritative_sources: tuple[EvidenceWithAuthority, ...],
    context_only_sources: tuple[EvidenceWithAuthority, ...],
    conflicting_sources: list[EvidenceWithAuthority],
    conflict_reasons: list[str],
) -> None:
    for context_only in context_only_sources:
        if not context_only.claim:
            continue
        for authoritative in authoritative_sources:
            if _claims_conflict(authoritative.claim, context_only.claim):
                _append_unique(conflicting_sources, context_only)
                conflict_reasons.append(
                    "Historical/context-only source conflicts with authoritative evidence "
                    "and cannot override it: "
                    f"{context_only.assessment.source_id} conflicts with "
                    f"{authoritative.assessment.source_id}."
                )


def _collect_equal_authority_conflicts(
    authoritative_sources: tuple[EvidenceWithAuthority, ...],
    conflicting_sources: list[EvidenceWithAuthority],
    conflict_reasons: list[str],
) -> bool:
    unresolved_conflict = False
    for index, left in enumerate(authoritative_sources):
        for right in authoritative_sources[index + 1 :]:
            if _claims_conflict(left.claim, right.claim):
                unresolved_conflict = True
                _append_unique(conflicting_sources, left)
                _append_unique(conflicting_sources, right)
                conflict_reasons.append(
                    "Equally authoritative applicable sources materially disagree: "
                    f"{left.assessment.source_id} conflicts with {right.assessment.source_id}."
                )
    return unresolved_conflict


def _highest_authority_evidence(
    evidence_items: tuple[EvidenceWithAuthority, ...],
) -> tuple[EvidenceWithAuthority, ...]:
    if not evidence_items:
        return ()

    highest_rank = max(item.assessment.priority_rank for item in evidence_items)
    return tuple(
        item for item in evidence_items if item.assessment.priority_rank == highest_rank
    )


def _normalize_evidence_item(
    item: EvidenceWithAuthority | SourceAuthorityAssessment | Mapping[str, Any],
) -> EvidenceWithAuthority:
    if isinstance(item, EvidenceWithAuthority):
        if item.claim is not None:
            return item
        return EvidenceWithAuthority(
            assessment=item.assessment,
            text=item.text,
            claim=_extract_claim(item.text, item.assessment.metadata),
            raw_source=item.raw_source,
        )

    if isinstance(item, SourceAuthorityAssessment):
        text = _optional_str(item.metadata.get("text")) or ""
        return EvidenceWithAuthority(
            assessment=item,
            text=text,
            claim=_extract_claim(text, item.metadata),
            raw_source=item,
        )

    if isinstance(item, Mapping):
        assessment = _extract_assessment(item)
        text = _extract_text(item)
        claim = _extract_claim(text, item)
        return EvidenceWithAuthority(
            assessment=assessment,
            text=text,
            claim=claim,
            raw_source=item,
        )

    raise ConflictResolverError("Evidence must include a source authority assessment.")


def _extract_assessment(item: Mapping[str, Any]) -> SourceAuthorityAssessment:
    for key in ("assessment", "authority_assessment", "source_authority"):
        assessment = item.get(key)
        if isinstance(assessment, SourceAuthorityAssessment):
            return assessment

    raise ConflictResolverError(
        "Evidence mapping must include a SourceAuthorityAssessment under "
        "'assessment', 'authority_assessment', or 'source_authority'."
    )


def _extract_text(item: Mapping[str, Any]) -> str:
    value = item.get("text")
    if value is not None:
        return str(value)

    metadata = item.get("metadata")
    if isinstance(metadata, Mapping) and metadata.get("text") is not None:
        return str(metadata["text"])

    return ""


def _extract_claim(text: str, metadata: Mapping[str, Any]) -> EvidenceClaim | None:
    explicit_claim = _explicit_claim(metadata)
    if explicit_claim:
        return explicit_claim

    metadata_mapping = metadata.get("metadata")
    if isinstance(metadata_mapping, Mapping):
        explicit_nested_claim = _explicit_claim(metadata_mapping)
        if explicit_nested_claim:
            return explicit_nested_claim

    return _claim_from_text(text)


def _explicit_claim(metadata: Mapping[str, Any]) -> EvidenceClaim | None:
    claim_key = _optional_str(metadata.get("claim_key") or metadata.get("topic"))
    stance = _optional_str(
        metadata.get("stance")
        or metadata.get("claim_value")
        or metadata.get("position")
    )
    if not claim_key or not stance:
        return None

    return EvidenceClaim(
        claim_key=_normalize_token(claim_key),
        stance=_normalize_token(stance),
        reason="Explicit claim annotation provided.",
    )


def _claim_from_text(text: str) -> EvidenceClaim | None:
    normalized_text = _normalize_text(text)
    if not normalized_text:
        return None

    cancellation_claim = _cancellation_fee_claim(normalized_text)
    if cancellation_claim:
        return cancellation_claim

    failed_pickup_claim = _failed_pickup_threshold_claim(normalized_text)
    if failed_pickup_claim:
        return failed_pickup_claim

    bulk_upload_claim = _bulk_upload_limit_claim(normalized_text)
    if bulk_upload_claim:
        return bulk_upload_claim

    return None


def _cancellation_fee_claim(text: str) -> EvidenceClaim | None:
    mentions_cancellation = "cancel" in text or "cancellation" in text
    if not mentions_cancellation:
        return None

    no_fee_patterns = (
        "no cancellation fee",
        "no fee",
        "waives the cancellation fee",
        "waived",
    )
    fee_patterns = (
        "charge inr 250",
        "inr 250 cancellation fee",
        "250 cancellation fee",
        "fee applied",
        "fee applies",
    )

    has_no_fee_language = any(pattern in text for pattern in no_fee_patterns)
    has_fee_language = any(pattern in text for pattern in fee_patterns)

    if has_no_fee_language and has_fee_language:
        return EvidenceClaim(
            claim_key="cancellation_fee",
            stance="conditional_fee_applies",
            reason="Detected both no-fee and fee-applies cancellation language.",
        )
    if has_no_fee_language:
        return EvidenceClaim(
            claim_key="cancellation_fee",
            stance="waived_or_no_fee",
            reason="Detected cancellation-fee waiver/no-fee language.",
        )
    if has_fee_language:
        return EvidenceClaim(
            claim_key="cancellation_fee",
            stance="fee_applies",
            reason="Detected cancellation-fee applies language.",
        )
    return None


def _failed_pickup_threshold_claim(text: str) -> EvidenceClaim | None:
    if "pickup" not in text or "credit" not in text:
        return None

    match = re.search(r"more than (\d+)\s+hours?", text)
    if not match:
        return None

    return EvidenceClaim(
        claim_key="failed_pickup_credit_threshold",
        stance=f"{match.group(1)}_hours",
        reason="Detected failed-pickup service-credit threshold.",
    )


def _bulk_upload_limit_claim(text: str) -> EvidenceClaim | None:
    if "bulk upload" not in text and "csv" not in text:
        return None

    match = re.search(r"(\d{1,3}(?:,\d{3})+|\d{4,})\s*rows?", text)
    if not match:
        return None

    return EvidenceClaim(
        claim_key="bulk_upload_row_limit",
        stance=match.group(1).replace(",", "") + "_rows",
        reason="Detected bulk-upload row limit.",
    )


def _claims_conflict(left: EvidenceClaim | None, right: EvidenceClaim | None) -> bool:
    if left is None or right is None:
        return False
    return left.claim_key == right.claim_key and left.stance != right.stance


def _is_applicable_authoritative_candidate(assessment: SourceAuthorityAssessment) -> bool:
    return (
        assessment.applicability_status is ApplicabilityStatus.APPLICABLE
        and not _is_deprecated(assessment)
        and not _is_context_only(assessment)
        and assessment.priority_rank > 0
    )


def _is_deprecated(assessment: SourceAuthorityAssessment) -> bool:
    return (
        assessment.priority is AuthorityPriority.DEPRECATED_REFERENCE
        or assessment.freshness == "deprecated"
        or "deprecated" in assessment.authority_category
    )


def _is_context_only(assessment: SourceAuthorityAssessment) -> bool:
    return assessment.priority is AuthorityPriority.HISTORICAL_CONTEXT


def _sort_evidence_by_authority(
    evidence_items: Iterable[EvidenceWithAuthority],
) -> tuple[EvidenceWithAuthority, ...]:
    sorted_assessments = sort_by_authority(item.assessment for item in evidence_items)
    by_source_id = {item.assessment.source_id: item for item in evidence_items}
    return tuple(by_source_id[assessment.source_id] for assessment in sorted_assessments)


def _append_unique(
    evidence_items: list[EvidenceWithAuthority],
    item: EvidenceWithAuthority,
) -> None:
    if all(existing.assessment.source_id != item.assessment.source_id for existing in evidence_items):
        evidence_items.append(item)


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip()
    return normalized or None


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def _normalize_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


__all__ = [
    "ConflictResolutionResult",
    "ConflictResolverError",
    "EvidenceClaim",
    "EvidenceWithAuthority",
    "resolve_conflicts",
]
