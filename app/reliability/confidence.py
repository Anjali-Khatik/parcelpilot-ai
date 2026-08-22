"""Deterministic confidence assessment for response routing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from app.reliability.conflict_resolver import ConflictResolutionResult


HIGH_CONFIDENCE_MIN_RETRIEVAL_SCORE = 0.70
MEDIUM_CONFIDENCE_MIN_RETRIEVAL_SCORE = 0.45
MIN_AUTHORITATIVE_SOURCES_FOR_HIGH = 1


class ConfidenceLevel(str, Enum):
    """Coarse confidence levels for routing decisions."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass(frozen=True, slots=True)
class ConfidenceAssessment:
    """Deterministic assessment of whether the system can answer directly."""

    level: ConfidenceLevel
    can_answer: bool
    should_escalate: bool
    reasons: tuple[str, ...] = field(default_factory=tuple)
    missing_information: tuple[str, ...] = field(default_factory=tuple)


def assess_confidence(
    *,
    conflict_result: ConflictResolutionResult | None = None,
    required_records_found: bool = True,
    required_structured_fields: Mapping[str, Any] | None = None,
    retrieval_scores: Sequence[float] = (),
    requested_exception_supported: bool | None = None,
    requires_human_judgment: bool = False,
    additional_missing_information: Sequence[str] = (),
) -> ConfidenceAssessment:
    """Assess whether available evidence is reliable enough to answer."""

    reasons: list[str] = []
    missing_information: list[str] = [
        item.strip() for item in additional_missing_information if item.strip()
    ]

    hard_blockers = _collect_hard_blockers(
        conflict_result=conflict_result,
        required_records_found=required_records_found,
        required_structured_fields=required_structured_fields,
        requested_exception_supported=requested_exception_supported,
        requires_human_judgment=requires_human_judgment,
        reasons=reasons,
        missing_information=missing_information,
    )

    authoritative_count = _authoritative_source_count(conflict_result)
    best_retrieval_score = _best_retrieval_score(retrieval_scores)
    has_conflict_context = bool(conflict_result and conflict_result.conflicting_sources)

    if authoritative_count:
        reasons.append(f"Found {authoritative_count} authoritative applicable source(s).")
    else:
        reasons.append("No authoritative applicable source was available.")
        missing_information.append("authoritative_source")
        hard_blockers.append("missing_authoritative_source")

    if best_retrieval_score is None:
        reasons.append("No retrieval quality score was provided.")
    elif best_retrieval_score >= HIGH_CONFIDENCE_MIN_RETRIEVAL_SCORE:
        reasons.append("Retrieval quality is strong.")
    elif best_retrieval_score >= MEDIUM_CONFIDENCE_MIN_RETRIEVAL_SCORE:
        reasons.append("Retrieval quality is acceptable but not strong.")
    else:
        reasons.append("Retrieval quality is weak.")

    if has_conflict_context and not (conflict_result and conflict_result.unresolved_conflict):
        reasons.append("Contradictory evidence was identified and organized by authority.")

    if requested_exception_supported is True:
        reasons.append("Requested exception is supported by available deterministic evidence.")
    elif requested_exception_supported is False:
        reasons.append("Requested exception is not supported by available deterministic evidence.")

    return _build_assessment(
        hard_blockers=hard_blockers,
        authoritative_count=authoritative_count,
        best_retrieval_score=best_retrieval_score,
        reasons=reasons,
        missing_information=missing_information,
    )


def _collect_hard_blockers(
    *,
    conflict_result: ConflictResolutionResult | None,
    required_records_found: bool,
    required_structured_fields: Mapping[str, Any] | None,
    requested_exception_supported: bool | None,
    requires_human_judgment: bool,
    reasons: list[str],
    missing_information: list[str],
) -> list[str]:
    hard_blockers: list[str] = []

    if not required_records_found:
        hard_blockers.append("missing_required_record")
        reasons.append("Required structured record was not found.")
        missing_information.append("required_record")

    missing_fields = _missing_structured_fields(required_structured_fields)
    if missing_fields:
        hard_blockers.append("missing_required_structured_fields")
        reasons.append("Required structured-data field(s) are missing.")
        missing_information.extend(missing_fields)

    if conflict_result and conflict_result.unresolved_conflict:
        hard_blockers.append("unresolved_conflict")
        reasons.append("Equally authoritative applicable sources materially disagree.")
        missing_information.append("human_conflict_review")

    if requires_human_judgment:
        hard_blockers.append("requires_human_judgment")
        reasons.append("Question requires human judgment beyond deterministic evidence.")
        missing_information.append("human_judgment")

    if requested_exception_supported is None:
        reasons.append("No deterministic exception-support decision was provided.")
    elif requested_exception_supported is False:
        hard_blockers.append("unsupported_exception")
        missing_information.append("supported_exception_evidence")

    return hard_blockers


def _build_assessment(
    *,
    hard_blockers: Sequence[str],
    authoritative_count: int,
    best_retrieval_score: float | None,
    reasons: Sequence[str],
    missing_information: Sequence[str],
) -> ConfidenceAssessment:
    unique_reasons = tuple(dict.fromkeys(reason for reason in reasons if reason))
    unique_missing_information = tuple(
        dict.fromkeys(item for item in missing_information if item)
    )

    if hard_blockers:
        return ConfidenceAssessment(
            level=ConfidenceLevel.LOW,
            can_answer=False,
            should_escalate=True,
            reasons=unique_reasons,
            missing_information=unique_missing_information,
        )

    if authoritative_count >= MIN_AUTHORITATIVE_SOURCES_FOR_HIGH and (
        best_retrieval_score is not None
        and best_retrieval_score >= HIGH_CONFIDENCE_MIN_RETRIEVAL_SCORE
    ):
        return ConfidenceAssessment(
            level=ConfidenceLevel.HIGH,
            can_answer=True,
            should_escalate=False,
            reasons=unique_reasons,
            missing_information=unique_missing_information,
        )

    if authoritative_count > 0 and (
        best_retrieval_score is None
        or best_retrieval_score >= MEDIUM_CONFIDENCE_MIN_RETRIEVAL_SCORE
    ):
        return ConfidenceAssessment(
            level=ConfidenceLevel.MEDIUM,
            can_answer=True,
            should_escalate=False,
            reasons=unique_reasons,
            missing_information=unique_missing_information,
        )

    return ConfidenceAssessment(
        level=ConfidenceLevel.LOW,
        can_answer=False,
        should_escalate=True,
        reasons=unique_reasons,
        missing_information=unique_missing_information,
    )


def _authoritative_source_count(conflict_result: ConflictResolutionResult | None) -> int:
    if conflict_result is None:
        return 0
    return len(conflict_result.authoritative_sources)


def _best_retrieval_score(retrieval_scores: Sequence[float]) -> float | None:
    valid_scores = [
        float(score)
        for score in retrieval_scores
        if isinstance(score, int | float) and 0.0 <= float(score) <= 1.0
    ]
    if not valid_scores:
        return None
    return max(valid_scores)


def _missing_structured_fields(fields: Mapping[str, Any] | None) -> tuple[str, ...]:
    if not fields:
        return ()

    missing_fields: list[str] = []
    for field_name, value in fields.items():
        if value is None:
            missing_fields.append(field_name)
        elif isinstance(value, str) and not value.strip():
            missing_fields.append(field_name)

    return tuple(missing_fields)


__all__ = [
    "HIGH_CONFIDENCE_MIN_RETRIEVAL_SCORE",
    "MEDIUM_CONFIDENCE_MIN_RETRIEVAL_SCORE",
    "MIN_AUTHORITATIVE_SOURCES_FOR_HIGH",
    "ConfidenceAssessment",
    "ConfidenceLevel",
    "assess_confidence",
]
