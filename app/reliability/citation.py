"""Citation helpers for user-visible evidence references."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class CitationType(str, Enum):
    """Supported citation source types."""

    DOCUMENT = "document"
    STRUCTURED_DATA = "structured_data"


class CitationError(Exception):
    """Raised when a citation cannot be built safely."""


@dataclass(frozen=True, slots=True)
class Citation:
    """Safe user-visible source reference."""

    citation_id: str
    citation_type: CitationType
    label: str
    document_name: str | None = None
    page_number: int | None = None
    section: str | None = None
    record_type: str | None = None
    record_id: str | None = None
    status: str | None = None
    metadata: dict[str, str | int | bool] = field(default_factory=dict)


def build_document_citation(source: Mapping[str, Any] | Any) -> Citation:
    """Build a citation from document metadata without inventing page/section."""

    metadata = _extract_metadata(source)
    document_name = _optional_str(metadata.get("document_name"))
    if not document_name:
        raise CitationError("Document citation requires document_name metadata.")

    page_number = _optional_int(metadata.get("page_number"))
    section = _optional_str(
        metadata.get("section")
        or metadata.get("clause")
        or metadata.get("heading")
    )
    status = _optional_str(metadata.get("status"))
    citation_id = _document_citation_id(
        document_name=document_name,
        page_number=page_number,
        section=section,
        status=status,
    )

    return Citation(
        citation_id=citation_id,
        citation_type=CitationType.DOCUMENT,
        label=_format_document_label(document_name, page_number, section, status),
        document_name=document_name,
        page_number=page_number,
        section=section,
        status=status,
        metadata=_safe_document_metadata(metadata),
    )


def build_structured_data_citation(
    record_type: str,
    record: Mapping[str, Any] | str,
    *,
    status: str | None = None,
) -> Citation:
    """Build a citation for an already-authorized structured-data record."""

    normalized_record_type = _normalize_record_type(record_type)
    record_id = _record_id_from_input(normalized_record_type, record)
    normalized_status = status or _record_status(record)
    citation_id = _structured_citation_id(
        record_type=normalized_record_type,
        record_id=record_id,
        status=normalized_status,
    )

    return Citation(
        citation_id=citation_id,
        citation_type=CitationType.STRUCTURED_DATA,
        label=_format_structured_label(
            normalized_record_type,
            record_id,
            normalized_status,
        ),
        record_type=normalized_record_type,
        record_id=record_id,
        status=normalized_status,
        metadata={},
    )


def build_citations_from_sources(
    sources: Iterable[Mapping[str, Any] | Any],
) -> tuple[Citation, ...]:
    """Build and deduplicate document citations from source-like objects."""

    citations: list[Citation] = []
    for source in sources:
        citations.append(build_document_citation(source))
    return deduplicate_citations(citations)


def deduplicate_citations(citations: Iterable[Citation]) -> tuple[Citation, ...]:
    """Return citations with duplicate citation IDs removed in first-seen order."""

    deduplicated: dict[str, Citation] = {}
    for citation in citations:
        deduplicated.setdefault(citation.citation_id, citation)
    return tuple(deduplicated.values())


def format_citation(citation: Citation) -> str:
    """Format one citation for display in the UI."""

    return citation.label


def format_citations(citations: Iterable[Citation]) -> tuple[str, ...]:
    """Format deduplicated citations for display in the UI."""

    return tuple(format_citation(citation) for citation in deduplicate_citations(citations))


def _extract_metadata(source: Mapping[str, Any] | Any) -> Mapping[str, Any]:
    if isinstance(source, Mapping):
        metadata = source.get("metadata")
        if isinstance(metadata, Mapping):
            return metadata
        return source

    metadata = getattr(source, "metadata", None)
    if isinstance(metadata, Mapping):
        return metadata

    assessment = getattr(source, "assessment", None)
    assessment_metadata = getattr(assessment, "metadata", None)
    if isinstance(assessment_metadata, Mapping):
        return assessment_metadata

    return {}


def _safe_document_metadata(metadata: Mapping[str, Any]) -> dict[str, str | int | bool]:
    safe_keys = {
        "document_type",
        "authority_category",
        "is_current",
        "chunk_index",
    }
    safe_metadata: dict[str, str | int | bool] = {}
    for key in safe_keys:
        value = metadata.get(key)
        if isinstance(value, str | int | bool):
            safe_metadata[key] = value
    return safe_metadata


def _record_id_from_input(record_type: str, record: Mapping[str, Any] | str) -> str:
    if isinstance(record, str):
        record_id = record.strip()
        if not record_id:
            raise CitationError("Structured-data citation requires a record ID.")
        return record_id

    candidate_keys = (
        f"{record_type}_id",
        "record_id",
        "id",
    )
    for key in candidate_keys:
        value = _optional_str(record.get(key))
        if value:
            return value

    raise CitationError(f"Structured-data citation requires {record_type}_id.")


def _record_status(record: Mapping[str, Any] | str) -> str | None:
    if not isinstance(record, Mapping):
        return None
    return _optional_str(record.get("status"))


def _normalize_record_type(record_type: str) -> str:
    normalized = record_type.strip().lower()
    if normalized.endswith("s"):
        normalized = normalized[:-1]
    if normalized not in {"account", "order", "ticket"}:
        raise CitationError(f"Unsupported structured-data record type: {record_type}")
    return normalized


def _format_document_label(
    document_name: str,
    page_number: int | None,
    section: str | None,
    status: str | None,
) -> str:
    parts = [document_name]
    if page_number is not None:
        parts.append(f"p. {page_number}")
    if section:
        parts.append(section)
    if status and status.lower() in {"current", "deprecated", "unknown"}:
        parts.append(status.lower())
    return " | ".join(parts)


def _format_structured_label(
    record_type: str,
    record_id: str,
    status: str | None,
) -> str:
    label = f"{record_type.title()} {record_id}"
    if status:
        label = f"{label} | {status.lower()}"
    return label


def _document_citation_id(
    *,
    document_name: str,
    page_number: int | None,
    section: str | None,
    status: str | None,
) -> str:
    parts = [
        "doc",
        _slug(document_name),
        f"p{page_number}" if page_number is not None else "punknown",
    ]
    if section:
        parts.append(_slug(section))
    if status:
        parts.append(_slug(status))
    return ":".join(parts)


def _structured_citation_id(
    *,
    record_type: str,
    record_id: str,
    status: str | None,
) -> str:
    parts = ["data", _slug(record_type), _slug(record_id)]
    if status:
        parts.append(_slug(status))
    return ":".join(parts)


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip()
    return normalized or None


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _slug(value: str) -> str:
    normalized = "".join(
        character.lower() if character.isalnum() else "-"
        for character in value.strip()
    )
    return "-".join(part for part in normalized.split("-") if part)


__all__ = [
    "Citation",
    "CitationError",
    "CitationType",
    "build_citations_from_sources",
    "build_document_citation",
    "build_structured_data_citation",
    "deduplicate_citations",
    "format_citation",
    "format_citations",
]
