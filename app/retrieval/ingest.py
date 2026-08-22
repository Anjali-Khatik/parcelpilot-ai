"""Load and normalize ParcelPilot PDF source documents."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from pathlib import Path
import re
from typing import Any, Mapping


DEFAULT_DOCUMENTS_DIR = Path("data/documents")


class DocumentIngestError(Exception):
    """Base class for document ingestion errors."""


class DocumentDirectoryMissingError(DocumentIngestError):
    """Raised when the configured document directory is unavailable."""


class DocumentReadError(DocumentIngestError):
    """Raised when a PDF cannot be read or parsed."""


class DocumentType(str, Enum):
    """Supported ParcelPilot source document categories."""

    CUSTOMER_AGREEMENT = "customer_agreement"
    POLICY = "policy"
    SOP = "sop"
    PRODUCT_DOCUMENTATION = "product_documentation"
    OTHER = "other"


class DocumentStatus(str, Enum):
    """Normalized document lifecycle status."""

    CURRENT = "current"
    DEPRECATED = "deprecated"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class DocumentConfig:
    """Deterministic metadata hints for a known supplied document."""

    document_type: DocumentType
    authority_category: str
    status: DocumentStatus = DocumentStatus.UNKNOWN
    account_id: str | None = None
    customer_name: str | None = None


@dataclass(frozen=True, slots=True)
class DocumentMetadata:
    """Normalized metadata shared by every page from a source document."""

    document_name: str
    source_path: str
    document_type: DocumentType
    version: str | None
    status: DocumentStatus
    authority_category: str
    is_current: bool
    account_id: str | None = None
    customer_name: str | None = None
    effective_date: date | None = None
    raw_status: str | None = None
    title: str | None = None

    def as_dict(self) -> dict[str, Any]:
        """Return metadata as plain values suitable for chunk/vector stores."""

        return {
            "document_name": self.document_name,
            "source_path": self.source_path,
            "document_type": self.document_type.value,
            "version": self.version,
            "status": self.status.value,
            "authority_category": self.authority_category,
            "is_current": self.is_current,
            "account_id": self.account_id,
            "customer_name": self.customer_name,
            "effective_date": self.effective_date.isoformat()
            if self.effective_date
            else None,
            "raw_status": self.raw_status,
            "title": self.title,
        }


@dataclass(frozen=True, slots=True)
class LoadedDocumentPage:
    """One extracted PDF page with normalized text and metadata."""

    text: str
    page_number: int
    metadata: DocumentMetadata

    def as_chunk_source(self) -> dict[str, Any]:
        """Return a simple shape for downstream chunking code."""

        page_metadata = self.metadata.as_dict()
        page_metadata["page_number"] = self.page_number
        return {"text": self.text, "metadata": page_metadata}


@dataclass(frozen=True, slots=True)
class LoadedDocument:
    """A normalized PDF document and its extracted pages."""

    metadata: DocumentMetadata
    pages: tuple[LoadedDocumentPage, ...] = field(default_factory=tuple)

    @property
    def text(self) -> str:
        """Return all page text joined in document order."""

        return "\n\n".join(page.text for page in self.pages)


DOCUMENT_CONFIGS: Mapping[str, DocumentConfig] = {
    "01_Support_Policy_v3_CURRENT.pdf": DocumentConfig(
        document_type=DocumentType.POLICY,
        authority_category="current_policy",
        status=DocumentStatus.CURRENT,
    ),
    "02_Support_Policy_v2_DEPRECATED.pdf": DocumentConfig(
        document_type=DocumentType.POLICY,
        authority_category="deprecated_policy",
        status=DocumentStatus.DEPRECATED,
    ),
    "03_Cancellation_and_Service_Credit_SOP_v4.pdf": DocumentConfig(
        document_type=DocumentType.SOP,
        authority_category="current_sop",
        status=DocumentStatus.CURRENT,
    ),
    "04_Product_Operations_Guide_and_Known_Issues.pdf": DocumentConfig(
        document_type=DocumentType.PRODUCT_DOCUMENTATION,
        authority_category="current_product_documentation",
        status=DocumentStatus.CURRENT,
    ),
    "05_Northstar_Logistics_Enterprise_Agreement.pdf": DocumentConfig(
        document_type=DocumentType.CUSTOMER_AGREEMENT,
        authority_category="customer_agreement",
        status=DocumentStatus.CURRENT,
        account_id="ACCT-001",
        customer_name="Northstar Logistics",
    ),
    "06_LumenWorks_Service_Agreement.pdf": DocumentConfig(
        document_type=DocumentType.CUSTOMER_AGREEMENT,
        authority_category="customer_agreement",
        status=DocumentStatus.CURRENT,
        account_id="ACCT-002",
        customer_name="LumenWorks",
    ),
}
"""Deterministic metadata mapping for the supplied assessment PDF filenames."""


def load_documents(documents_dir: str | Path = DEFAULT_DOCUMENTS_DIR) -> tuple[LoadedDocument, ...]:
    """Load all PDF documents from a directory in stable filename order."""

    directory = Path(documents_dir)
    if not directory.exists() or not directory.is_dir():
        raise DocumentDirectoryMissingError(f"Document directory not found: {directory}")

    pdf_paths = sorted(directory.glob("*.pdf"))
    return tuple(load_document(path) for path in pdf_paths)


def load_document(path: str | Path) -> LoadedDocument:
    """Load one PDF document and extract page text plus deterministic metadata."""

    pdf_path = Path(path)
    if not pdf_path.exists() or not pdf_path.is_file():
        raise DocumentReadError(f"Document not found: {pdf_path}")

    reader = _read_pdf(pdf_path)
    raw_pages = _extract_pages(reader, pdf_path)
    full_text = "\n".join(raw_pages)
    metadata = _build_metadata(pdf_path, full_text)

    pages = tuple(
        LoadedDocumentPage(
            text=normalize_pdf_text(page_text),
            page_number=index,
            metadata=metadata,
        )
        for index, page_text in enumerate(raw_pages, start=1)
    )
    return LoadedDocument(metadata=metadata, pages=pages)


def normalize_pdf_text(text: str) -> str:
    """Normalize extracted PDF text while preserving the source wording."""

    normalized = text.replace("\u00a0", " ")
    normalized = re.sub(r"[ \t]+", " ", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def _read_pdf(pdf_path: Path) -> Any:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise DocumentReadError("pypdf is required to load PDF documents.") from exc

    try:
        return PdfReader(str(pdf_path))
    except Exception as exc:
        raise DocumentReadError(f"Unable to read PDF document: {pdf_path}") from exc


def _extract_pages(reader: Any, pdf_path: Path) -> tuple[str, ...]:
    pages: list[str] = []
    try:
        for page in reader.pages:
            pages.append(page.extract_text() or "")
    except Exception as exc:
        raise DocumentReadError(f"Unable to extract text from PDF: {pdf_path}") from exc

    if not pages:
        raise DocumentReadError(f"PDF contains no pages: {pdf_path}")
    return tuple(pages)


def _build_metadata(pdf_path: Path, text: str) -> DocumentMetadata:
    config = DOCUMENT_CONFIGS.get(pdf_path.name)
    document_type = config.document_type if config else _classify_document_type(pdf_path.name, text)
    raw_status = _extract_raw_status(text)
    status = _normalize_status(raw_status, config.status if config else None)
    version = _extract_version(pdf_path.name, text)
    account_id = (config.account_id if config else None) or _extract_account_id(text)
    customer_name = (config.customer_name if config else None) or _extract_customer_name(text)
    effective_date = _extract_effective_date(text)
    authority_category = _authority_category(config, document_type, status)

    return DocumentMetadata(
        document_name=pdf_path.name,
        source_path=str(pdf_path),
        document_type=document_type,
        version=version,
        status=status,
        authority_category=authority_category,
        is_current=status is DocumentStatus.CURRENT,
        account_id=account_id,
        customer_name=customer_name,
        effective_date=effective_date,
        raw_status=raw_status,
        title=_extract_title(text),
    )


def _classify_document_type(filename: str, text: str) -> DocumentType:
    signal = f"{filename} {text[:500]}".lower()
    if "agreement" in signal:
        return DocumentType.CUSTOMER_AGREEMENT
    if "support policy" in signal or "policy" in signal:
        return DocumentType.POLICY
    if "sop" in signal:
        return DocumentType.SOP
    if "product operations" in signal or "known issues" in signal:
        return DocumentType.PRODUCT_DOCUMENTATION
    return DocumentType.OTHER


def _normalize_status(
    raw_status: str | None,
    configured_status: DocumentStatus | None,
) -> DocumentStatus:
    if raw_status:
        normalized = raw_status.lower()
        if "deprecated" in normalized or "do not use" in normalized:
            return DocumentStatus.DEPRECATED
        if "current" in normalized or "active" in normalized:
            return DocumentStatus.CURRENT

    filename_status = configured_status or DocumentStatus.UNKNOWN
    return filename_status


def _authority_category(
    config: DocumentConfig | None,
    document_type: DocumentType,
    status: DocumentStatus,
) -> str:
    if config:
        return config.authority_category
    if status is DocumentStatus.DEPRECATED:
        return "deprecated_reference"
    if document_type is DocumentType.CUSTOMER_AGREEMENT:
        return "customer_agreement"
    if document_type is DocumentType.POLICY:
        return "current_policy" if status is DocumentStatus.CURRENT else "policy"
    if document_type is DocumentType.SOP:
        return "current_sop" if status is DocumentStatus.CURRENT else "sop"
    if document_type is DocumentType.PRODUCT_DOCUMENTATION:
        return (
            "current_product_documentation"
            if status is DocumentStatus.CURRENT
            else "product_documentation"
        )
    return "other"


def _extract_title(text: str) -> str | None:
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    return first_line or None


def _extract_raw_status(text: str) -> str | None:
    match = re.search(r"\bStatus:\s*([^\n]+)", text, flags=re.IGNORECASE)
    if not match:
        return None
    return re.split(r"\s{2,}|Effective:|Updated:|Account:", match.group(1).strip())[0].strip()


def _extract_version(filename: str, text: str) -> str | None:
    match = re.search(r"\bv(?P<version>\d+(?:\.\d+)*)\b", filename, flags=re.IGNORECASE)
    if not match:
        match = re.search(r"\bv(?P<version>\d+(?:\.\d+)*)\b", text, flags=re.IGNORECASE)
    return f"v{match.group('version')}" if match else None


def _extract_account_id(text: str) -> str | None:
    match = re.search(r"\bAccount:\s*(ACCT-\d+)\b", text, flags=re.IGNORECASE)
    return match.group(1).upper() if match else None


def _extract_customer_name(text: str) -> str | None:
    match = re.search(
        r"\bCustomer:\s*([^\n]+?)(?:\s{2,}|Term:|Plan:|Status:)",
        text,
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    return match.group(1).strip()


def _extract_effective_date(text: str) -> date | None:
    match = re.search(
        r"\b(?:Effective|Updated):\s*(\d{1,2}\s+[A-Za-z]+\s+\d{4})",
        text,
        flags=re.IGNORECASE,
    )
    if not match:
        return None

    try:
        return datetime.strptime(match.group(1), "%d %B %Y").date()
    except ValueError:
        return None


__all__ = [
    "DEFAULT_DOCUMENTS_DIR",
    "DOCUMENT_CONFIGS",
    "DocumentConfig",
    "DocumentDirectoryMissingError",
    "DocumentIngestError",
    "DocumentMetadata",
    "DocumentReadError",
    "DocumentStatus",
    "DocumentType",
    "LoadedDocument",
    "LoadedDocumentPage",
    "load_document",
    "load_documents",
    "normalize_pdf_text",
]
