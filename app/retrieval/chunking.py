"""Deterministic text chunking for normalized ParcelPilot documents."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
from typing import Any, Iterable, Sequence

from app.retrieval.ingest import LoadedDocument, LoadedDocumentPage


DEFAULT_CHUNK_SIZE = 1_100
DEFAULT_CHUNK_OVERLAP = 180
MIN_CHUNK_SIZE = 120
MAX_CHUNK_SIZE = 1_600


class ChunkingError(Exception):
    """Raised when document text cannot be chunked safely."""


@dataclass(frozen=True, slots=True)
class RetrievalChunk:
    """Chunk text plus metadata suitable for retrieval indexing."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]


def chunk_documents(
    documents: Iterable[LoadedDocument],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> tuple[RetrievalChunk, ...]:
    """Chunk documents in deterministic input/page order."""

    _validate_chunk_settings(chunk_size, chunk_overlap)
    chunks: list[RetrievalChunk] = []
    for document in documents:
        chunks.extend(
            chunk_document(
                document,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return tuple(chunks)


def chunk_document(
    document: LoadedDocument,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> tuple[RetrievalChunk, ...]:
    """Chunk every page in a loaded document."""

    _validate_chunk_settings(chunk_size, chunk_overlap)
    chunks: list[RetrievalChunk] = []
    for page in document.pages:
        chunks.extend(
            chunk_page(
                page,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return tuple(chunks)


def chunk_page(
    page: LoadedDocumentPage,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> tuple[RetrievalChunk, ...]:
    """Chunk one loaded document page while preserving page metadata."""

    _validate_chunk_settings(chunk_size, chunk_overlap)
    normalized_text = normalize_chunk_text(page.text)
    if not normalized_text:
        return ()

    blocks = _text_to_blocks(normalized_text)
    units = _merge_headings_with_following_content(blocks)
    chunk_texts = _split_units_into_chunks(
        units,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks: list[RetrievalChunk] = []
    for chunk_index, text in enumerate(chunk_texts, start=1):
        metadata = page.metadata.as_dict()
        metadata.update(
            {
                "page_number": page.page_number,
                "chunk_index": chunk_index,
                "chunk_size_chars": len(text),
            }
        )
        chunk_id = make_chunk_id(
            document_name=page.metadata.document_name,
            page_number=page.page_number,
            chunk_index=chunk_index,
            text=text,
        )
        chunks.append(RetrievalChunk(chunk_id=chunk_id, text=text, metadata=metadata))

    return tuple(chunks)


def normalize_chunk_text(text: str) -> str:
    """Normalize excessive whitespace while keeping paragraph structure."""

    normalized = text.replace("\u00a0", " ").replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[ \t]+", " ", normalized)
    normalized = re.sub(r"\n[ \t]+", "\n", normalized)
    normalized = re.sub(r"[ \t]+\n", "\n", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def make_chunk_id(
    *,
    document_name: str,
    page_number: int,
    chunk_index: int,
    text: str,
) -> str:
    """Create a deterministic chunk ID from source identity and text."""

    source_slug = _slugify(document_name.rsplit(".", 1)[0])
    text_hash = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    return f"{source_slug}:p{page_number:03d}:c{chunk_index:03d}:{text_hash}"


def _validate_chunk_settings(chunk_size: int, chunk_overlap: int) -> None:
    if chunk_size < MIN_CHUNK_SIZE:
        raise ChunkingError(f"chunk_size must be at least {MIN_CHUNK_SIZE}.")
    if chunk_size > MAX_CHUNK_SIZE:
        raise ChunkingError(f"chunk_size must not exceed {MAX_CHUNK_SIZE}.")
    if chunk_overlap < 0:
        raise ChunkingError("chunk_overlap must not be negative.")
    if chunk_overlap >= chunk_size:
        raise ChunkingError("chunk_overlap must be smaller than chunk_size.")


def _text_to_blocks(text: str) -> list[str]:
    blocks: list[str] = []
    current_paragraph: list[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            _flush_paragraph(current_paragraph, blocks)
            continue

        if _is_heading(line) or _starts_new_list_item(line):
            _flush_paragraph(current_paragraph, blocks)
            current_paragraph.append(line)
            continue

        current_paragraph.append(line)

    _flush_paragraph(current_paragraph, blocks)
    return blocks


def _flush_paragraph(current_paragraph: list[str], blocks: list[str]) -> None:
    if not current_paragraph:
        return

    paragraph = " ".join(current_paragraph)
    paragraph = re.sub(r"\s+", " ", paragraph).strip()
    if paragraph:
        blocks.append(paragraph)
    current_paragraph.clear()


def _merge_headings_with_following_content(blocks: Sequence[str]) -> list[str]:
    units: list[str] = []
    index = 0

    while index < len(blocks):
        block = blocks[index]
        if _is_heading(block) and index + 1 < len(blocks):
            units.append(f"{block}\n{blocks[index + 1]}")
            index += 2
            continue

        units.append(block)
        index += 1

    return units


def _split_units_into_chunks(
    units: Sequence[str],
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    chunks: list[str] = []
    current = ""

    for unit in units:
        unit = unit.strip()
        if not unit:
            continue

        candidate = _join_chunk_text(current, unit)
        if current and len(candidate) > chunk_size:
            _append_chunk(chunks, current)
            current = _overlap_text(chunks[-1], chunk_overlap)

        if len(unit) > chunk_size:
            if current.strip():
                _append_chunk(chunks, current)
                current = _overlap_text(chunks[-1], chunk_overlap)

            oversized_parts = _split_oversized_unit(unit, chunk_size=chunk_size)
            for part in oversized_parts[:-1]:
                _append_chunk(chunks, _join_chunk_text(current, part))
                current = _overlap_text(chunks[-1], chunk_overlap)
            current = _join_chunk_text(current, oversized_parts[-1])
            continue

        current = _join_chunk_text(current, unit)

    if current.strip():
        _append_chunk(chunks, current)

    return _merge_tiny_tail_chunks(chunks)


def _split_oversized_unit(unit: str, *, chunk_size: int) -> list[str]:
    sentences = _split_sentences(unit)
    if len(sentences) == 1 and len(sentences[0]) > MAX_CHUNK_SIZE:
        return _split_by_words(sentences[0], chunk_size=chunk_size)

    parts: list[str] = []
    current = ""
    for sentence in sentences:
        candidate = _join_chunk_text(current, sentence)
        if current and len(candidate) > chunk_size:
            parts.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        parts.append(current)
    return parts


def _split_sentences(text: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def _split_by_words(text: str, *, chunk_size: int) -> list[str]:
    words = text.split()
    parts: list[str] = []
    current_words: list[str] = []

    for word in words:
        candidate_words = [*current_words, word]
        if current_words and len(" ".join(candidate_words)) > chunk_size:
            parts.append(" ".join(current_words))
            current_words = [word]
        else:
            current_words = candidate_words

    if current_words:
        parts.append(" ".join(current_words))
    return parts


def _append_chunk(chunks: list[str], text: str) -> None:
    normalized = normalize_chunk_text(text)
    if normalized:
        chunks.append(normalized)


def _merge_tiny_tail_chunks(chunks: list[str]) -> list[str]:
    if len(chunks) < 2 or len(chunks[-1]) >= MIN_CHUNK_SIZE:
        return chunks

    merged = _join_chunk_text(chunks[-2], chunks[-1])
    if len(merged) <= MAX_CHUNK_SIZE:
        return [*chunks[:-2], merged]
    return chunks


def _join_chunk_text(left: str, right: str) -> str:
    if not left:
        return right.strip()
    if not right:
        return left.strip()
    return f"{left.strip()}\n\n{right.strip()}"


def _overlap_text(text: str, chunk_overlap: int) -> str:
    if chunk_overlap == 0 or len(text) <= chunk_overlap:
        return ""

    tail = text[-chunk_overlap:]
    boundary = tail.find(" ")
    if boundary > -1:
        tail = tail[boundary + 1 :]
    return tail.strip()


def _is_heading(line: str) -> bool:
    return bool(
        re.match(r"^\d+(?:\.\d+)*\.\s+\S", line)
        or re.match(r"^[A-Z][A-Za-z0-9 &'/-]{2,80}:$", line)
        or re.match(r"^ParcelPilot\b", line)
        or line.lower().startswith("status: ")
    )


def _starts_new_list_item(line: str) -> bool:
    return bool(
        re.match(r"^(?:[-*]|\u2022|\?)\s+", line)
        or re.match(r"^[A-Z][A-Z0-9_-]{1,12}\s+-\s+", line)
    )


def _slugify(value: str) -> str:
    slug = re.sub(r"[^0-9a-zA-Z]+", "-", value.strip().lower())
    return re.sub(r"-+", "-", slug).strip("-")


__all__ = [
    "DEFAULT_CHUNK_OVERLAP",
    "DEFAULT_CHUNK_SIZE",
    "MAX_CHUNK_SIZE",
    "MIN_CHUNK_SIZE",
    "ChunkingError",
    "RetrievalChunk",
    "chunk_document",
    "chunk_documents",
    "chunk_page",
    "make_chunk_id",
    "normalize_chunk_text",
]
