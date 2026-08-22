"""Command-line ingestion utility for ParcelPilot PDF documents.

Usage:
    python scripts/ingest_documents.py
"""

from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.retrieval.chunking import (  # noqa: E402
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    chunk_documents,
)
from app.retrieval.embeddings import embed_documents, get_embedding_model_name  # noqa: E402
from app.retrieval.ingest import DEFAULT_DOCUMENTS_DIR, load_documents  # noqa: E402
from app.retrieval.vector_store import (  # noqa: E402
    DEFAULT_CHROMA_PERSIST_DIR,
    DEFAULT_COLLECTION_NAME,
    initialize_vector_store,
)


DOCUMENT_DIR_ENV = "PARCELPILOT_DOCUMENT_DIR"


class IngestionCliError(Exception):
    """Raised when document ingestion cannot proceed."""


def main() -> int:
    """Run the document ingestion pipeline."""

    _load_dotenv_if_available()
    args = _parse_args()
    errors: list[str] = []

    try:
        summary = ingest_documents(
            documents_dir=args.documents_dir,
            persist_dir=args.persist_dir,
            collection_name=args.collection_name,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )
    except Exception as exc:
        errors.append(str(exc))
        _print_summary(
            {
                "documents_processed": 0,
                "pages_processed": 0,
                "chunks_created": 0,
                "status_counts": {},
                "errors": errors,
            }
        )
        return 1

    summary["errors"] = errors
    _print_summary(summary)
    return 0


def ingest_documents(
    *,
    documents_dir: str | Path | None = None,
    persist_dir: str | Path | None = None,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> dict[str, Any]:
    """Load, chunk, embed, and persist ParcelPilot documents."""

    resolved_documents_dir = _resolve_documents_dir(documents_dir)
    _require_pdf_documents(resolved_documents_dir)

    documents = load_documents(resolved_documents_dir)
    if not documents:
        raise IngestionCliError(f"No PDF documents found in {resolved_documents_dir}.")

    chunks = chunk_documents(
        documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    if not chunks:
        raise IngestionCliError("No retrieval chunks were created from the supplied PDFs.")

    embeddings = embed_documents(chunk.text for chunk in chunks)
    vector_store = initialize_vector_store(
        persist_dir=persist_dir,
        collection_name=collection_name,
    )
    upserted_count = vector_store.upsert_chunks(chunks, embeddings=embeddings)

    return {
        "documents_processed": len(documents),
        "pages_processed": sum(len(document.pages) for document in documents),
        "chunks_created": len(chunks),
        "chunks_upserted": upserted_count,
        "status_counts": _status_counts(documents),
        "document_type_counts": _document_type_counts(documents),
        "documents_dir": str(resolved_documents_dir),
        "persist_dir": str(persist_dir or DEFAULT_CHROMA_PERSIST_DIR),
        "collection_name": collection_name,
        "embedding_model": get_embedding_model_name(),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest ParcelPilot PDF documents into the local Chroma vector store.",
    )
    parser.add_argument(
        "--documents-dir",
        default=os.getenv(DOCUMENT_DIR_ENV, str(DEFAULT_DOCUMENTS_DIR)),
        help=(
            "Directory containing ParcelPilot PDF documents. "
            f"Defaults to ${DOCUMENT_DIR_ENV} or {DEFAULT_DOCUMENTS_DIR}."
        ),
    )
    parser.add_argument(
        "--persist-dir",
        default=None,
        help="Chroma persistence directory. Defaults to CHROMA_PERSIST_DIR or data/vector_db.",
    )
    parser.add_argument(
        "--collection-name",
        default=DEFAULT_COLLECTION_NAME,
        help=f"Chroma collection name. Defaults to {DEFAULT_COLLECTION_NAME}.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Chunk size in characters. Defaults to {DEFAULT_CHUNK_SIZE}.",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help=f"Chunk overlap in characters. Defaults to {DEFAULT_CHUNK_OVERLAP}.",
    )
    return parser.parse_args()


def _resolve_documents_dir(documents_dir: str | Path | None) -> Path:
    configured_dir = documents_dir or os.getenv(DOCUMENT_DIR_ENV, "") or DEFAULT_DOCUMENTS_DIR
    return Path(configured_dir)


def _require_pdf_documents(documents_dir: Path) -> None:
    if not documents_dir.exists():
        raise IngestionCliError(f"Document directory does not exist: {documents_dir}")
    if not documents_dir.is_dir():
        raise IngestionCliError(f"Document path is not a directory: {documents_dir}")
    if not any(documents_dir.glob("*.pdf")):
        raise IngestionCliError(f"No PDF documents found in {documents_dir}.")


def _status_counts(documents: tuple[Any, ...]) -> dict[str, int]:
    counts = Counter(document.metadata.status.value for document in documents)
    return dict(sorted(counts.items()))


def _document_type_counts(documents: tuple[Any, ...]) -> dict[str, int]:
    counts = Counter(document.metadata.document_type.value for document in documents)
    return dict(sorted(counts.items()))


def _print_summary(summary: dict[str, Any]) -> None:
    print("ParcelPilot document ingestion summary")
    print("--------------------------------------")
    print(f"Documents processed: {summary.get('documents_processed', 0)}")
    print(f"Pages processed:     {summary.get('pages_processed', 0)}")
    print(f"Chunks created:      {summary.get('chunks_created', 0)}")
    if "chunks_upserted" in summary:
        print(f"Chunks upserted:     {summary['chunks_upserted']}")
    if "documents_dir" in summary:
        print(f"Documents dir:       {summary['documents_dir']}")
    if "persist_dir" in summary:
        print(f"Chroma persist dir:  {summary['persist_dir']}")
    if "collection_name" in summary:
        print(f"Collection:          {summary['collection_name']}")
    if "embedding_model" in summary:
        print(f"Embedding model:     {summary['embedding_model']}")

    print("Status counts:")
    for status, count in summary.get("status_counts", {}).items():
        print(f"  - {status}: {count}")

    document_type_counts = summary.get("document_type_counts", {})
    if document_type_counts:
        print("Document type counts:")
        for document_type, count in document_type_counts.items():
            print(f"  - {document_type}: {count}")

    errors = summary.get("errors", [])
    print("Errors:")
    if errors:
        for error in errors:
            print(f"  - {error}")
    else:
        print("  - none")


def _load_dotenv_if_available() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return

    load_dotenv()


if __name__ == "__main__":
    raise SystemExit(main())
