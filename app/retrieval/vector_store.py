"""Persistent ChromaDB vector store for ParcelPilot retrieval chunks."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

from app.retrieval.chunking import RetrievalChunk
from app.retrieval.embeddings import embed_documents


CHROMA_PERSIST_DIR_ENV = "CHROMA_PERSIST_DIR"
DEFAULT_CHROMA_PERSIST_DIR = Path("data/vector_db")
DEFAULT_COLLECTION_NAME = "parcelpilot_documents"
DEFAULT_TOP_K = 5
MAX_TOP_K = 50
ALLOWED_FILTER_FIELDS: frozenset[str] = frozenset(
    {
        "document_type",
        "status",
        "account_id",
        "customer_name",
        "document_name",
        "authority_category",
        "is_current",
    }
)


class VectorStoreError(Exception):
    """Base class for vector-store errors."""


class VectorStoreDependencyError(VectorStoreError):
    """Raised when ChromaDB is unavailable."""


class InvalidVectorStoreInputError(VectorStoreError):
    """Raised when chunks, embeddings, filters, or query inputs are invalid."""


@dataclass(frozen=True, slots=True)
class VectorSearchResult:
    """One semantic search hit returned from ChromaDB."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]
    distance: float | None

    @property
    def score(self) -> float | None:
        """Return a cosine-like similarity score when distance is available."""

        if self.distance is None:
            return None
        return 1.0 - self.distance


class ParcelPilotVectorStore:
    """Safe ChromaDB wrapper for document chunks.

    The store owns persistence and semantic lookup only. It does not decide
    source authority or whether one document overrides another.
    """

    def __init__(
        self,
        *,
        persist_dir: str | Path | None = None,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ) -> None:
        self.persist_dir = Path(persist_dir) if persist_dir is not None else _default_persist_dir()
        self.collection_name = collection_name
        self._chromadb = _import_chromadb()
        self._client = self._chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_chunks(
        self,
        chunks: Iterable[RetrievalChunk],
        *,
        embeddings: Sequence[Sequence[float]] | None = None,
        batch_size: int = 128,
    ) -> int:
        """Add or update chunks using deterministic chunk IDs."""

        chunk_list = _validate_chunks(chunks)
        embedding_list = _resolve_embeddings(chunk_list, embeddings)
        _validate_embedding_count(chunk_list, embedding_list)
        _validate_batch_size(batch_size)

        for start in range(0, len(chunk_list), batch_size):
            batch_chunks = chunk_list[start : start + batch_size]
            batch_embeddings = embedding_list[start : start + batch_size]
            self._collection.upsert(
                ids=[chunk.chunk_id for chunk in batch_chunks],
                documents=[chunk.text for chunk in batch_chunks],
                embeddings=[list(embedding) for embedding in batch_embeddings],
                metadatas=[_sanitize_metadata(chunk.metadata) for chunk in batch_chunks],
            )

        return len(chunk_list)

    def search(
        self,
        query_embedding: Sequence[float],
        *,
        top_k: int = DEFAULT_TOP_K,
        filters: Mapping[str, Any] | None = None,
    ) -> tuple[VectorSearchResult, ...]:
        """Run a semantic vector query with optional safe metadata filters."""

        normalized_top_k = _validate_top_k(top_k)
        normalized_query_embedding = _validate_query_embedding(query_embedding)
        where_filter = _build_where_filter(filters)

        result = self._collection.query(
            query_embeddings=[normalized_query_embedding],
            n_results=normalized_top_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )
        return _parse_search_results(result)

    def reset_collection(self, *, confirm: bool = False) -> None:
        """Delete and recreate the collection for explicit development use."""

        if not confirm:
            raise InvalidVectorStoreInputError(
                "reset_collection requires confirm=True to avoid accidental deletion."
            )

        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )


def initialize_vector_store(
    *,
    persist_dir: str | Path | None = None,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> ParcelPilotVectorStore:
    """Initialize or open the persistent Chroma collection."""

    return ParcelPilotVectorStore(
        persist_dir=persist_dir,
        collection_name=collection_name,
    )


def upsert_chunks(
    chunks: Iterable[RetrievalChunk],
    *,
    embeddings: Sequence[Sequence[float]] | None = None,
    persist_dir: str | Path | None = None,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> int:
    """Convenience wrapper to upsert chunks into the default vector store."""

    store = initialize_vector_store(persist_dir=persist_dir, collection_name=collection_name)
    return store.upsert_chunks(chunks, embeddings=embeddings)


def search(
    query_embedding: Sequence[float],
    *,
    top_k: int = DEFAULT_TOP_K,
    filters: Mapping[str, Any] | None = None,
    persist_dir: str | Path | None = None,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> tuple[VectorSearchResult, ...]:
    """Convenience wrapper to search the default vector store."""

    store = initialize_vector_store(persist_dir=persist_dir, collection_name=collection_name)
    return store.search(query_embedding, top_k=top_k, filters=filters)


def reset_collection(
    *,
    confirm: bool = False,
    persist_dir: str | Path | None = None,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> None:
    """Reset the collection only when explicitly confirmed for development."""

    store = initialize_vector_store(persist_dir=persist_dir, collection_name=collection_name)
    store.reset_collection(confirm=confirm)


def _default_persist_dir() -> Path:
    configured_dir = os.getenv(CHROMA_PERSIST_DIR_ENV, "").strip()
    return Path(configured_dir) if configured_dir else DEFAULT_CHROMA_PERSIST_DIR


def _import_chromadb() -> Any:
    try:
        import chromadb
    except ImportError as exc:
        raise VectorStoreDependencyError("chromadb is required for vector storage.") from exc

    return chromadb


def _validate_chunks(chunks: Iterable[RetrievalChunk]) -> list[RetrievalChunk]:
    chunk_list = list(chunks)
    if not chunk_list:
        raise InvalidVectorStoreInputError("At least one chunk is required for upsert.")

    seen_ids: set[str] = set()
    for chunk in chunk_list:
        if not chunk.chunk_id.strip():
            raise InvalidVectorStoreInputError("Chunk IDs must not be empty.")
        if not chunk.text.strip():
            raise InvalidVectorStoreInputError(f"Chunk {chunk.chunk_id} has empty text.")
        if chunk.chunk_id in seen_ids:
            raise InvalidVectorStoreInputError(
                f"Duplicate chunk ID in upsert payload: {chunk.chunk_id}"
            )
        seen_ids.add(chunk.chunk_id)

    return chunk_list


def _resolve_embeddings(
    chunks: Sequence[RetrievalChunk],
    embeddings: Sequence[Sequence[float]] | None,
) -> list[list[float]]:
    if embeddings is None:
        return embed_documents(chunk.text for chunk in chunks)

    return [list(embedding) for embedding in embeddings]


def _validate_embedding_count(
    chunks: Sequence[RetrievalChunk],
    embeddings: Sequence[Sequence[float]],
) -> None:
    if len(chunks) != len(embeddings):
        raise InvalidVectorStoreInputError(
            f"Expected {len(chunks)} embeddings for {len(chunks)} chunks, got {len(embeddings)}."
        )

    for index, embedding in enumerate(embeddings, start=1):
        if not embedding:
            raise InvalidVectorStoreInputError(f"Embedding at position {index} is empty.")
        if not all(isinstance(value, int | float) for value in embedding):
            raise InvalidVectorStoreInputError(
                f"Embedding at position {index} contains non-numeric values."
            )


def _validate_batch_size(batch_size: int) -> None:
    if not isinstance(batch_size, int) or batch_size < 1:
        raise InvalidVectorStoreInputError("batch_size must be a positive integer.")


def _validate_top_k(top_k: int) -> int:
    if not isinstance(top_k, int):
        raise InvalidVectorStoreInputError("top_k must be an integer.")
    if top_k < 1:
        raise InvalidVectorStoreInputError("top_k must be at least 1.")
    if top_k > MAX_TOP_K:
        raise InvalidVectorStoreInputError(f"top_k cannot exceed {MAX_TOP_K}.")
    return top_k


def _validate_query_embedding(query_embedding: Sequence[float]) -> list[float]:
    embedding = list(query_embedding)
    if not embedding:
        raise InvalidVectorStoreInputError("query_embedding must not be empty.")
    if not all(isinstance(value, int | float) for value in embedding):
        raise InvalidVectorStoreInputError("query_embedding must contain only numbers.")
    return [float(value) for value in embedding]


def _build_where_filter(filters: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not filters:
        return None

    clauses: list[dict[str, Any]] = []
    for field_name, value in filters.items():
        if field_name not in ALLOWED_FILTER_FIELDS:
            raise InvalidVectorStoreInputError(f"Unsupported metadata filter: {field_name}")
        if value is None:
            continue

        if isinstance(value, str | bool | int | float):
            clauses.append({field_name: value})
        elif isinstance(value, Sequence) and not isinstance(value, bytes | bytearray):
            values = [item for item in value if item is not None]
            if not values:
                continue
            if not all(isinstance(item, str | bool | int | float) for item in values):
                raise InvalidVectorStoreInputError(
                    f"Metadata filter {field_name} contains unsupported values."
                )
            clauses.append({field_name: {"$in": values}})
        else:
            raise InvalidVectorStoreInputError(
                f"Metadata filter {field_name} has unsupported value type."
            )

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _sanitize_metadata(metadata: Mapping[str, Any]) -> dict[str, str | int | float | bool]:
    sanitized: dict[str, str | int | float | bool] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, str | int | float | bool):
            sanitized[key] = value
        else:
            sanitized[key] = str(value)
    return sanitized


def _parse_search_results(result: Mapping[str, Any]) -> tuple[VectorSearchResult, ...]:
    ids = _first_query_result(result.get("ids"))
    documents = _first_query_result(result.get("documents"))
    metadatas = _first_query_result(result.get("metadatas"))
    distances = _first_query_result(result.get("distances"))

    search_results: list[VectorSearchResult] = []
    for index, chunk_id in enumerate(ids):
        search_results.append(
            VectorSearchResult(
                chunk_id=chunk_id,
                text=_get_at(documents, index, default=""),
                metadata=dict(_get_at(metadatas, index, default={}) or {}),
                distance=_get_at(distances, index, default=None),
            )
        )
    return tuple(search_results)


def _first_query_result(value: Any) -> list[Any]:
    if not value:
        return []
    first = value[0]
    return list(first) if first is not None else []


def _get_at(values: Sequence[Any], index: int, *, default: Any) -> Any:
    return values[index] if index < len(values) else default


__all__ = [
    "ALLOWED_FILTER_FIELDS",
    "CHROMA_PERSIST_DIR_ENV",
    "DEFAULT_CHROMA_PERSIST_DIR",
    "DEFAULT_COLLECTION_NAME",
    "DEFAULT_TOP_K",
    "InvalidVectorStoreInputError",
    "MAX_TOP_K",
    "ParcelPilotVectorStore",
    "VectorSearchResult",
    "VectorStoreDependencyError",
    "VectorStoreError",
    "initialize_vector_store",
    "reset_collection",
    "search",
    "upsert_chunks",
]
