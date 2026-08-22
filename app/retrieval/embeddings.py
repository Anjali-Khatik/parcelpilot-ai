"""Local sentence-transformer embedding helpers.

This module intentionally stays independent of any vector store. It owns only
model loading, input validation, and normalized embedding generation.
"""

from __future__ import annotations

import os
from threading import Lock
from typing import Any, Iterable


EMBEDDING_MODEL_ENV = "EMBEDDING_MODEL"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_DEVICE = "cpu"

_MODEL: Any | None = None
_MODEL_NAME: str | None = None
_MODEL_LOCK = Lock()


class EmbeddingError(Exception):
    """Raised when embeddings cannot be generated safely."""


class EmptyEmbeddingInputError(EmbeddingError):
    """Raised when embedding input is empty or blank."""


class EmbeddingDependencyError(EmbeddingError):
    """Raised when sentence-transformers is not available."""


def embed_documents(texts: Iterable[str]) -> list[list[float]]:
    """Embed one or more non-empty document texts with normalized vectors."""

    normalized_texts = _validate_document_texts(texts)
    return _encode(normalized_texts)


def embed_query(text: str) -> list[float]:
    """Embed one non-empty query string with a normalized vector."""

    normalized_text = _validate_query_text(text)
    return _encode([normalized_text])[0]


def get_embedding_model_name() -> str:
    """Return the configured sentence-transformer model name."""

    configured_name = os.getenv(EMBEDDING_MODEL_ENV, "").strip()
    return configured_name or DEFAULT_EMBEDDING_MODEL


def _get_model() -> Any:
    global _MODEL, _MODEL_NAME

    if _MODEL is not None:
        return _MODEL

    with _MODEL_LOCK:
        if _MODEL is not None:
            return _MODEL

        model_name = get_embedding_model_name()
        try:
            from sentence_transformers import SentenceTransformer
        except ModuleNotFoundError as exc:
            if exc.name == "torchvision":
                raise EmbeddingDependencyError(
                    "torchvision is required by the installed sentence-transformers/"
                    "transformers stack in this environment. Install project "
                    "dependencies with `python -m pip install -r requirements.txt`."
                ) from exc
            raise EmbeddingDependencyError(
                "sentence-transformers is required for local embeddings. Install "
                "project dependencies with `python -m pip install -r requirements.txt`."
            ) from exc
        except ImportError as exc:
            raise EmbeddingDependencyError(
                "sentence-transformers is required for local embeddings. Install "
                "project dependencies with `python -m pip install -r requirements.txt`."
            ) from exc

        _MODEL = SentenceTransformer(model_name, device=DEFAULT_EMBEDDING_DEVICE)
        _MODEL_NAME = model_name
        return _MODEL


def _encode(texts: list[str]) -> list[list[float]]:
    model = _get_model()
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return embeddings.astype("float32").tolist()


def _validate_document_texts(texts: Iterable[str]) -> list[str]:
    if isinstance(texts, str):
        raise EmptyEmbeddingInputError(
            "embed_documents expects an iterable of non-empty strings."
        )

    normalized_texts = [_validate_query_text(text) for text in texts]
    if not normalized_texts:
        raise EmptyEmbeddingInputError("At least one document text is required.")
    return normalized_texts


def _validate_query_text(text: str) -> str:
    if not isinstance(text, str):
        raise EmptyEmbeddingInputError("Embedding text must be a string.")

    normalized_text = text.strip()
    if not normalized_text:
        raise EmptyEmbeddingInputError("Embedding text must not be empty.")
    return normalized_text


__all__ = [
    "DEFAULT_EMBEDDING_DEVICE",
    "DEFAULT_EMBEDDING_MODEL",
    "EMBEDDING_MODEL_ENV",
    "EmbeddingDependencyError",
    "EmbeddingError",
    "EmptyEmbeddingInputError",
    "embed_documents",
    "embed_query",
    "get_embedding_model_name",
]
