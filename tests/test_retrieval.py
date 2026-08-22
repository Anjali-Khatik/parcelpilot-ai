from __future__ import annotations

from datetime import date
from types import SimpleNamespace
from typing import Any

import pytest

from app.data.access_control import AccessDeniedError
from app.retrieval import embeddings
from app.retrieval.chunking import RetrievalChunk, chunk_page
from app.retrieval.ingest import (
    DocumentMetadata,
    DocumentStatus,
    DocumentType,
    LoadedDocumentPage,
    load_document,
)
from app.retrieval.reranker import RerankContext, rerank_results
from app.retrieval.vector_store import (
    ParcelPilotVectorStore,
    VectorSearchResult,
)
from app.security.authentication import authenticate_demo_user
from app.tools import document_search
from app.tools.document_search import DocumentSearchInput, search_documents


class _FakePdfPage:
    def __init__(self, text: str) -> None:
        self._text = text

    def extract_text(self) -> str:
        return self._text


class _FakePdfReader:
    pages: list[_FakePdfPage] = []

    def __init__(self, _path: str) -> None:
        self.pages = list(type(self).pages)


class _FakeEncoded:
    def __init__(self, values: list[list[float]]) -> None:
        self._values = values

    def astype(self, _dtype: str) -> _FakeEncoded:
        return self

    def tolist(self) -> list[list[float]]:
        return self._values


class _FakeEmbeddingModel:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def encode(self, texts: list[str], **kwargs: Any) -> _FakeEncoded:
        self.calls.append({"texts": texts, **kwargs})
        return _FakeEncoded([[float(index), 1.0] for index, _ in enumerate(texts, start=1)])


class _FakeChromaCollection:
    def __init__(self) -> None:
        self.records: dict[str, dict[str, Any]] = {}

    def upsert(
        self,
        *,
        ids: list[str],
        documents: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, Any]],
    ) -> None:
        for chunk_id, document, embedding, metadata in zip(
            ids, documents, embeddings, metadatas
        ):
            self.records[chunk_id] = {
                "document": document,
                "embedding": embedding,
                "metadata": metadata,
            }

    def query(
        self,
        *,
        query_embeddings: list[list[float]],
        n_results: int,
        where: dict[str, Any] | None,
        include: list[str],
    ) -> dict[str, Any]:
        del query_embeddings, include
        matching = [
            (chunk_id, record)
            for chunk_id, record in self.records.items()
            if _metadata_matches(record["metadata"], where)
        ][:n_results]
        return {
            "ids": [[chunk_id for chunk_id, _record in matching]],
            "documents": [[record["document"] for _chunk_id, record in matching]],
            "metadatas": [[record["metadata"] for _chunk_id, record in matching]],
            "distances": [[0.05 * index for index, _ in enumerate(matching)]],
        }


class _FakeChromaClient:
    def __init__(self, path: str) -> None:
        self.path = path
        self.collections: dict[str, _FakeChromaCollection] = {}

    def get_or_create_collection(
        self,
        *,
        name: str,
        metadata: dict[str, Any],
    ) -> _FakeChromaCollection:
        del metadata
        return self.collections.setdefault(name, _FakeChromaCollection())

    def delete_collection(self, name: str) -> None:
        self.collections.pop(name, None)


class _FakeDocumentStore:
    def __init__(self, results: tuple[VectorSearchResult, ...]) -> None:
        self.results = results
        self.search_calls: list[dict[str, Any]] = []

    def search(
        self,
        query_embedding: list[float],
        *,
        top_k: int,
        filters: dict[str, Any] | None,
    ) -> tuple[VectorSearchResult, ...]:
        self.search_calls.append(
            {"query_embedding": query_embedding, "top_k": top_k, "filters": filters}
        )
        return self.results


def test_pdf_normalization_metadata_and_status(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    _FakePdfReader.pages = [
            _FakePdfPage(
                "ParcelPilot Support Policy\n"
                "Status: CURRENT\n"
                "Version v3\n"
                "Effective: 01 August 2026\n"
                "Cancellation guidance applies."
            )
    ]
    monkeypatch.setitem(
        __import__("sys").modules,
        "pypdf",
        SimpleNamespace(PdfReader=_FakePdfReader),
    )
    pdf_path = tmp_path / "01_Support_Policy_v3_CURRENT.pdf"
    pdf_path.write_bytes(b"%PDF synthetic")

    document = load_document(pdf_path)

    assert document.metadata.document_name == "01_Support_Policy_v3_CURRENT.pdf"
    assert document.metadata.document_type is DocumentType.POLICY
    assert document.metadata.status is DocumentStatus.CURRENT
    assert document.metadata.is_current is True
    assert document.metadata.version == "v3"
    assert document.metadata.effective_date == date(2026, 8, 1)
    assert document.pages[0].page_number == 1
    assert document.pages[0].metadata == document.metadata


def test_deprecated_and_customer_agreement_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    monkeypatch.setitem(
        __import__("sys").modules,
        "pypdf",
        SimpleNamespace(PdfReader=_FakePdfReader),
    )

    _FakePdfReader.pages = [_FakePdfPage("ParcelPilot Support Policy\nStatus: DEPRECATED")]
    deprecated_path = tmp_path / "02_Support_Policy_v2_DEPRECATED.pdf"
    deprecated_path.write_bytes(b"%PDF synthetic")
    deprecated = load_document(deprecated_path)

    _FakePdfReader.pages = [
        _FakePdfPage(
            "Northstar Logistics Enterprise Agreement\n"
            "Status: CURRENT\n"
            "Customer: Northstar Logistics   Plan: Enterprise"
        )
    ]
    agreement_path = tmp_path / "05_Northstar_Logistics_Enterprise_Agreement.pdf"
    agreement_path.write_bytes(b"%PDF synthetic")
    agreement = load_document(agreement_path)

    assert deprecated.metadata.status is DocumentStatus.DEPRECATED
    assert deprecated.metadata.is_current is False
    assert deprecated.metadata.authority_category == "deprecated_policy"
    assert agreement.metadata.document_type is DocumentType.CUSTOMER_AGREEMENT
    assert agreement.metadata.account_id == "ACCT-001"
    assert agreement.metadata.customer_name == "Northstar Logistics"
    assert agreement.metadata.authority_category == "customer_agreement"


def test_chunk_metadata_preservation_and_deterministic_ids() -> None:
    metadata = DocumentMetadata(
        document_name="03_Cancellation_and_Service_Credit_SOP_v4.pdf",
        source_path="data/documents/03_Cancellation_and_Service_Credit_SOP_v4.pdf",
        document_type=DocumentType.SOP,
        version="v4",
        status=DocumentStatus.CURRENT,
        authority_category="current_sop",
        is_current=True,
    )
    page = LoadedDocumentPage(
        text=(
            "Cancellation SOP:\n"
            "This heading must remain attached to the following cancellation process. "
            "Customers can request cancellation review with supporting evidence. "
            "Operations should inspect carrier fault and customer fault fields before "
            "recommending a service credit or escalation."
        ),
        page_number=3,
        metadata=metadata,
    )

    first = chunk_page(page, chunk_size=220, chunk_overlap=40)
    second = chunk_page(page, chunk_size=220, chunk_overlap=40)

    assert first
    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]
    assert first[0].metadata["document_type"] == "sop"
    assert first[0].metadata["status"] == "current"
    assert first[0].metadata["page_number"] == 3
    assert first[0].metadata["authority_category"] == "current_sop"
    assert first[0].text.startswith("Cancellation SOP: This heading")


def test_embeddings_interface_uses_lazy_singleton_model(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_model = _FakeEmbeddingModel()
    monkeypatch.setattr(embeddings, "_MODEL", fake_model)
    monkeypatch.setattr(embeddings, "_MODEL_NAME", "fake-model")

    document_vectors = embeddings.embed_documents([" first document ", "second document"])
    query_vector = embeddings.embed_query(" parcelpilot query ")

    assert document_vectors == [[1.0, 1.0], [2.0, 1.0]]
    assert query_vector == [1.0, 1.0]
    assert fake_model.calls[0]["texts"] == ["first document", "second document"]
    assert fake_model.calls[0]["normalize_embeddings"] is True
    assert fake_model.calls[0]["show_progress_bar"] is False
    with pytest.raises(embeddings.EmptyEmbeddingInputError):
        embeddings.embed_documents([])


def test_vector_store_insertion_search_and_metadata_filtering(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    fake_client = _FakeChromaClient(path=str(tmp_path))
    fake_chromadb = SimpleNamespace(PersistentClient=lambda path: fake_client)
    monkeypatch.setitem(__import__("sys").modules, "chromadb", fake_chromadb)

    chunks = (
        _chunk("policy-current", "Current cancellation policy", document_type="policy", status="current"),
        _chunk(
            "agreement-acct-001",
            "Northstar agreement",
            document_type="customer_agreement",
            status="current",
            account_id="ACCT-001",
        ),
        _chunk(
            "agreement-acct-002",
            "LumenWorks agreement",
            document_type="customer_agreement",
            status="current",
            account_id="ACCT-002",
        ),
    )
    store = ParcelPilotVectorStore(persist_dir=tmp_path, collection_name="test_collection")

    assert store.upsert_chunks(chunks, embeddings=[[1.0, 0.0], [0.9, 0.1], [0.1, 0.9]]) == 3
    search_results = store.search([1.0, 0.0], top_k=10, filters={"document_type": "policy"})
    account_results = store.search(
        [1.0, 0.0],
        top_k=10,
        filters={"document_type": "customer_agreement", "account_id": "ACCT-001"},
    )

    assert [result.chunk_id for result in search_results] == ["policy-current"]
    assert [result.chunk_id for result in account_results] == ["agreement-acct-001"]
    assert account_results[0].metadata["account_id"] == "ACCT-001"


def test_reranking_prefers_current_and_matching_customer_metadata() -> None:
    results = (
        VectorSearchResult(
            chunk_id="deprecated-policy",
            text="Cancellation fee guidance for ACCT-001.",
            metadata={"document_type": "policy", "status": "deprecated"},
            distance=0.05,
        ),
        VectorSearchResult(
            chunk_id="current-policy",
            text="Cancellation fee guidance for ACCT-001.",
            metadata={"document_type": "policy", "status": "current"},
            distance=0.05,
        ),
        VectorSearchResult(
            chunk_id="matching-agreement",
            text="Northstar cancellation guidance for ACCT-001.",
            metadata={
                "document_type": "customer_agreement",
                "status": "current",
                "account_id": "ACCT-001",
                "customer_name": "Northstar Logistics",
            },
            distance=0.05,
        ),
        VectorSearchResult(
            chunk_id="other-agreement",
            text="Other customer cancellation guidance for ACCT-002.",
            metadata={
                "document_type": "customer_agreement",
                "status": "current",
                "account_id": "ACCT-002",
            },
            distance=0.05,
        ),
    )

    policy_order = rerank_results("cancellation fee", results[:2], limit=2)
    agreement_order = rerank_results(
        "Northstar cancellation ACCT-001",
        results[2:],
        context=RerankContext(account_id="ACCT-001", customer_name="Northstar Logistics"),
        limit=2,
    )

    assert policy_order[0].chunk_id == "current-policy"
    assert policy_order[0].score_components.status > policy_order[1].score_components.status
    assert agreement_order[0].chunk_id == "matching-agreement"
    assert agreement_order[0].score_components.metadata > agreement_order[1].score_components.metadata


def test_document_search_isolates_customer_agreements(monkeypatch: pytest.MonkeyPatch) -> None:
    customer = authenticate_demo_user("customer_northstar")
    store = _FakeDocumentStore(
        (
            VectorSearchResult(
                chunk_id="northstar-agreement",
                text="Northstar cancellation terms apply to ACCT-001.",
                metadata={
                    "document_type": "customer_agreement",
                    "status": "current",
                    "account_id": "ACCT-001",
                    "document_name": "Northstar Agreement",
                },
                distance=0.1,
            ),
            VectorSearchResult(
                chunk_id="lumen-agreement",
                text="LumenWorks cancellation terms apply to ACCT-002.",
                metadata={
                    "document_type": "customer_agreement",
                    "status": "current",
                    "account_id": "ACCT-002",
                    "document_name": "LumenWorks Agreement",
                },
                distance=0.1,
            ),
        )
    )
    monkeypatch.setattr(document_search, "embed_query", lambda _query: [1.0, 0.0])
    monkeypatch.setattr(document_search, "initialize_vector_store", lambda **_kwargs: store)

    result = search_documents(
        DocumentSearchInput(
            query="cancellation terms",
            user_context=customer,
            document_type="customer_agreement",
            top_k=5,
        )
    )

    assert [item.source_id for item in result.evidence_items] == ["northstar-agreement"]
    assert result.filters_applied["account_id"] == "ACCT-001"
    assert store.search_calls[0]["filters"] == {
        "document_type": "customer_agreement",
        "status": "current",
        "account_id": "ACCT-001",
    }
    with pytest.raises(AccessDeniedError):
        search_documents(
            DocumentSearchInput(
                query="lumen agreement",
                user_context=customer,
                account_id="ACCT-002",
                document_type="customer_agreement",
            )
        )


def test_document_search_excludes_deprecated_by_default_and_includes_when_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    support_user = authenticate_demo_user("support_agent")
    store = _FakeDocumentStore(
        (
            VectorSearchResult(
                chunk_id="current-policy",
                text="Cancellation fee applies in current policy.",
                metadata={
                    "document_type": "policy",
                    "status": "current",
                    "document_name": "Current Policy",
                },
                distance=0.1,
            ),
            VectorSearchResult(
                chunk_id="deprecated-policy",
                text="No cancellation fee in deprecated policy.",
                metadata={
                    "document_type": "policy",
                    "status": "deprecated",
                    "document_name": "Deprecated Policy",
                },
                distance=0.1,
            ),
        )
    )
    monkeypatch.setattr(document_search, "embed_query", lambda _query: [1.0, 0.0])
    monkeypatch.setattr(document_search, "initialize_vector_store", lambda **_kwargs: store)

    default_result = search_documents(
        DocumentSearchInput(
            query="cancellation fee conflict",
            user_context=support_user,
            document_type="policy",
            include_deprecated=False,
            top_k=5,
        )
    )
    explicit_result = search_documents(
        DocumentSearchInput(
            query="cancellation fee conflict",
            user_context=support_user,
            document_type="policy",
            include_deprecated=True,
            top_k=5,
        )
    )

    assert [item.source_id for item in default_result.evidence_items] == ["current-policy"]
    assert {item.source_id for item in explicit_result.evidence_items} == {
        "current-policy",
        "deprecated-policy",
    }
    assert store.search_calls[0]["filters"] == {"document_type": "policy", "status": "current"}
    assert store.search_calls[1]["filters"] == {"document_type": "policy"}


def _chunk(
    chunk_id: str,
    text: str,
    *,
    document_type: str,
    status: str,
    account_id: str | None = None,
) -> RetrievalChunk:
    metadata: dict[str, Any] = {
        "document_name": f"{chunk_id}.pdf",
        "source_path": f"data/documents/{chunk_id}.pdf",
        "document_type": document_type,
        "status": status,
        "authority_category": "customer_agreement"
        if document_type == "customer_agreement"
        else "current_policy",
        "page_number": 1,
    }
    if account_id:
        metadata["account_id"] = account_id
    return RetrievalChunk(chunk_id=chunk_id, text=text, metadata=metadata)


def _metadata_matches(metadata: dict[str, Any], where: dict[str, Any] | None) -> bool:
    if not where:
        return True
    if "$and" in where:
        return all(_metadata_matches(metadata, clause) for clause in where["$and"])
    for key, expected in where.items():
        actual = metadata.get(key)
        if isinstance(expected, dict) and "$in" in expected:
            if actual not in expected["$in"]:
                return False
        elif actual != expected:
            return False
    return True
