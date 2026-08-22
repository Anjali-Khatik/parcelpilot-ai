from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pytest

from app.data.access_control import ACCESS_DENIED_MESSAGE
from app.retrieval.vector_store import VectorSearchResult
from app.security.authentication import UserContext, authenticate_demo_user
from app.tools import document_search
from app.tools.action_tools import (
    ActionKind,
    ActionToolStatus,
    VerifiedActionConfirmation,
    execute_escalation_tool,
    prepare_escalation_tool,
)
from app.tools.calculations import (
    calculate_elapsed_since,
    calculate_pickup_delay,
    calculate_sla_status,
)
from app.tools.data_query import (
    DataQueryStatus,
    list_account_orders,
    lookup_order,
    search_orders_by_status,
)
from app.tools.document_search import DocumentSearchInput, search_documents


OWN_ACCOUNT_ID = "ACCT-001"
OTHER_ACCOUNT_ID = "ACCT-002"
OWN_ORDER_ID = "ORD-OWN-001"
OTHER_ORDER_ID = "ORD-OTHER-001"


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


class _FakeFrame:
    def __init__(self, records: list[dict[str, Any]]) -> None:
        self._records = records
        self.empty = not records

    def to_dict(self, orient: str) -> list[dict[str, Any]]:
        assert orient == "records"
        return self._records


class _FakeDatabase:
    def __init__(
        self,
        *,
        orders: dict[str, dict[str, Any]],
        accounts: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.orders = orders
        self.accounts = accounts or {
            OWN_ACCOUNT_ID: {"account_id": OWN_ACCOUNT_ID, "account_name": "Northstar"},
            OTHER_ACCOUNT_ID: {"account_id": OTHER_ACCOUNT_ID, "account_name": "LumenWorks"},
        }
        self.method_calls: list[str] = []
        self.raw_sql_attempted = False

    def execute(self, *_args: Any, **_kwargs: Any) -> None:
        self.raw_sql_attempted = True
        raise AssertionError("data_query tools must not execute arbitrary SQL.")

    def get_account(self, account_id: str) -> dict[str, Any] | None:
        self.method_calls.append("get_account")
        return self.accounts.get(account_id)

    def get_order(self, order_id: str) -> dict[str, Any] | None:
        self.method_calls.append("get_order")
        return self.orders.get(order_id)

    def get_orders_for_account(
        self,
        account_id: str,
        *,
        status: str | tuple[str, ...] | None = None,
        limit: int = 25,
    ) -> _FakeFrame:
        self.method_calls.append("get_orders_for_account")
        return self.find_orders(account_id=account_id, status=status, limit=limit)

    def find_orders(
        self,
        *,
        account_id: str | None = None,
        status: str | tuple[str, ...] | None = None,
        limit: int = 25,
    ) -> _FakeFrame:
        self.method_calls.append("find_orders")
        records = [
            record
            for record in self.orders.values()
            if (account_id is None or record["account_id"] == account_id)
            and _status_matches(record, status)
        ][:limit]
        return _FakeFrame(records)


class _SnapshotDatabase:
    def __init__(self, snapshot_time: datetime) -> None:
        self.snapshot_time = snapshot_time

    def get_snapshot_time(self) -> datetime:
        return self.snapshot_time


@pytest.fixture
def customer_user() -> UserContext:
    return authenticate_demo_user("customer_northstar")


@pytest.fixture
def support_user() -> UserContext:
    return authenticate_demo_user("support_agent")


def test_document_search_returns_evidence_metadata_and_not_final_answer(
    monkeypatch: pytest.MonkeyPatch,
    support_user: UserContext,
) -> None:
    store = _FakeDocumentStore(
        (
            VectorSearchResult(
                chunk_id="policy-current",
                text="Current cancellation policy says escalation may be appropriate.",
                metadata={
                    "document_name": "Current Support Policy",
                    "document_type": "policy",
                    "status": "current",
                    "authority_category": "current_policy",
                    "page_number": 2,
                },
                distance=0.1,
            ),
        )
    )
    monkeypatch.setattr(document_search, "embed_query", lambda _query: [1.0, 0.0])
    monkeypatch.setattr(document_search, "initialize_vector_store", lambda **_kwargs: store)

    result = search_documents(
        DocumentSearchInput(
            query="Can this cancellation be escalated?",
            user_context=support_user,
            document_type="policy",
            top_k=3,
        )
    )

    assert result.query == "Can this cancellation be escalated?"
    assert len(result.evidence_items) == 1
    assert result.evidence_items[0].source_id == "policy-current"
    assert result.evidence_items[0].metadata["document_name"] == "Current Support Policy"
    assert result.evidence_items[0].metadata["page_number"] == 2
    assert result.filters_applied == {"include_deprecated": False, "document_type": "policy"}
    assert not hasattr(result, "answer")
    assert "escalated" not in result.__dataclass_fields__


def test_document_search_respects_account_filters_and_hides_unauthorized_agreement(
    monkeypatch: pytest.MonkeyPatch,
    customer_user: UserContext,
) -> None:
    store = _FakeDocumentStore(
        (
            VectorSearchResult(
                chunk_id="northstar-agreement",
                text="Northstar agreement cancellation clause.",
                metadata={
                    "document_name": "Northstar Agreement",
                    "document_type": "customer_agreement",
                    "status": "current",
                    "authority_category": "customer_agreement",
                    "account_id": OWN_ACCOUNT_ID,
                },
                distance=0.1,
            ),
            VectorSearchResult(
                chunk_id="lumen-agreement",
                text="LumenWorks agreement cancellation clause.",
                metadata={
                    "document_name": "LumenWorks Agreement",
                    "document_type": "customer_agreement",
                    "status": "current",
                    "authority_category": "customer_agreement",
                    "account_id": OTHER_ACCOUNT_ID,
                },
                distance=0.01,
            ),
        )
    )
    monkeypatch.setattr(document_search, "embed_query", lambda _query: [1.0, 0.0])
    monkeypatch.setattr(document_search, "initialize_vector_store", lambda **_kwargs: store)

    result = search_documents(
        DocumentSearchInput(
            query="agreement cancellation",
            user_context=customer_user,
            document_type="customer_agreement",
            top_k=5,
        )
    )

    assert [item.source_id for item in result.evidence_items] == ["northstar-agreement"]
    assert result.filters_applied["account_id"] == OWN_ACCOUNT_ID
    assert store.search_calls[0]["filters"] == {
        "document_type": "customer_agreement",
        "status": "current",
        "account_id": OWN_ACCOUNT_ID,
    }


def test_data_query_uses_safe_domain_methods_and_enforces_authorization(
    customer_user: UserContext,
) -> None:
    database = _FakeDatabase(
        orders={
            OWN_ORDER_ID: _order(OWN_ORDER_ID, OWN_ACCOUNT_ID, status="open"),
            OTHER_ORDER_ID: _order(OTHER_ORDER_ID, OTHER_ACCOUNT_ID, status="open"),
        }
    )

    own_result = lookup_order(database, customer_user, OWN_ORDER_ID)  # type: ignore[arg-type]
    denied_result = lookup_order(database, customer_user, OTHER_ORDER_ID)  # type: ignore[arg-type]
    listed_result = list_account_orders(database, customer_user)  # type: ignore[arg-type]
    searched_result = search_orders_by_status(database, customer_user, "open")  # type: ignore[arg-type]

    assert own_result.status is DataQueryStatus.OK
    assert own_result.records[0].record_id == OWN_ORDER_ID
    assert denied_result.status is DataQueryStatus.ACCESS_DENIED
    assert denied_result.message == ACCESS_DENIED_MESSAGE
    assert denied_result.records == ()
    assert [record.record_id for record in listed_result.records] == [OWN_ORDER_ID]
    assert [record.record_id for record in searched_result.records] == [OWN_ORDER_ID]
    assert database.raw_sql_attempted is False
    assert "get_order" in database.method_calls
    assert "find_orders" in database.method_calls


def test_data_query_rejects_arbitrary_sql_shape(customer_user: UserContext) -> None:
    database = _FakeDatabase(orders={OWN_ORDER_ID: _order(OWN_ORDER_ID, OWN_ACCOUNT_ID)})

    result = lookup_order(database, customer_user, "SELECT * FROM orders")  # type: ignore[arg-type]

    assert result.status is DataQueryStatus.NOT_FOUND
    assert database.raw_sql_attempted is False


def test_calculations_delay_sla_and_snapshot_reference_time() -> None:
    snapshot_time = datetime(2026, 8, 16, 11, 0, tzinfo=timezone.utc)
    database = _SnapshotDatabase(snapshot_time)
    order = {
        "order_id": OWN_ORDER_ID,
        "pickup_window_end": "2026-08-16T09:00:00+00:00",
        "pickup_actual_at": "2026-08-16T10:30:00+00:00",
    }
    ticket = {
        "ticket_id": "TKT-001",
        "created_at": "2026-08-16T06:00:00+00:00",
        "status": "open",
    }

    pickup_delay = calculate_pickup_delay(order)
    sla_status = calculate_sla_status(ticket, sla_hours=4, database=database)  # type: ignore[arg-type]
    elapsed = calculate_elapsed_since(ticket["created_at"], database=database)  # type: ignore[arg-type]

    assert pickup_delay.calculation == "pickup_delay_duration"
    assert pickup_delay.result["hours"] == 1.5
    assert sla_status.calculation == "sla_status"
    assert sla_status.reference_time == snapshot_time
    assert sla_status.result["deadline_passed"] is True
    assert sla_status.result["remaining"]["hours"] == -1.0
    assert elapsed.reference_time == snapshot_time
    assert elapsed.result["hours"] == 5.0


def test_action_prepare_does_not_mutate_and_execute_without_confirmation_fails(
    support_user: UserContext,
) -> None:
    prepared = prepare_escalation_tool(
        user_context=support_user,
        account_id=OWN_ACCOUNT_ID,
        order_id=OWN_ORDER_ID,
        target_type="order",
        reason="Customer reports repeated pickup failures.",
        severity="P2",
    )
    assert prepared.draft is not None
    executed_without_confirmation = execute_escalation_tool(
        user_context=support_user,
        draft=prepared.draft,
        confirmation=None,
        db_path=":memory:",
    )

    assert prepared.status is ActionToolStatus.PREPARED
    assert prepared.confirmation_required is True
    assert prepared.record is None
    assert executed_without_confirmation.status is ActionToolStatus.CONFIRMATION_REQUIRED
    assert executed_without_confirmation.record is None


def test_action_unauthorized_execution_fails_after_trusted_confirmation(
    support_user: UserContext,
    customer_user: UserContext,
) -> None:
    prepared = prepare_escalation_tool(
        user_context=support_user,
        account_id=OTHER_ACCOUNT_ID,
        order_id=OTHER_ORDER_ID,
        target_type="order",
        reason="Internal support prepared an escalation for another account.",
        severity="P3",
    )
    assert prepared.draft is not None
    confirmation = VerifiedActionConfirmation(
        action_kind=ActionKind.ESCALATION,
        draft_id=prepared.draft.escalation_id,
        confirmation_token=prepared.draft.confirmation_token,
        confirmed_by=customer_user.user_id,
        confirmed_at=datetime.now(timezone.utc),
    )

    result = execute_escalation_tool(
        user_context=customer_user,
        draft=prepared.draft,
        confirmation=confirmation,
        db_path=":memory:",
    )

    assert result.status is ActionToolStatus.ACCESS_DENIED
    assert result.message == ACCESS_DENIED_MESSAGE
    assert result.record is None


def _order(order_id: str, account_id: str, *, status: str = "open") -> dict[str, Any]:
    return {
        "order_id": order_id,
        "account_id": account_id,
        "carrier": "ParcelPilot Test Carrier",
        "status": status,
        "notes": "synthetic test record",
    }


def _status_matches(
    record: dict[str, Any],
    status: str | tuple[str, ...] | None,
) -> bool:
    if status is None:
        return True
    if isinstance(status, str):
        return record.get("status") == status
    return record.get("status") in status
