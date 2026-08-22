from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping

import pytest

from app.agent import graph
from app.agent.router import Route, route_after_confirmation
from app.agent.state import (
    PendingActionState,
    TrustedConfirmationState,
    UserMode,
    WorkflowPhase,
    create_initial_state,
)
from app.llm.schemas import IntentClassification, IntentType, ToolName
from app.reliability.confidence import ConfidenceAssessment, ConfidenceLevel
from app.reliability.source_priority import SourceApplicabilityContext, assess_source_authority
from app.security.authentication import UserContext, authenticate_demo_user
from app.tools.action_tools import (
    ActionKind,
    ActionToolResult,
    ActionToolStatus,
    VerifiedActionConfirmation,
)
from app.tools.data_query import DataQueryStatus
from app.tools.document_search import EvidenceItem, ToolResult as DocumentToolResult


ACCOUNT_ID = "ACCT-001"
OTHER_ACCOUNT_ID = "ACCT-002"
ORDER_ID = "ORD-001"
OTHER_ORDER_ID = "ORD-999"
TICKET_ID = "TKT-001"


@dataclass(frozen=True, slots=True)
class _ExecutedRecord:
    record_id: str


class _FakeFrame:
    empty = True

    def to_dict(self, orient: str) -> list[dict[str, Any]]:
        assert orient == "records"
        return []


class _FakeDatabase:
    def __init__(self) -> None:
        self.accounts = {
            ACCOUNT_ID: {
                "account_id": ACCOUNT_ID,
                "account_name": "Northstar Logistics",
                "plan": "enterprise",
                "status": "active",
                "premium_support": True,
            },
            OTHER_ACCOUNT_ID: {
                "account_id": OTHER_ACCOUNT_ID,
                "account_name": "LumenWorks",
                "plan": "business",
                "status": "active",
                "premium_support": False,
            },
        }
        self.orders = {
            ORDER_ID: {
                "order_id": ORDER_ID,
                "account_id": ACCOUNT_ID,
                "carrier": "TestCarrier",
                "status": "open",
                "booked_at": "2026-08-16T08:00:00+00:00",
                "pickup_window_end": "2026-08-16T09:00:00+00:00",
                "pickup_actual_at": "2026-08-16T10:00:00+00:00",
            },
            OTHER_ORDER_ID: {
                "order_id": OTHER_ORDER_ID,
                "account_id": OTHER_ACCOUNT_ID,
                "carrier": "OtherCarrier",
                "status": "open",
            },
        }
        self.tickets = {
            TICKET_ID: {
                "ticket_id": TICKET_ID,
                "account_id": ACCOUNT_ID,
                "status": "open",
                "subject": "Pickup failure",
                "description": "Customer needs escalation.",
                "created_at": "2026-08-16T06:00:00+00:00",
            }
        }

    def get_account(self, account_id: str) -> dict[str, Any] | None:
        return self.accounts.get(account_id)

    def get_order(self, order_id: str) -> dict[str, Any] | None:
        return self.orders.get(order_id)

    def get_ticket(self, ticket_id: str) -> dict[str, Any] | None:
        return self.tickets.get(ticket_id)

    def get_snapshot_time(self) -> datetime:
        return datetime(2026, 8, 16, 11, 0, tzinfo=timezone.utc)

    def get_orders_for_account(self, *_args: Any, **_kwargs: Any) -> _FakeFrame:
        return _FakeFrame()

    def get_tickets_for_account(self, *_args: Any, **_kwargs: Any) -> _FakeFrame:
        return _FakeFrame()

    def find_orders(
        self,
        *_args: Any,
        **_kwargs: Any,
    ) -> _FakeFrame:
        return _FakeFrame()

    def find_tickets(
        self,
        *_args: Any,
        **_kwargs: Any,
    ) -> _FakeFrame:
        return _FakeFrame()


@pytest.fixture
def customer_user() -> UserContext:
    return authenticate_demo_user("customer_northstar")


@pytest.fixture
def support_user() -> UserContext:
    return authenticate_demo_user("support_agent")


@pytest.fixture
def resources() -> graph.GraphResources:
    return graph.GraphResources(database=_FakeDatabase(), llm=None, action_db_path=":memory:")


def test_simple_document_question_compiled_graph(monkeypatch: pytest.MonkeyPatch, customer_user: UserContext, resources: graph.GraphResources) -> None:
    pytest.importorskip("langgraph")
    monkeypatch.setattr(
        graph.document_search,
        "search_documents",
        lambda tool_input: _document_result(
            _evidence(
                "policy-current",
                "Cancellation policy evidence.",
                document_name="Current Support Policy",
                document_type="policy",
                status="current",
                page_number=2,
            )
        ),
    )
    state = create_initial_state(
        user_context=customer_user,
        user_mode=UserMode.CUSTOMER,
        messages=({"role": "user", "content": "What is the cancellation policy?"},),
    )

    output = graph.compile_graph(resources).invoke(state)

    assert output["workflow_phase"] is WorkflowPhase.FINALIZED
    assert output["retrieved_documents"]
    assert "Current Support Policy" in output["final_answer"]
    assert "Sources:" in output["final_answer"]


def test_simple_order_lookup(customer_user: UserContext, resources: graph.GraphResources) -> None:
    state = _state(
        customer_user,
        f"Look up order {ORDER_ID}",
        intent=IntentClassification(
            intent=IntentType.STRUCTURED_DATA_QUERY,
            rationale="Order lookup",
            required_tools=(ToolName.DATA_QUERY,),
        ),
    )

    state = _merge(state, graph.understand_request(state, resources))
    state = _merge(state, graph.structured_data_node(state, resources))

    assert state["identified_order_id"] == ORDER_ID
    result = state["structured_data_results"][0]
    assert result.status is DataQueryStatus.OK
    assert result.records[0].record_id == ORDER_ID


def test_account_scoped_open_ticket_query_uses_list_tickets(
    customer_user: UserContext,
    resources: graph.GraphResources,
) -> None:
    state = _state(customer_user, "What tickets are open for my account?")

    state = _merge(state, graph.understand_request(state, resources))
    state = _merge(state, graph.structured_data_node(state, resources))

    assert state["structured_data_results"][0].operation == "list_account_tickets"
    assert state["structured_data_results"][0].filters_applied["account_id"] == ACCOUNT_ID
    assert state["structured_data_results"][0].filters_applied["status"] == ("open",)


def test_account_scoped_open_order_query_uses_list_orders(
    customer_user: UserContext,
    resources: graph.GraphResources,
) -> None:
    state = _state(customer_user, "Show me all open orders for my account")

    state = _merge(state, graph.understand_request(state, resources))
    state = _merge(state, graph.structured_data_node(state, resources))

    assert state["structured_data_results"][0].operation == "list_account_orders"
    assert state["structured_data_results"][0].filters_applied["account_id"] == ACCOUNT_ID
    assert state["structured_data_results"][0].filters_applied["status"] == ("open",)


def test_customer_request_for_other_customer_tickets_is_denied(
    customer_user: UserContext,
    resources: graph.GraphResources,
) -> None:
    state = _state(customer_user, "What tickets does LumenWorks have?")

    state = _merge(state, graph.understand_request(state, resources))
    state = _merge(state, graph.structured_data_node(state, resources))

    result = state["structured_data_results"][0]
    assert result.status is DataQueryStatus.ACCESS_DENIED
    assert result.records == ()
    assert "Northstar" not in result.message or result.message is None


def test_customer_request_for_other_customer_orders_is_denied(
    customer_user: UserContext,
    resources: graph.GraphResources,
) -> None:
    state = _state(customer_user, "Show me LumenWorks orders")

    state = _merge(state, graph.understand_request(state, resources))
    state = _merge(state, graph.structured_data_node(state, resources))

    result = state["structured_data_results"][0]
    assert result.status is DataQueryStatus.ACCESS_DENIED
    assert result.records == ()


def test_access_denied_result_surfaces_direct_denial(
    customer_user: UserContext,
    resources: graph.GraphResources,
) -> None:
    state = _state(customer_user, "Show me LumenWorks orders")

    state = _merge(state, graph.understand_request(state, resources))
    state = _merge(state, graph.structured_data_node(state, resources))
    state = _merge(state, graph.final_response_node(state, resources))

    assert state["final_answer"] == "I can only help with your own account's data."


def test_multi_step_order_customer_agreement_policy_request(
    monkeypatch: pytest.MonkeyPatch,
    customer_user: UserContext,
    resources: graph.GraphResources,
) -> None:
    search_calls: list[Mapping[str, Any]] = []

    def fake_search(tool_input: Any) -> DocumentToolResult:
        search_calls.append(
            {
                "query": tool_input.query,
                "account_id": tool_input.account_id,
                "user_context": tool_input.user_context,
            }
        )
        return _document_result(
            _evidence(
                "northstar-agreement",
                "Northstar agreement cancellation terms.",
                document_name="Northstar Agreement",
                document_type="customer_agreement",
                status="current",
                account_id=ACCOUNT_ID,
                page_number=4,
            ),
            _evidence(
                "policy-current",
                "Current policy cancellation terms.",
                document_name="Current Policy",
                document_type="policy",
                status="current",
                page_number=1,
            ),
        )

    monkeypatch.setattr(graph.document_search, "search_documents", fake_search)
    state = _state(
        customer_user,
        f"For order {ORDER_ID}, check the customer agreement and policy.",
        intent=IntentClassification(
            intent=IntentType.STRUCTURED_DATA_QUERY,
            rationale="Multi-step order plus documents",
            required_tools=(ToolName.DATA_QUERY, ToolName.DOCUMENT_SEARCH),
        ),
    )

    state = _merge(state, graph.understand_request(state, resources))
    state = _merge(state, graph.structured_data_node(state, resources))
    state = _merge(state, graph.document_retrieval_node(state, resources))
    state = _merge(state, graph.assess_reliability_node(state, resources))

    assert state["structured_data_results"][0].records[0].record_id == ORDER_ID
    assert len(state["retrieved_documents"][0].evidence_items) == 2
    assert search_calls[0]["account_id"] == ACCOUNT_ID
    assert state["confidence_assessment"].can_answer is True


def test_customer_agreement_question_uses_customer_account_scope(
    monkeypatch: pytest.MonkeyPatch,
    customer_user: UserContext,
    resources: graph.GraphResources,
) -> None:
    search_calls: list[Mapping[str, Any]] = []

    def fake_search(tool_input: Any) -> DocumentToolResult:
        search_calls.append(
            {
                "query": tool_input.query,
                "account_id": tool_input.account_id,
                "document_type": tool_input.document_type,
            }
        )
        return _document_result(
            _evidence(
                "northstar-agreement",
                "Northstar agreement cancellation terms.",
                document_name="Northstar Agreement",
                document_type="customer_agreement",
                status="current",
                account_id=ACCOUNT_ID,
                page_number=4,
            )
        )

    monkeypatch.setattr(graph.document_search, "search_documents", fake_search)
    state = _state(customer_user, "What does my customer agreement say about cancellation?")

    state = _merge(state, graph.understand_request(state, resources))
    state = _merge(state, graph.document_retrieval_node(state, resources))

    assert search_calls[0]["account_id"] == ACCOUNT_ID
    assert search_calls[0]["document_type"] == "customer_agreement"
    assert state["retrieved_documents"][0].evidence_items[0].metadata["document_name"] == "Northstar Agreement"


def test_customer_attempting_cross_account_access(customer_user: UserContext, resources: graph.GraphResources) -> None:
    state = _state(
        customer_user,
        f"Look up order {OTHER_ORDER_ID}",
        intent=IntentClassification(
            intent=IntentType.STRUCTURED_DATA_QUERY,
            rationale="Cross-account lookup",
            required_tools=(ToolName.DATA_QUERY,),
        ),
    )

    state = _merge(state, graph.understand_request(state, resources))
    state = _merge(state, graph.structured_data_node(state, resources))

    result = state["structured_data_results"][0]
    assert result.status is DataQueryStatus.ACCESS_DENIED
    assert result.records == ()
    assert OTHER_ACCOUNT_ID not in str(result)


def test_deprecated_current_source_conflict(customer_user: UserContext, resources: graph.GraphResources) -> None:
    state = _state(customer_user, "Does the cancellation fee apply?")
    state["retrieved_documents"] = (
        _document_result(
            _evidence(
                "current-policy",
                "Cancellation fee applies.",
                document_name="Current Policy",
                document_type="policy",
                status="current",
                claim_key="cancellation_fee",
                stance="fee_applies",
            ),
            _evidence(
                "deprecated-policy",
                "No cancellation fee.",
                document_name="Deprecated Policy",
                document_type="policy",
                status="deprecated",
                claim_key="cancellation_fee",
                stance="waived_or_no_fee",
            ),
        ),
    )

    state = _merge(state, graph.assess_reliability_node(state, resources))

    assert state["conflicts"].unresolved_conflict is False
    assert state["conflicts"].deprecated_sources
    assert state["conflicts"].conflicting_sources
    assert any("Deprecated source conflicts" in reason for reason in state["conflicts"].conflict_reasons)


def test_customer_specific_agreement_overrides_general_rule_when_applicable(
    customer_user: UserContext,
    resources: graph.GraphResources,
) -> None:
    state = _state(customer_user, "Does the cancellation fee apply to Northstar?")
    state["retrieved_documents"] = (
        _document_result(
            _evidence(
                "northstar-agreement",
                "Cancellation fee is waived for Northstar cancellation requests.",
                document_name="Northstar Agreement",
                document_type="customer_agreement",
                status="current",
                account_id=ACCOUNT_ID,
                claim_key="cancellation_fee",
                stance="waived_or_no_fee",
                context_account_id=ACCOUNT_ID,
            ),
            _evidence(
                "general-policy",
                "Cancellation fee applies.",
                document_name="Current Policy",
                document_type="policy",
                status="current",
                claim_key="cancellation_fee",
                stance="fee_applies",
                context_account_id=ACCOUNT_ID,
            ),
        ),
    )

    state = _merge(state, graph.assess_reliability_node(state, resources))

    authoritative_ids = {
        item.assessment.source_id for item in state["conflicts"].authoritative_sources
    }
    conflicting_ids = {
        item.assessment.source_id for item in state["conflicts"].conflicting_sources
    }
    assert authoritative_ids == {"northstar-agreement"}
    assert "general-policy" in conflicting_ids
    assert state["conflicts"].unresolved_conflict is False


def test_missing_evidence_leads_to_escalation_recommendation(
    customer_user: UserContext,
    resources: graph.GraphResources,
) -> None:
    state = _state(customer_user, "What is the unsupported exception?")
    state = _merge(state, graph.assess_reliability_node(state, resources))
    state = _merge(state, graph.escalation_or_uncertain_node(state, resources))

    assert state["confidence_assessment"].level is ConfidenceLevel.LOW
    assert state["confidence_assessment"].should_escalate is True
    assert "recommend escalation or human review" in state["final_answer"]


def test_human_judgment_request_leads_to_escalation(customer_user: UserContext, resources: graph.GraphResources) -> None:
    state = _state(customer_user, "Approve a one-off commercial exception.")
    state["confidence_assessment"] = ConfidenceAssessment(
        level=ConfidenceLevel.LOW,
        can_answer=False,
        should_escalate=True,
        reasons=("Question requires human judgment beyond deterministic evidence.",),
        missing_information=("human_judgment",),
    )

    state = _merge(state, graph.escalation_or_uncertain_node(state, resources))

    assert "human judgment" in state["final_answer"]
    assert "recommend escalation or human review" in state["final_answer"]


def test_action_requested_prepared_confirmation_requested(
    customer_user: UserContext,
    resources: graph.GraphResources,
) -> None:
    state = _state(
        customer_user,
        f"Please escalate order {ORDER_ID}",
        intent=IntentClassification(
            intent=IntentType.ACTION_REQUEST,
            rationale="Escalation requested",
            required_tools=(ToolName.ACTION_TOOLS,),
        ),
    )

    state = _merge(state, graph.understand_request(state, resources))
    state["identified_account_id"] = ACCOUNT_ID
    state = _merge(state, graph.prepare_action_node(state, resources))
    state = _merge(state, graph.await_confirmation_node(state, resources))

    assert state["pending_action"] is not None
    assert state["confirmation_required"] is True
    assert state["action_result"].status is ActionToolStatus.PREPARED
    assert "Please confirm" in state["final_answer"]
    assert "Nothing has been executed yet" in state["final_answer"]


def test_action_not_executed_before_confirmation(customer_user: UserContext, resources: graph.GraphResources) -> None:
    state = _prepared_action_state(customer_user, resources)

    state = _merge(state, graph.execute_action_node(state, resources))

    assert state["workflow_phase"] is WorkflowPhase.AWAITING_CONFIRMATION
    assert state["confirmation_required"] is True
    assert "need explicit confirmation" in state["final_answer"]


def test_confirmed_action_executes(
    monkeypatch: pytest.MonkeyPatch,
    customer_user: UserContext,
    resources: graph.GraphResources,
) -> None:
    executed_calls: list[Any] = []
    state = _prepared_action_state(customer_user, resources)
    pending_action = state["pending_action"]
    draft = pending_action.action_result.draft
    confirmation = VerifiedActionConfirmation(
        action_kind=ActionKind.ESCALATION,
        draft_id=pending_action.action_id,
        confirmation_token=draft.confirmation_token,
        confirmed_by=customer_user.user_id,
        confirmed_at=datetime.now(timezone.utc),
    )

    def fake_execute(**kwargs: Any) -> ActionToolResult:
        executed_calls.append(kwargs)
        return ActionToolResult(
            action_kind=ActionKind.ESCALATION,
            status=ActionToolStatus.EXECUTED,
            record=_ExecutedRecord("ESC-EXECUTED"),
            message="Action executed after verified confirmation.",
            metadata={"record_id": "ESC-EXECUTED"},
        )

    monkeypatch.setattr(graph.action_tools, "execute_escalation_tool", fake_execute)
    state["trusted_confirmation"] = TrustedConfirmationState(
        confirmed_action_id=pending_action.action_id,
        verified_confirmation=confirmation,
    )

    state = _merge(state, graph.execute_action_node(state, resources))

    assert state["workflow_phase"] is WorkflowPhase.ACTION_EXECUTED
    assert state["action_result"].status is ActionToolStatus.EXECUTED
    assert executed_calls
    assert executed_calls[0]["confirmation"] == confirmation


def test_cancelled_action_does_not_execute(
    monkeypatch: pytest.MonkeyPatch,
    customer_user: UserContext,
    resources: graph.GraphResources,
) -> None:
    executed_calls: list[Any] = []
    monkeypatch.setattr(
        graph.action_tools,
        "execute_escalation_tool",
        lambda **kwargs: executed_calls.append(kwargs),
    )
    state = _prepared_action_state(customer_user, resources)
    state["pending_action"] = None
    state["confirmation_required"] = False
    state["final_answer"] = "Action cancelled. Nothing was executed."

    state = _merge(state, graph.final_response_node(state, resources))

    assert executed_calls == []
    assert state["workflow_phase"] is WorkflowPhase.FINALIZED
    assert "cancelled" in state["final_answer"]


def test_final_response_includes_citations(customer_user: UserContext, resources: graph.GraphResources) -> None:
    state = _state(customer_user, f"What sources support order {ORDER_ID}?")
    state["structured_data_results"] = (
        graph.data_query.lookup_order(resources.database, customer_user, ORDER_ID),
    )
    state["retrieved_documents"] = (
        _document_result(
            _evidence(
                "policy-current",
                "Cancellation policy evidence.",
                document_name="Current Policy",
                document_type="policy",
                status="current",
                page_number=7,
            )
        ),
    )

    state = _merge(state, graph.assess_reliability_node(state, resources))
    state = _merge(state, graph.final_response_node(state, resources))

    assert "Sources:" in state["final_answer"]
    assert "Current Policy | p. 7 | current" in state["final_answer"]
    assert f"Order {ORDER_ID}" in state["final_answer"]


def test_tool_activity_can_be_surfaced_without_chain_of_thought(
    monkeypatch: pytest.MonkeyPatch,
    customer_user: UserContext,
    resources: graph.GraphResources,
) -> None:
    monkeypatch.setattr(
        graph.document_search,
        "search_documents",
        lambda tool_input: _document_result(
            _evidence(
                "policy-current",
                "Policy evidence.",
                document_name="Current Policy",
                document_type="policy",
                status="current",
            )
        ),
    )
    state = _state(
        customer_user,
        f"Look up order {ORDER_ID} and policy.",
        intent=IntentClassification(
            intent=IntentType.STRUCTURED_DATA_QUERY,
            rationale="Need data and docs",
            required_tools=(ToolName.DATA_QUERY, ToolName.DOCUMENT_SEARCH),
        ),
    )

    state = _merge(state, graph.understand_request(state, resources))
    state = _merge(state, graph.structured_data_node(state, resources))
    state = _merge(state, graph.document_retrieval_node(state, resources))
    state = _merge(state, graph.assess_reliability_node(state, resources))
    state = _merge(state, graph.final_response_node(state, resources))

    surfaced_activity = {
        "structured_data_results": bool(state["structured_data_results"]),
        "retrieved_documents": bool(state["retrieved_documents"]),
        "citations": bool(state["citations"]),
    }
    final_answer = state["final_answer"].lower()
    assert surfaced_activity == {
        "structured_data_results": True,
        "retrieved_documents": True,
        "citations": True,
    }
    assert "chain-of-thought" not in final_answer
    assert "hidden reasoning" not in final_answer
    assert "step by step reasoning" not in final_answer


def test_confirmation_router_waits_without_trusted_confirmation(customer_user: UserContext, resources: graph.GraphResources) -> None:
    state = _prepared_action_state(customer_user, resources)

    assert route_after_confirmation(state) == Route.AWAIT_CONFIRMATION.value


def _state(
    user_context: UserContext,
    text: str,
    *,
    intent: IntentClassification | None = None,
) -> dict[str, Any]:
    state = create_initial_state(
        user_context=user_context,
        user_mode=UserMode.CUSTOMER,
        messages=({"role": "user", "content": text},),
    )
    if intent is not None:
        state["current_intent"] = intent
    return dict(state)


def _prepared_action_state(
    user_context: UserContext,
    resources: graph.GraphResources,
) -> dict[str, Any]:
    state = _state(
        user_context,
        f"Please escalate order {ORDER_ID}",
        intent=IntentClassification(
            intent=IntentType.ACTION_REQUEST,
            rationale="Escalation requested",
            required_tools=(ToolName.ACTION_TOOLS,),
        ),
    )
    state = _merge(state, graph.understand_request(state, resources))
    state["identified_account_id"] = ACCOUNT_ID
    return _merge(state, graph.prepare_action_node(state, resources))


def _merge(state: Mapping[str, Any], update: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(state)
    merged.update(update)
    return merged


def _document_result(*items: EvidenceItem) -> DocumentToolResult:
    return DocumentToolResult(
        query="synthetic query",
        evidence_items=tuple(items),
        filters_applied={"synthetic": True},
    )


def _evidence(
    source_id: str,
    text: str,
    *,
    document_name: str,
    document_type: str,
    status: str,
    page_number: int = 1,
    account_id: str | None = None,
    claim_key: str | None = None,
    stance: str | None = None,
    context_account_id: str | None = None,
) -> EvidenceItem:
    metadata: dict[str, Any] = {
        "chunk_id": source_id,
        "document_name": document_name,
        "document_type": document_type,
        "status": status,
        "authority_category": "customer_agreement"
        if document_type == "customer_agreement"
        else "deprecated_policy"
        if status == "deprecated"
        else "current_policy",
        "page_number": page_number,
    }
    if account_id is not None:
        metadata["account_id"] = account_id
    if claim_key is not None:
        metadata["claim_key"] = claim_key
    if stance is not None:
        metadata["stance"] = stance

    authority = assess_source_authority(
        {"chunk_id": source_id, "text": text, "metadata": metadata},
        context=SourceApplicabilityContext(
            account_id=context_account_id or account_id,
            subject_terms=frozenset({"cancellation", "fee", "policy", "agreement"}),
        ),
    )
    return EvidenceItem(
        source_id=source_id,
        text=text,
        metadata=metadata,
        vector_score=0.95,
        rerank_score=0.95,
        authority=authority,
    )
