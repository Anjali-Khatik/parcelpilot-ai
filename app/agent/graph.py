"""LangGraph application for ParcelPilot AI Support Copilot.

The graph orchestrates existing modules. It does not implement authorization,
raw data access, vector storage, source authority rules, or action execution
logic directly; those responsibilities remain in their focused modules.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

from app.agent.router import (
    Route,
    route_after_action_execution,
    route_after_action_preparation,
    route_after_confidence,
    route_after_confirmation,
    route_after_intent,
    route_after_multi_tool,
)
from app.agent.state import (
    ParcelPilotAgentState,
    PendingActionState,
    WorkflowPhase,
)
from app.data.database import ParcelPilotDatabase
from app.llm.groq_client import GroqClientError, with_structured_output
from app.llm.prompts import (
    EVIDENCE_GROUNDED_FINAL_ANSWER_PROMPT,
    INTENT_CLASSIFICATION_PROMPT,
    ChatMode,
    build_system_prompt,
)
from app.llm.schemas import (
    ActionIntent,
    ActionIntentType,
    AgentAnswer,
    EscalationRecommendation,
    IntentClassification,
    IntentType,
    ToolName,
)
from app.reliability.citation import (
    Citation,
    build_document_citation,
    build_structured_data_citation,
    deduplicate_citations,
    format_citations,
)
from app.reliability.confidence import (
    ConfidenceAssessment,
    ConfidenceLevel,
    assess_confidence,
)
from app.reliability.conflict_resolver import EvidenceWithAuthority, resolve_conflicts
from app.security.permissions import Permission
from app.security.roles import Role
from app.tools import action_tools, calculations, data_query, document_search
from app.tools.action_tools import ActionKind, ActionToolResult, ActionToolStatus
from app.tools.proactive_detection import detect_proactive_issues


DEFAULT_DOCUMENT_TOP_K = 5
DEFAULT_ACTION_CONFIRMATION_PROMPT = (
    "Please confirm before I execute this action. Nothing has been executed yet."
)
KNOWN_CUSTOMER_ACCOUNT_NAMES = ("northstar", "northstar logistics", "lumenworks")
GENERIC_ACCOUNT_NAME_WORDS: frozenset[str] = frozenset(
    {
        "account",
        "company",
        "customer",
        "enterprise",
        "inc",
        "logistics",
        "ltd",
        "llc",
        "pvt",
        "the",
    }
)


class GraphDependencyError(Exception):
    """Raised when LangGraph or required graph dependencies are unavailable."""


@dataclass(slots=True)
class GraphResources:
    """Runtime resources injected into graph node functions."""

    database: ParcelPilotDatabase | None = None
    llm: Any | None = None
    action_db_path: str | Path | None = None
    document_top_k: int = DEFAULT_DOCUMENT_TOP_K


def understand_request(
    state: ParcelPilotAgentState,
    resources: GraphResources | None = None,
) -> ParcelPilotAgentState:
    """Classify the request and extract obvious record identifiers."""

    resolved_resources = resources or GraphResources()
    if state.get("pending_action") is not None:
        return {"workflow_phase": WorkflowPhase.AWAITING_CONFIRMATION}

    user_text = _latest_user_text(state)
    if state.get("current_intent") is not None:
        intent = state["current_intent"]
    else:
        intent = _classify_intent(user_text, state, resolved_resources)

    account_id, order_id, ticket_id = _identified_ids_from_intent_and_text(
        intent,
        user_text,
        state,
        database=resolved_resources.database,
    )
    return {
        "current_intent": intent,
        "identified_account_id": account_id,
        "identified_order_id": order_id,
        "identified_ticket_id": ticket_id,
        "workflow_phase": WorkflowPhase.INTENT_CLASSIFIED,
    }


def document_retrieval_node(
    state: ParcelPilotAgentState,
    resources: GraphResources | None = None,
) -> ParcelPilotAgentState:
    """Retrieve document evidence through the document-search tool."""

    resolved_resources = resources or GraphResources()
    user_text = _latest_user_text(state) or ""
    try:
        result = document_search.search_documents(
            document_search.DocumentSearchInput(
                query=user_text or "ParcelPilot support question",
                user_context=state["user_context"],
                account_id=_document_account_scope(state, user_text),
                document_type=_document_type_from_text(user_text),
                top_k=resolved_resources.document_top_k,
            )
        )
    except Exception as exc:
        return _append_error(state, f"document_retrieval failed: {exc}")

    existing = tuple(state.get("retrieved_documents", ()))
    return {
        "retrieved_documents": (*existing, result),
        "workflow_phase": WorkflowPhase.GATHERING_EVIDENCE,
    }


def structured_data_node(
    state: ParcelPilotAgentState,
    resources: GraphResources | None = None,
) -> ParcelPilotAgentState:
    """Run safe structured-data lookups through data-query tools."""

    database = _require_database(resources)
    user_context = state["user_context"]
    user_text = _latest_user_text(state) or ""
    foreign_account_name = _foreign_account_mentioned(user_text, user_context, database)
    if foreign_account_name is not None:
        return {
            "structured_data_results": (
                data_query.ToolResult(
                    operation="access_denied",
                    status=data_query.DataQueryStatus.ACCESS_DENIED,
                    message="Customer users can only access their own account data.",
                ),
            ),
            "workflow_phase": WorkflowPhase.GATHERING_EVIDENCE,
        }
    user_text = user_text.lower()
    results: list[data_query.ToolResult] = []

    try:
        account_id = state.get("identified_account_id") or _authorized_account_id_from_text(
            _latest_user_text(state),
            user_context,
            database,
        )
        order_id = state.get("identified_order_id")
        ticket_id = state.get("identified_ticket_id")

        if order_id:
            order_result = data_query.lookup_order(database, user_context, order_id)
            results.append(order_result)
            account_id = account_id or _account_id_from_data_results((order_result,))
        if ticket_id:
            ticket_result = data_query.lookup_ticket(database, user_context, ticket_id)
            results.append(ticket_result)
            account_id = account_id or _account_id_from_data_results((ticket_result,))
        if account_id and not (order_id or ticket_id):
            if _should_list_tickets(user_text):
                results.append(
                    data_query.list_account_tickets(
                        database,
                        user_context,
                        account_id=account_id,
                        status=_status_filter_from_text(user_text),
                    )
                )
            elif _should_list_orders(user_text):
                results.append(
                    data_query.list_account_orders(
                        database,
                        user_context,
                        account_id=account_id,
                        status=_status_filter_from_text(user_text),
                    )
                )
            else:
                results.append(data_query.lookup_account(database, user_context, account_id))
        elif not (order_id or ticket_id) and _should_list_tickets(user_text):
            if user_context.role is Role.CUSTOMER:
                results.append(
                    data_query.list_account_tickets(
                        database,
                        user_context,
                        status=_status_filter_from_text(user_text),
                    )
                )
            else:
                results.append(
                    data_query.search_tickets_by_status(
                        database,
                        user_context,
                        status=_ticket_status_filter_from_text(user_text),
                    )
                )
        elif not (order_id or ticket_id) and _should_list_orders(user_text):
            results.append(
                data_query.list_account_orders(
                    database,
                    user_context,
                    status=_status_filter_from_text(user_text),
                )
            )
        if not results:
            results.append(_structured_lookup_without_identifier())
    except Exception as exc:
        return _append_error(state, f"structured_data lookup failed: {exc}")

    existing = tuple(state.get("structured_data_results", ()))
    return {
        "structured_data_results": (*existing, *results),
        "identified_account_id": state.get("identified_account_id")
        or _account_id_from_data_results(results),
        "workflow_phase": WorkflowPhase.GATHERING_EVIDENCE,
    }


def calculation_node(
    state: ParcelPilotAgentState,
    resources: GraphResources | None = None,
) -> ParcelPilotAgentState:
    """Run deterministic calculations over already-retrieved structured data."""

    database = (resources or GraphResources()).database
    calculation_results: list[calculations.CalculationResult] = []

    for record in _structured_records(state):
        data = record.data
        if record.record_type is data_query.DataRecordType.ORDER:
            calculation_results.append(calculations.calculate_pickup_delay(data))
        elif record.record_type is data_query.DataRecordType.TICKET:
            calculation_results.append(
                calculations.calculate_elapsed_since(
                    data.get("created_at"),
                    database=database,
                    calculation_name="ticket_age_at_snapshot",
                )
            )

    if not calculation_results:
        return _append_error(
            state,
            "calculation requested but no suitable structured records are available.",
        )

    existing = tuple(state.get("calculations", ()))
    return {
        "calculations": (*existing, *calculation_results),
        "workflow_phase": WorkflowPhase.GATHERING_EVIDENCE,
    }


def proactive_alerts_node(
    state: ParcelPilotAgentState,
    resources: GraphResources | None = None,
) -> ParcelPilotAgentState:
    """Run deterministic proactive detection for authorized internal users."""

    database = _require_database(resources)
    try:
        result = detect_proactive_issues(database, state["user_context"])
    except Exception as exc:
        return _append_error(state, f"proactive detection failed: {exc}")

    return {
        "proactive_alerts": result,
        "workflow_phase": WorkflowPhase.GATHERING_EVIDENCE,
    }


def assess_reliability_node(
    state: ParcelPilotAgentState,
    resources: GraphResources | None = None,
) -> ParcelPilotAgentState:
    """Assess source authority, conflicts, confidence, and citations."""

    evidence = _document_evidence(state)
    source_assessments = tuple(item.authority for item in evidence)
    conflict_result = resolve_conflicts(
        EvidenceWithAuthority(
            assessment=item.authority,
            text=item.text,
            raw_source=item,
        )
        for item in evidence
    )
    citations = _build_citations(state, evidence)
    confidence = _assess_state_confidence(state, conflict_result, evidence)

    return {
        "source_assessments": source_assessments,
        "conflicts": conflict_result,
        "confidence_assessment": confidence,
        "citations": citations,
        "workflow_phase": WorkflowPhase.ASSESSING_RELIABILITY,
    }


def prepare_action_node(
    state: ParcelPilotAgentState,
    resources: GraphResources | None = None,
) -> ParcelPilotAgentState:
    """Prepare a state-changing action and stop for confirmation."""

    requested_action = state.get("requested_action")
    if requested_action is None:
        requested_action = _infer_action_request(state, resources or GraphResources())

    action_result = _prepare_requested_action(state, requested_action, resources or GraphResources())
    action_id = _draft_id(action_result)
    confirmation_prompt = _confirmation_prompt(action_result)

    pending_action = (
        PendingActionState(
            action_result=action_result,
            action_id=action_id,
            confirmation_prompt=confirmation_prompt,
        )
        if action_result.status is ActionToolStatus.PREPARED
        else None
    )

    return {
        "requested_action": requested_action,
        "pending_action": pending_action,
        "confirmation_required": action_result.confirmation_required,
        "action_result": action_result,
        "final_answer": confirmation_prompt if pending_action else action_result.message,
        "workflow_phase": WorkflowPhase.AWAITING_CONFIRMATION
        if pending_action
        else WorkflowPhase.FINALIZED,
    }


def await_confirmation_node(
    state: ParcelPilotAgentState,
    resources: GraphResources | None = None,
) -> ParcelPilotAgentState:
    """Return the pending confirmation prompt and wait for next user input."""

    pending_action = state.get("pending_action")
    if pending_action is None:
        return {"final_answer": DEFAULT_ACTION_CONFIRMATION_PROMPT}

    return {
        "confirmation_required": True,
        "final_answer": pending_action.confirmation_prompt,
        "workflow_phase": WorkflowPhase.AWAITING_CONFIRMATION,
    }


def execute_action_node(
    state: ParcelPilotAgentState,
    resources: GraphResources | None = None,
) -> ParcelPilotAgentState:
    """Execute a prepared action only with trusted confirmation state."""

    pending_action = state.get("pending_action")
    trusted_confirmation = state.get("trusted_confirmation")
    if pending_action is None or trusted_confirmation is None:
        return {
            "confirmation_required": True,
            "final_answer": "I still need explicit confirmation before executing that action.",
            "workflow_phase": WorkflowPhase.AWAITING_CONFIRMATION,
        }

    resolved_resources = resources or GraphResources()
    draft = pending_action.action_result.draft
    if draft is None:
        return _append_error(state, "No prepared action draft is available to execute.")

    if pending_action.action_result.action_kind is ActionKind.ESCALATION:
        action_result = action_tools.execute_escalation_tool(
            user_context=state["user_context"],
            draft=draft,
            confirmation=trusted_confirmation.verified_confirmation,
            db_path=resolved_resources.action_db_path,
        )
    elif pending_action.action_result.action_kind is ActionKind.TICKET_UPDATE:
        action_result = action_tools.execute_ticket_update_tool(
            user_context=state["user_context"],
            draft=draft,
            confirmation=trusted_confirmation.verified_confirmation,
            current_ticket_record=_ticket_record_for_draft(state, draft),
            db_path=resolved_resources.action_db_path,
        )
    else:
        action_result = action_tools.execute_followup_tool(
            user_context=state["user_context"],
            draft=draft,
            confirmation=trusted_confirmation.verified_confirmation,
            db_path=resolved_resources.action_db_path,
        )

    return {
        "action_result": action_result,
        "confirmation_required": action_result.confirmation_required,
        "final_answer": _action_execution_message(action_result),
        "workflow_phase": WorkflowPhase.ACTION_EXECUTED
        if action_result.status is ActionToolStatus.EXECUTED
        else WorkflowPhase.AWAITING_CONFIRMATION,
    }


def final_response_node(
    state: ParcelPilotAgentState,
    resources: GraphResources | None = None,
) -> ParcelPilotAgentState:
    """Compose a final grounded answer from state evidence."""

    if state.get("final_answer"):
        return {"workflow_phase": WorkflowPhase.FINALIZED}

    llm_answer = _try_llm_final_answer(state, resources or GraphResources())
    if llm_answer is not None:
        return {"final_answer": llm_answer, "workflow_phase": WorkflowPhase.FINALIZED}

    return {
        "final_answer": _deterministic_final_answer(state),
        "workflow_phase": WorkflowPhase.FINALIZED,
    }


def escalation_or_uncertain_node(
    state: ParcelPilotAgentState,
    resources: GraphResources | None = None,
) -> ParcelPilotAgentState:
    """Return an uncertainty/escalation recommendation."""

    confidence = state.get("confidence_assessment")
    reasons = confidence.reasons if confidence else tuple(state.get("errors", ()))
    missing = confidence.missing_information if confidence else ()
    message_parts = ["I do not have enough reliable evidence to answer definitively."]
    if reasons:
        message_parts.append("Reason(s): " + "; ".join(reasons))
    if missing:
        message_parts.append("Missing information: " + ", ".join(missing))
    message_parts.append("I recommend escalation or human review before making a final decision.")
    return {
        "final_answer": " ".join(message_parts),
        "workflow_phase": WorkflowPhase.FINALIZED,
    }


def clarify_node(
    state: ParcelPilotAgentState,
    resources: GraphResources | None = None,
) -> ParcelPilotAgentState:
    """Ask for concise clarification."""

    intent = state.get("current_intent")
    user_context = state.get("user_context")
    if user_context is not None and user_context.account_id:
        question = (
            intent.clarification_question
            if intent is not None and intent.clarification_question
            else "I can check your account, but I need a little more detail about whether you want tickets, orders, or a policy/agreement question."
        )
    else:
        question = (
            intent.clarification_question
            if intent is not None and intent.clarification_question
            else "Could you share the relevant account, order, or ticket ID so I can look this up?"
        )
    return {"final_answer": question, "workflow_phase": WorkflowPhase.FINALIZED}


def create_graph(resources: GraphResources | None = None) -> Any:
    """Create an uncompiled LangGraph StateGraph."""

    StateGraph, START, END = _import_langgraph()
    resolved_resources = resources or GraphResources()
    graph = StateGraph(ParcelPilotAgentState)

    graph.add_node("understand_request", lambda state: understand_request(state, resolved_resources))
    graph.add_node("multi_tool", lambda state: {})
    graph.add_node("document_retrieval", lambda state: document_retrieval_node(state, resolved_resources))
    graph.add_node("structured_data", lambda state: structured_data_node(state, resolved_resources))
    graph.add_node("calculation", lambda state: calculation_node(state, resolved_resources))
    graph.add_node("proactive_alerts", lambda state: proactive_alerts_node(state, resolved_resources))
    graph.add_node("assess_confidence", lambda state: assess_reliability_node(state, resolved_resources))
    graph.add_node("prepare_action", lambda state: prepare_action_node(state, resolved_resources))
    graph.add_node("await_confirmation", lambda state: await_confirmation_node(state, resolved_resources))
    graph.add_node("execute_action", lambda state: execute_action_node(state, resolved_resources))
    graph.add_node("escalate_or_uncertain", lambda state: escalation_or_uncertain_node(state, resolved_resources))
    graph.add_node("clarify", lambda state: clarify_node(state, resolved_resources))
    graph.add_node("final_response", lambda state: final_response_node(state, resolved_resources))

    graph.add_edge(START, "understand_request")
    graph.add_conditional_edges(
        "understand_request",
        _route_after_understanding,
        _route_map(
            {
                Route.DOCUMENT_RETRIEVAL: "document_retrieval",
                Route.STRUCTURED_DATA: "structured_data",
                Route.CALCULATION: "calculation",
                Route.MULTI_TOOL: "multi_tool",
                Route.PREPARE_ACTION: "prepare_action",
                Route.PROACTIVE_ALERTS: "proactive_alerts",
                Route.AWAIT_CONFIRMATION: "await_confirmation",
                Route.EXECUTE_ACTION: "execute_action",
                Route.CLARIFY: "clarify",
                Route.ESCALATE_OR_UNCERTAIN: "escalate_or_uncertain",
                Route.FINAL_RESPONSE: "final_response",
            }
        ),
    )
    graph.add_conditional_edges(
        "multi_tool",
        route_after_multi_tool,
        _route_map(
            {
                Route.DOCUMENT_RETRIEVAL: "document_retrieval",
                Route.STRUCTURED_DATA: "structured_data",
                Route.CALCULATION: "calculation",
                Route.PREPARE_ACTION: "prepare_action",
                Route.PROACTIVE_ALERTS: "proactive_alerts",
                Route.ASSESS_CONFIDENCE: "assess_confidence",
            }
        ),
    )
    for node_name in ("document_retrieval", "structured_data", "calculation", "proactive_alerts"):
        graph.add_conditional_edges(
            node_name,
            _route_after_tool_node,
            _route_map(
                {
                    Route.MULTI_TOOL: "multi_tool",
                    Route.ESCALATE_OR_UNCERTAIN: "escalate_or_uncertain",
                    Route.FINAL_RESPONSE: "final_response",
                }
            ),
        )

    graph.add_conditional_edges(
        "assess_confidence",
        route_after_confidence,
        _route_map(
            {
                Route.FINAL_RESPONSE: "final_response",
                Route.ESCALATE_OR_UNCERTAIN: "escalate_or_uncertain",
                Route.CLARIFY: "clarify",
            }
        ),
    )
    graph.add_conditional_edges(
        "prepare_action",
        route_after_action_preparation,
        _route_map(
            {
                Route.AWAIT_CONFIRMATION: "await_confirmation",
                Route.ESCALATE_OR_UNCERTAIN: "escalate_or_uncertain",
                Route.FINAL_RESPONSE: "final_response",
            }
        ),
    )
    graph.add_edge("await_confirmation", END)
    graph.add_conditional_edges(
        "execute_action",
        route_after_action_execution,
        _route_map(
            {
                Route.FINAL_RESPONSE: "final_response",
                Route.AWAIT_CONFIRMATION: "await_confirmation",
                Route.ESCALATE_OR_UNCERTAIN: "escalate_or_uncertain",
            }
        ),
    )
    graph.add_edge("final_response", END)
    graph.add_edge("escalate_or_uncertain", END)
    graph.add_edge("clarify", END)
    return graph


def compile_graph(resources: GraphResources | None = None) -> Any:
    """Compile and return the reusable LangGraph application object."""

    return create_graph(resources).compile()


def _route_after_understanding(state: ParcelPilotAgentState) -> str:
    if state.get("pending_action") is not None:
        return route_after_confirmation(state)
    return route_after_intent(state)


def _route_after_tool_node(state: ParcelPilotAgentState) -> str:
    if state.get("errors"):
        return Route.ESCALATE_OR_UNCERTAIN.value
    if _has_access_denied_result(state):
        return Route.FINAL_RESPONSE.value
    return Route.MULTI_TOOL.value


def _classify_intent(
    user_text: str,
    state: ParcelPilotAgentState,
    resources: GraphResources,
) -> IntentClassification:
    if resources.llm is not None:
        try:
            structured_llm = with_structured_output(IntentClassification, llm=resources.llm)
            result = structured_llm.invoke(
                [
                    ("system", build_system_prompt(_chat_mode(state))),
                    ("system", INTENT_CLASSIFICATION_PROMPT),
                    ("human", user_text),
                ]
            )
            if isinstance(result, IntentClassification):
                return _refine_classification(result, user_text, state, resources)
        except (GroqClientError, Exception):
            pass

    return _refine_classification(_heuristic_intent(user_text), user_text, state, resources)


def _refine_classification(
    classification: IntentClassification,
    user_text: str,
    state: ParcelPilotAgentState,
    resources: GraphResources,
) -> IntentClassification:
    if _is_state_changing_action_request(user_text):
        return _action_request_intent(user_text)

    if _is_sla_ticket_risk_question(user_text):
        user_context = state.get("user_context")
        if (
            user_context is not None
            and Permission.VIEW_PROACTIVE_ALERTS in user_context.permissions
        ):
            return IntentClassification(
                intent=IntentType.PROACTIVE_ALERTS,
                rationale="SLA-risk ticket question should use deterministic proactive detection when authorized.",
                required_tools=(ToolName.PROACTIVE_DETECTION,),
            )
        return IntentClassification(
            intent=IntentType.STRUCTURED_DATA_QUERY,
            rationale="SLA-risk ticket question should search authorized ticket records.",
            required_tools=(ToolName.DATA_QUERY,),
        )

    if classification.intent is not IntentType.CLARIFICATION_NEEDED:
        return classification

    if _can_answer_from_account_scope(user_text, state) or _can_resolve_authorized_account_name(
        user_text,
        state,
        resources.database,
    ):
        return _heuristic_intent(user_text)
    return classification


def _heuristic_intent(user_text: str) -> IntentClassification:
    lowered = user_text.lower()
    tools: list[ToolName] = []
    if _contains_structured_id(user_text):
        tools.append(ToolName.DATA_QUERY)
    if any(term in lowered for term in ("ticket", "tickets", "order", "orders", "account", "accounts", "open tickets", "my account")):
        tools.append(ToolName.DATA_QUERY)
    if any(term in lowered for term in ("policy", "sop", "agreement", "contract", "credit", "cancel")):
        tools.append(ToolName.DOCUMENT_SEARCH)
    if any(term in lowered for term in ("delay", "sla", "elapsed", "remaining", "percentage", "count")):
        tools.append(ToolName.CALCULATIONS)

    if _is_state_changing_action_request(user_text):
        return _action_request_intent(user_text)
    if _is_sla_ticket_risk_question(user_text):
        return IntentClassification(
            intent=IntentType.STRUCTURED_DATA_QUERY,
            rationale="Detected SLA-risk ticket investigation request.",
            required_tools=(ToolName.DATA_QUERY,),
        )
    if any(term in lowered for term in ("proactive", "alert", "recurring issue")):
        return IntentClassification(
            intent=IntentType.PROACTIVE_ALERTS,
            rationale="Detected proactive alert request.",
            required_tools=(ToolName.PROACTIVE_DETECTION,),
        )
    if tools:
        return IntentClassification(
            intent=_intent_from_tools(tools),
            rationale="Deterministic fallback classification from request text.",
            required_tools=tuple(dict.fromkeys(tools)),
        )
    return IntentClassification(
        intent=IntentType.DOCUMENT_QUESTION,
        rationale="Defaulted to document question for ParcelPilot support request.",
        required_tools=(ToolName.DOCUMENT_SEARCH,),
    )


def _should_list_tickets(user_text: str) -> bool:
    lowered = user_text.lower()
    return "ticket" in lowered or "tickets" in lowered


def _should_list_orders(user_text: str) -> bool:
    lowered = user_text.lower()
    return "order" in lowered or "orders" in lowered


def _status_filter_from_text(user_text: str) -> tuple[str, ...] | None:
    lowered = user_text.lower()
    statuses: list[str] = []
    if "open" in lowered:
        statuses.append("open")
    if "closed" in lowered:
        statuses.append("closed")
    if "pending" in lowered:
        statuses.append("pending")
    if "resolved" in lowered:
        statuses.append("resolved")
    if "cancelled" in lowered or "canceled" in lowered:
        statuses.append("cancelled")
    return tuple(dict.fromkeys(statuses)) or None


def _ticket_status_filter_from_text(user_text: str) -> tuple[str, ...]:
    return _status_filter_from_text(user_text) or ("open",)


def _is_sla_ticket_risk_question(user_text: str) -> bool:
    lowered = user_text.lower()
    has_ticket_term = "ticket" in lowered or "tickets" in lowered
    has_sla_term = "sla" in lowered or "breach" in lowered
    has_risk_term = any(
        term in lowered
        for term in (
            "high-severity",
            "high severity",
            "severity",
            "close",
            "near",
            "approach",
            "approaching",
            "currently",
            "breach",
        )
    )
    return has_ticket_term and has_sla_term and has_risk_term


def _is_state_changing_action_request(user_text: str) -> bool:
    lowered = user_text.lower()
    return any(
        term in lowered
        for term in (
            "escalate",
            "follow up",
            "follow-up",
            "update ticket",
            "change this ticket",
            "change ticket",
            "assign this ticket",
            "assign ticket",
            "set this ticket",
            "set ticket",
        )
    )


def _action_request_intent(user_text: str) -> IntentClassification:
    required_tools: tuple[ToolName, ...] = (ToolName.ACTION_TOOLS,)
    if _contains_structured_id(user_text) or "ticket" in user_text.lower() or "order" in user_text.lower():
        required_tools = (ToolName.DATA_QUERY, ToolName.ACTION_TOOLS)

    return IntentClassification(
        intent=IntentType.ACTION_REQUEST,
        rationale="Detected state-changing action language.",
        required_tools=required_tools,
    )


def _document_account_scope(state: ParcelPilotAgentState, user_text: str) -> str | None:
    user_context = state.get("user_context")
    if user_context is None:
        return None

    if _is_customer_agreement_question(user_text):
        account_id = state.get("identified_account_id")
        if account_id:
            return account_id
        if user_context.account_id:
            return user_context.account_id
    return None


def _document_type_from_text(user_text: str) -> str | None:
    lowered = user_text.lower()
    if "agreement" in lowered or "contract" in lowered:
        return "customer_agreement"
    if any(term in lowered for term in ("policy", "sop")):
        return "policy"
    return None


def _is_customer_agreement_question(user_text: str) -> bool:
    lowered = user_text.lower()
    return "agreement" in lowered or "contract" in lowered


def _foreign_account_mentioned(
    user_text: str,
    user_context: Any,
    database: ParcelPilotDatabase,
) -> str | None:
    if getattr(user_context, "account_id", None) is None:
        return None

    own_account = database.get_account(user_context.account_id)
    own_name = str((own_account or {}).get("account_name", "")).strip().lower()
    lowered = user_text.lower()
    if not own_name:
        return None
    if own_name and own_name in lowered:
        return None

    for candidate in KNOWN_CUSTOMER_ACCOUNT_NAMES:
        if candidate in lowered and candidate not in own_name:
            return candidate

    return None


def _can_answer_from_account_scope(user_text: str, state: ParcelPilotAgentState) -> bool:
    user_context = state.get("user_context")
    if user_context is None or not user_context.account_id:
        return False
    lowered = user_text.lower()
    return any(term in lowered for term in ("ticket", "tickets", "order", "orders", "my account", "account"))


def _can_resolve_authorized_account_name(
    user_text: str,
    state: ParcelPilotAgentState,
    database: ParcelPilotDatabase | None,
) -> bool:
    return _authorized_account_id_from_text(
        user_text,
        state.get("user_context"),
        database,
    ) is not None


def _authorized_account_id_from_text(
    user_text: str,
    user_context: Any,
    database: ParcelPilotDatabase | None,
) -> str | None:
    """Return one authorized account ID whose account name appears in text."""

    if database is None or user_context is None:
        return None

    matches: list[str] = []
    for account_id in sorted(getattr(user_context, "authorized_account_ids", ()) or ()):
        account = database.get_account(account_id)
        account_name = str((account or {}).get("account_name", "")).strip()
        if account_name and _account_name_matches_text(account_name, user_text):
            matches.append(str(account_id))

    if len(matches) == 1:
        return matches[0]
    return None


def _account_name_matches_text(account_name: str, user_text: str) -> bool:
    normalized_name = _normalize_name_text(account_name)
    normalized_text = _normalize_name_text(user_text)
    if not normalized_name or not normalized_text:
        return False

    if normalized_name in normalized_text:
        return True

    compact_name = normalized_name.replace(" ", "")
    compact_text = normalized_text.replace(" ", "")
    if compact_name and compact_name in compact_text:
        return True

    significant_terms = _significant_account_name_terms(normalized_name)
    return bool(significant_terms and any(term in normalized_text.split() for term in significant_terms))


def _significant_account_name_terms(normalized_name: str) -> tuple[str, ...]:
    return tuple(
        term
        for term in normalized_name.split()
        if len(term) > 2 and term not in GENERIC_ACCOUNT_NAME_WORDS
    )


def _normalize_name_text(value: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", value.lower())).strip()


def _prepare_requested_action(
    state: ParcelPilotAgentState,
    requested_action: ActionIntent | EscalationRecommendation | None,
    resources: GraphResources,
) -> ActionToolResult:
    user_context = state["user_context"]
    if isinstance(requested_action, EscalationRecommendation):
        target_account_id, target_order_id, target_ticket_id = _resolve_action_target_ids(
            state,
            resources,
            requested_action.target_account_id,
            requested_action.target_order_id,
            requested_action.target_ticket_id,
        )
        if not requested_action.should_recommend:
            return ActionToolResult(
                action_kind=ActionKind.ESCALATION,
                status=ActionToolStatus.VALIDATION_ERROR,
                message="Escalation was not recommended.",
            )
        return action_tools.prepare_escalation_tool(
            user_context=user_context,
            account_id=target_account_id,
            order_id=target_order_id,
            ticket_id=target_ticket_id,
            reason=requested_action.reason,
            severity=requested_action.suggested_severity or "P3",
            target_type=_target_type(
                target_ticket_id,
                target_order_id,
            ),
        )

    if isinstance(requested_action, ActionIntent):
        target_account_id, target_order_id, target_ticket_id = _resolve_action_target_ids(
            state,
            resources,
            requested_action.target_account_id,
            requested_action.target_order_id,
            requested_action.target_ticket_id,
        )
        if requested_action.action_type == ActionIntentType.ESCALATION:
            return action_tools.prepare_escalation_tool(
                user_context=user_context,
                account_id=target_account_id,
                order_id=target_order_id,
                ticket_id=target_ticket_id,
                reason=requested_action.reason,
                severity="P3",
                target_type=_target_type(
                    target_ticket_id,
                    target_order_id,
                ),
            )
        if requested_action.action_type == ActionIntentType.TICKET_UPDATE:
            return action_tools.prepare_ticket_update_tool(
                user_context=user_context,
                ticket_record=_ticket_record_by_id(
                    state,
                    target_ticket_id,
                ),
                updates=requested_action.proposed_changes,
                reason=requested_action.reason,
            )
        return ActionToolResult(
            action_kind=ActionKind.FOLLOWUP,
            status=ActionToolStatus.VALIDATION_ERROR,
            message="Follow-up preparation requires assigned team and due date from application input.",
        )

    return ActionToolResult(
        action_kind=ActionKind.ESCALATION,
        status=ActionToolStatus.VALIDATION_ERROR,
        message="No valid action request is available to prepare.",
    )


def _resolve_action_target_ids(
    state: ParcelPilotAgentState,
    resources: GraphResources,
    target_account_id: str | None,
    target_order_id: str | None,
    target_ticket_id: str | None,
) -> tuple[str | None, str | None, str | None]:
    """Fill missing action target identifiers from known structured records."""

    database = resources.database
    resolved_account_id = target_account_id or state.get("identified_account_id")
    resolved_order_id = target_order_id or state.get("identified_order_id")
    resolved_ticket_id = target_ticket_id or state.get("identified_ticket_id")

    if database is None:
        return resolved_account_id, resolved_order_id, resolved_ticket_id

    if resolved_order_id and resolved_account_id is None:
        order_record = database.get_order(resolved_order_id)
        if order_record is not None:
            resolved_account_id = str(order_record.get("account_id") or "").strip() or None

    if resolved_ticket_id and resolved_account_id is None:
        ticket_record = database.get_ticket(resolved_ticket_id)
        if ticket_record is not None:
            resolved_account_id = str(ticket_record.get("account_id") or "").strip() or None

    return resolved_account_id, resolved_order_id, resolved_ticket_id


def _infer_action_request(
    state: ParcelPilotAgentState,
    resources: GraphResources,
) -> ActionIntent | EscalationRecommendation | None:
    user_text = _latest_user_text(state)
    lowered = user_text.lower()
    if "escalat" in lowered:
        inferred_account_id, inferred_order_id, inferred_ticket_id = _resolve_action_target_ids(
            state,
            resources,
            state.get("identified_account_id"),
            state.get("identified_order_id"),
            state.get("identified_ticket_id"),
        )
        return ActionIntent(
            action_type=ActionIntentType.ESCALATION,
            target_account_id=inferred_account_id,
            target_order_id=inferred_order_id,
            target_ticket_id=inferred_ticket_id,
            reason=user_text or "User requested escalation.",
            user_visible_confirmation_summary="Prepare an escalation for the referenced issue.",
        )
    if _is_ticket_update_request(lowered):
        inferred_account_id, inferred_order_id, inferred_ticket_id = _resolve_action_target_ids(
            state,
            resources,
            state.get("identified_account_id"),
            state.get("identified_order_id"),
            state.get("identified_ticket_id"),
        )
        return ActionIntent(
            action_type=ActionIntentType.TICKET_UPDATE,
            target_account_id=inferred_account_id,
            target_ticket_id=inferred_ticket_id,
            proposed_changes=_ticket_update_changes_from_text(lowered),
            reason=user_text or "User requested a ticket update.",
            user_visible_confirmation_summary="Prepare a ticket update for the referenced ticket.",
        )
    return None


def _is_ticket_update_request(lowered_user_text: str) -> bool:
    return "ticket" in lowered_user_text and any(
        term in lowered_user_text
        for term in (
            "update",
            "change",
            "assign",
            "set",
            "priority",
            "severity",
        )
    )


def _ticket_update_changes_from_text(lowered_user_text: str) -> dict[str, str]:
    updates: dict[str, str] = {}
    if "high priority" in lowered_user_text or "high severity" in lowered_user_text:
        updates["severity"] = "high"
    elif "medium priority" in lowered_user_text or "medium severity" in lowered_user_text:
        updates["severity"] = "medium"
    elif "low priority" in lowered_user_text or "low severity" in lowered_user_text:
        updates["severity"] = "low"

    if "close" in lowered_user_text or "closed" in lowered_user_text:
        updates["status"] = "closed"
    elif "reopen" in lowered_user_text or "open" in lowered_user_text:
        updates["status"] = "open"

    return updates


def _assess_state_confidence(
    state: ParcelPilotAgentState,
    conflict_result: Any,
    evidence: Sequence[document_search.EvidenceItem],
) -> ConfidenceAssessment:
    has_documents = bool(evidence)
    has_structured = any(result.records for result in state.get("structured_data_results", ()))
    has_calculations = bool(state.get("calculations"))
    has_alerts = state.get("proactive_alerts") is not None

    if has_documents:
        return assess_confidence(
            conflict_result=conflict_result,
            required_records_found=_required_records_found(state),
            retrieval_scores=tuple(
                item.rerank_score for item in evidence if isinstance(item.rerank_score, int | float)
            ),
            additional_missing_information=tuple(state.get("errors", ())),
        )

    if has_structured or has_calculations or has_alerts:
        return ConfidenceAssessment(
            level=ConfidenceLevel.MEDIUM,
            can_answer=True,
            should_escalate=False,
            reasons=("Available deterministic tool results support a response.",),
            missing_information=tuple(state.get("errors", ())),
        )

    return ConfidenceAssessment(
        level=ConfidenceLevel.LOW,
        can_answer=False,
        should_escalate=True,
        reasons=("No reliable evidence was collected.",),
        missing_information=("evidence", *tuple(state.get("errors", ()))),
    )


def _try_llm_final_answer(
    state: ParcelPilotAgentState,
    resources: GraphResources,
) -> str | None:
    if resources.llm is None:
        return None
    try:
        structured_llm = with_structured_output(AgentAnswer, llm=resources.llm)
        result = structured_llm.invoke(
            [
                ("system", build_system_prompt(_chat_mode(state))),
                ("system", EVIDENCE_GROUNDED_FINAL_ANSWER_PROMPT),
                ("human", _answer_context(state)),
            ]
        )
        if isinstance(result, AgentAnswer):
            return result.answer
    except (GroqClientError, Exception):
        return None
    return None


def _deterministic_final_answer(state: ParcelPilotAgentState) -> str:
    access_denied_message = _access_denied_message(state)
    if access_denied_message is not None:
        return access_denied_message

    action_result = state.get("action_result")
    if action_result is not None and action_result.status is ActionToolStatus.EXECUTED:
        return _action_execution_message(action_result)

    parts: list[str] = []
    records = _structured_records(state)
    if records:
        parts.append(
            "I found structured record(s): "
            + ", ".join(f"{record.record_type.value} {record.record_id}" for record in records)
            + "."
        )
    document_items = _document_evidence(state)
    if document_items:
        parts.append(
            "I found relevant document evidence from: "
            + ", ".join(sorted({str(item.metadata.get("document_name", item.source_id)) for item in document_items}))
            + "."
        )
    if state.get("calculations"):
        parts.append(
            "I completed deterministic calculation(s): "
            + ", ".join(result.calculation for result in state["calculations"])
            + "."
        )
    if state.get("proactive_alerts") is not None:
        alerts = _relevant_proactive_alerts_for_request(state)
        if alerts:
            parts.append(
                "I found proactive alert(s): "
                + "; ".join(
                    f"{alert.alert_type.value} ({alert.severity.value}) affecting "
                    f"{_format_sequence(alert.affected_ticket_ids)}"
                    for alert in alerts[:5]
                )
                + "."
            )
        else:
            if _is_sla_ticket_risk_question(_latest_user_text(state)):
                parts.append(
                    "I found no high-severity tickets currently flagged as close to SLA breach "
                    "in the authorized account scope."
                )
            else:
                parts.append("I found no proactive alerts for the authorized account scope.")

    confidence = state.get("confidence_assessment")
    if confidence is not None:
        parts.append(f"Confidence: {confidence.level.value}.")
        if confidence.reasons:
            parts.append("Basis: " + "; ".join(confidence.reasons) + ".")

    citations = format_citations(state.get("citations", ()))
    if citations:
        parts.append("Sources: " + "; ".join(citations) + ".")

    if not parts:
        parts.append("I need more information or tool evidence before I can answer reliably.")
    return " ".join(parts)


def _has_access_denied_result(state: ParcelPilotAgentState) -> bool:
    return any(
        result.status is data_query.DataQueryStatus.ACCESS_DENIED
        for result in state.get("structured_data_results", ())
    )


def _access_denied_message(state: ParcelPilotAgentState) -> str | None:
    for result in state.get("structured_data_results", ()):
        if result.status is data_query.DataQueryStatus.ACCESS_DENIED:
            return "I can only help with your own account's data."
    return None


def _answer_context(state: ParcelPilotAgentState) -> str:
    """Build a readable evidence brief for final answer composition."""

    sections = [
        f"User mode: {_chat_mode(state).value}",
        f"User request: {_latest_user_text(state)}",
        _structured_context(state),
        _document_context(state),
        _calculation_context(state),
        _proactive_context(state),
        _conflict_context(state),
        _confidence_context(state),
        "Citations available to the UI: " + _format_sequence(format_citations(state.get("citations", ()))),
    ]
    return "\n\n".join(section for section in sections if section)


def _structured_context(state: ParcelPilotAgentState) -> str:
    lines: list[str] = ["Structured data evidence:"]
    has_results = False
    for result in state.get("structured_data_results", ()) or ():
        has_results = True
        lines.append(
            f"- Operation {result.operation}: {result.status.value}; "
            f"{result.count} authorized record(s)."
        )
        if result.message:
            lines.append(f"  Message: {result.message}")
        for record in result.records:
            lines.append(
                f"  - {record.record_type.value} {record.record_id}: "
                f"{_format_mapping(record.data)}"
            )
    return "\n".join(lines) if has_results else "Structured data evidence: none."


def _document_context(state: ParcelPilotAgentState) -> str:
    items = _document_evidence(state)
    if not items:
        return "Document evidence: none."

    lines = ["Document evidence:"]
    for index, item in enumerate(items[:8], start=1):
        metadata = item.metadata
        authority = item.authority
        lines.append(
            f"- Document {index}: "
            f"name={metadata.get('document_name') or item.source_id}; "
            f"type={metadata.get('document_type')}; "
            f"status={metadata.get('status')}; "
            f"page={metadata.get('page_number')}; "
            f"account_id={metadata.get('account_id')}; "
            f"authority_category={authority.authority_category}; "
            f"priority={authority.priority.value}; "
            f"applicable={authority.applicable}; "
            f"reason={authority.reason}; "
            f"rerank_score={round(item.rerank_score, 4)}."
        )
        lines.append(f"  Text excerpt: {_truncate(item.text, 1800)}")
    return "\n".join(lines)


def _calculation_context(state: ParcelPilotAgentState) -> str:
    calculations_used = tuple(state.get("calculations", ()) or ())
    if not calculations_used:
        return "Calculations: none."

    lines = ["Calculations:"]
    for result in calculations_used:
        lines.append(
            f"- {result.calculation}: result={result.result}; "
            f"reference_time={result.reference_time}; "
            f"inputs={_format_mapping(result.inputs_used)}; "
            f"warnings={_format_sequence(result.warnings)}; "
            f"missing_data={_format_sequence(result.missing_data)}."
        )
    return "\n".join(lines)


def _proactive_context(state: ParcelPilotAgentState) -> str:
    result = state.get("proactive_alerts")
    if result is None:
        return "Proactive alerts: none requested."

    lines = [
        "Proactive alerts:",
        f"- Status: {result.status.value}",
        f"- Reference time: {result.reference_time}",
        f"- Accounts scanned: {_format_sequence(result.accounts_scanned)}",
        f"- Tickets scanned: {result.tickets_scanned}",
        f"- Orders scanned: {result.orders_scanned}",
    ]
    if result.warnings:
        lines.append(f"- Warnings: {_format_sequence(result.warnings)}")
    if not result.alerts:
        lines.append("- No alerts found.")
        return "\n".join(lines)

    relevant_alerts = _relevant_proactive_alerts_for_request(state)
    if _is_sla_ticket_risk_question(_latest_user_text(state)):
        if relevant_alerts:
            lines.append(
                "- Relevant SLA-risk alerts for this request: "
                + ", ".join(alert.alert_id for alert in relevant_alerts)
            )
        else:
            lines.append("- Relevant SLA-risk alerts for this request: none.")

    for alert in result.alerts[:8]:
        lines.append(
            f"- Alert {alert.alert_id}: "
            f"type={alert.alert_type.value}; "
            f"severity={alert.severity.value}; "
            f"affected_accounts={_format_sequence(alert.affected_accounts)}; "
            f"affected_tickets={_format_sequence(alert.affected_ticket_ids)}; "
            f"metrics={_format_mapping(alert.supporting_metrics)}; "
            f"explanation={_format_mapping(alert.explanation_data)}."
        )
    return "\n".join(lines)


def _relevant_proactive_alerts_for_request(state: ParcelPilotAgentState) -> tuple[Any, ...]:
    result = state.get("proactive_alerts")
    if result is None:
        return ()
    alerts = tuple(result.alerts)
    if not _is_sla_ticket_risk_question(_latest_user_text(state)):
        return alerts
    return tuple(
        alert
        for alert in alerts
        if alert.alert_type.value in {"high_severity_approaching_sla", "sla_breach"}
    )


def _conflict_context(state: ParcelPilotAgentState) -> str:
    conflicts = state.get("conflicts")
    if conflicts is None:
        return "Conflicts: none assessed."
    return (
        "Conflicts: "
        f"unresolved={conflicts.unresolved_conflict}; "
        f"reasons={_format_sequence(conflicts.conflict_reasons)}; "
        f"authoritative_sources={len(conflicts.authoritative_sources)}; "
        f"conflicting_sources={len(conflicts.conflicting_sources)}; "
        f"deprecated_sources={len(conflicts.deprecated_sources)}; "
        f"context_only_sources={len(conflicts.context_only_sources)}."
    )


def _confidence_context(state: ParcelPilotAgentState) -> str:
    confidence = state.get("confidence_assessment")
    if confidence is None:
        return "Confidence: not assessed."
    return (
        "Confidence: "
        f"level={confidence.level.value}; "
        f"can_answer={confidence.can_answer}; "
        f"should_escalate={confidence.should_escalate}; "
        f"reasons={_format_sequence(confidence.reasons)}; "
        f"missing_information={_format_sequence(confidence.missing_information)}."
    )


def _format_mapping(value: Mapping[str, Any]) -> str:
    if not value:
        return "{}"
    pairs = [
        f"{key}={_truncate(str(item), 300)}"
        for key, item in value.items()
        if item is not None
    ]
    return "; ".join(pairs) if pairs else "{}"


def _format_sequence(values: Sequence[Any]) -> str:
    cleaned = tuple(str(value) for value in values if value is not None and str(value))
    return ", ".join(cleaned) if cleaned else "none"


def _truncate(value: str, limit: int) -> str:
    normalized = re.sub(r"\s+", " ", value).strip()
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 3].rstrip() + "..."


def _document_evidence(state: ParcelPilotAgentState) -> tuple[document_search.EvidenceItem, ...]:
    items: list[document_search.EvidenceItem] = []
    for result in state.get("retrieved_documents", ()):
        items.extend(result.evidence_items)
    return tuple(items)


def _structured_records(state: ParcelPilotAgentState) -> tuple[data_query.DataRecord, ...]:
    records: list[data_query.DataRecord] = []
    for result in state.get("structured_data_results", ()):
        records.extend(result.records)
    return tuple(records)


def _build_citations(
    state: ParcelPilotAgentState,
    evidence: Sequence[document_search.EvidenceItem],
) -> tuple[Citation, ...]:
    citations: list[Citation] = []
    for item in evidence:
        try:
            citations.append(build_document_citation({"metadata": item.metadata}))
        except Exception:
            continue

    for record in _structured_records(state):
        try:
            citations.append(
                build_structured_data_citation(
                    record.record_type.value,
                    record.data,
                    status=record.data.get("status"),
                )
            )
        except Exception:
            continue

    return deduplicate_citations(citations)


def _required_records_found(state: ParcelPilotAgentState) -> bool:
    intent = state.get("current_intent")
    if intent is None or intent.intent is not IntentType.STRUCTURED_DATA_QUERY:
        return True
    return any(result.records for result in state.get("structured_data_results", ()))


def _structured_lookup_without_identifier() -> data_query.ToolResult:
    return data_query.ToolResult(
        operation="structured_lookup",
        status=data_query.DataQueryStatus.NOT_FOUND,
        message="No account, order, or ticket identifier was available for lookup.",
    )


def _account_id_from_data_results(results: Sequence[data_query.ToolResult]) -> str | None:
    for result in results:
        for record in result.records:
            value = record.data.get("account_id")
            if value:
                return str(value)
    return None


def _identified_ids_from_intent_and_text(
    intent: IntentClassification,
    user_text: str,
    state: ParcelPilotAgentState,
    *,
    database: ParcelPilotDatabase | None = None,
) -> tuple[str | None, str | None, str | None]:
    account_from_text = _first_match(r"\bACCT-[A-Za-z0-9_-]+\b", user_text)
    order_from_text = _first_match(r"\bORD-[A-Za-z0-9_-]+\b", user_text)
    ticket_from_text = _first_match(r"\b(?:TCK|TKT|TICKET)-[A-Za-z0-9_-]+\b", user_text)
    return (
        account_from_text
        or intent.referenced_account_id
        or _authorized_account_id_from_text(user_text, state.get("user_context"), database),
        order_from_text or intent.referenced_order_id,
        ticket_from_text or intent.referenced_ticket_id,
    )


def _contains_structured_id(user_text: str) -> bool:
    return bool(
        _first_match(r"\bACCT-[A-Za-z0-9_-]+\b", user_text)
        or _first_match(r"\bORD-[A-Za-z0-9_-]+\b", user_text)
        or _first_match(r"\b(?:TCK|TKT|TICKET)-[A-Za-z0-9_-]+\b", user_text)
    )


def _first_match(pattern: str, text: str) -> str | None:
    match = re.search(pattern, text, flags=re.IGNORECASE)
    return match.group(0).upper() if match else None


def _latest_user_text(state: ParcelPilotAgentState) -> str:
    messages = state.get("messages", [])
    if not messages:
        return ""
    last_message = messages[-1]
    if isinstance(last_message, str):
        return last_message
    content = getattr(last_message, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(last_message, Mapping):
        value = last_message.get("content")
        return str(value) if value is not None else ""
    return str(last_message)


def _chat_mode(state: ParcelPilotAgentState) -> ChatMode:
    user_mode = state.get("user_mode")
    if user_mode is not None:
        user_mode_value = getattr(user_mode, "value", str(user_mode))
        return ChatMode.CUSTOMER if user_mode_value == "customer" else ChatMode.INTERNAL
    return ChatMode.CUSTOMER if state["user_context"].role is Role.CUSTOMER else ChatMode.INTERNAL


def _intent_from_tools(tools: Sequence[ToolName]) -> IntentType:
    if ToolName.DATA_QUERY in tools:
        return IntentType.STRUCTURED_DATA_QUERY
    if ToolName.CALCULATIONS in tools:
        return IntentType.CALCULATION
    return IntentType.DOCUMENT_QUESTION


def _target_type(ticket_id: str | None, order_id: str | None) -> str:
    if ticket_id:
        return "ticket"
    if order_id:
        return "order"
    return "account"


def _draft_id(action_result: ActionToolResult) -> str:
    draft = action_result.draft
    if draft is None:
        return ""
    for attribute in ("escalation_id", "update_id", "followup_id"):
        value = getattr(draft, attribute, None)
        if value:
            return str(value)
    return ""


def _confirmation_prompt(action_result: ActionToolResult) -> str:
    draft = action_result.draft
    if draft is None:
        return action_result.message or DEFAULT_ACTION_CONFIRMATION_PROMPT
    return (
        f"Please confirm before I execute {action_result.action_kind.value} "
        f"{_draft_id(action_result)}. Nothing has been executed yet. "
        f"Reason: {getattr(draft, 'reason', getattr(draft, 'description', 'prepared action'))}."
    )


def _action_execution_message(action_result: ActionToolResult) -> str:
    if action_result.status is ActionToolStatus.EXECUTED:
        return action_result.message or "The confirmed action was executed successfully."
    return action_result.message or "The action was not executed."


def _ticket_record_by_id(state: ParcelPilotAgentState, ticket_id: str | None) -> Mapping[str, Any] | None:
    if ticket_id is None:
        return None
    for record in _structured_records(state):
        if (
            record.record_type is data_query.DataRecordType.TICKET
            and record.record_id.upper() == ticket_id.upper()
        ):
            return record.data
    return None


def _ticket_record_for_draft(state: ParcelPilotAgentState, draft: Any) -> Mapping[str, Any] | None:
    return _ticket_record_by_id(state, getattr(draft, "ticket_id", None))


def _append_error(state: ParcelPilotAgentState, message: str) -> ParcelPilotAgentState:
    return {"errors": (*tuple(state.get("errors", ())), message)}


def _require_database(resources: GraphResources | None) -> ParcelPilotDatabase:
    database = (resources or GraphResources()).database
    if database is None:
        raise GraphDependencyError("GraphResources.database is required for this node.")
    return database


def _route_map(mapping: Mapping[Route, str]) -> dict[str, str]:
    return {route.value: node_name for route, node_name in mapping.items()}


def _import_langgraph() -> tuple[Any, Any, Any]:
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError as exc:
        raise GraphDependencyError("langgraph is required to build the agent graph.") from exc
    return StateGraph, START, END


__all__ = [
    "DEFAULT_ACTION_CONFIRMATION_PROMPT",
    "DEFAULT_DOCUMENT_TOP_K",
    "GraphDependencyError",
    "GraphResources",
    "assess_reliability_node",
    "await_confirmation_node",
    "calculation_node",
    "clarify_node",
    "compile_graph",
    "create_graph",
    "document_retrieval_node",
    "escalation_or_uncertain_node",
    "execute_action_node",
    "final_response_node",
    "prepare_action_node",
    "proactive_alerts_node",
    "structured_data_node",
    "understand_request",
]
