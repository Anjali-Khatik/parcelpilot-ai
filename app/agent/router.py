"""Deterministic routing helpers for the ParcelPilot LangGraph workflow.

Routers translate validated state into an allowlisted route label. They do not
execute tools, query storage, call LLMs, or trust arbitrary free-form strings as
node names.
"""

from __future__ import annotations

from enum import Enum

from app.agent.state import ParcelPilotAgentState
from app.llm.schemas import IntentType, ToolName
from app.reliability.confidence import ConfidenceAssessment
from app.tools.action_tools import ActionToolStatus


class Route(str, Enum):
    """Allowlisted graph routes returned by router helpers."""

    CLASSIFY_INTENT = "classify_intent"
    DOCUMENT_RETRIEVAL = "document_retrieval"
    STRUCTURED_DATA = "structured_data"
    CALCULATION = "calculation"
    MULTI_TOOL = "multi_tool"
    PREPARE_ACTION = "prepare_action"
    AWAIT_CONFIRMATION = "await_confirmation"
    EXECUTE_ACTION = "execute_action"
    PROACTIVE_ALERTS = "proactive_alerts"
    ASSESS_CONFIDENCE = "assess_confidence"
    ESCALATE_OR_UNCERTAIN = "escalate_or_uncertain"
    CLARIFY = "clarify"
    FINAL_RESPONSE = "final_response"


INTENT_TO_ROUTE: dict[IntentType, Route] = {
    IntentType.DOCUMENT_QUESTION: Route.DOCUMENT_RETRIEVAL,
    IntentType.STRUCTURED_DATA_QUERY: Route.STRUCTURED_DATA,
    IntentType.CALCULATION: Route.CALCULATION,
    IntentType.ACTION_REQUEST: Route.PREPARE_ACTION,
    IntentType.PROACTIVE_ALERTS: Route.PROACTIVE_ALERTS,
    IntentType.CLARIFICATION_NEEDED: Route.CLARIFY,
    IntentType.UNSUPPORTED: Route.ESCALATE_OR_UNCERTAIN,
}
"""Allowlisted mapping from validated intent enum to route."""


TOOL_TO_ROUTE: dict[ToolName, Route] = {
    ToolName.DOCUMENT_SEARCH: Route.DOCUMENT_RETRIEVAL,
    ToolName.DATA_QUERY: Route.STRUCTURED_DATA,
    ToolName.CALCULATIONS: Route.CALCULATION,
    ToolName.ACTION_TOOLS: Route.PREPARE_ACTION,
    ToolName.PROACTIVE_DETECTION: Route.PROACTIVE_ALERTS,
}
"""Allowlisted mapping from validated tool enum to route."""


def route_after_intent(state: ParcelPilotAgentState) -> str:
    """Route after intent classification."""

    intent = state.get("current_intent")
    if intent is None:
        return Route.CLARIFY.value

    required_tools = tuple(intent.required_tools)
    if len(required_tools) > 1:
        return Route.MULTI_TOOL.value
    if len(required_tools) == 1:
        return TOOL_TO_ROUTE[required_tools[0]].value

    return INTENT_TO_ROUTE[intent.intent].value


def route_after_tools(state: ParcelPilotAgentState) -> str:
    """Route after evidence/tool collection."""

    if state.get("pending_action") is not None or state.get("confirmation_required"):
        return Route.AWAIT_CONFIRMATION.value

    intent = state.get("current_intent")
    if intent is not None and intent.intent is IntentType.ACTION_REQUEST:
        return Route.PREPARE_ACTION.value

    if _has_any_evidence(state):
        return Route.ASSESS_CONFIDENCE.value

    if intent is not None and intent.intent is IntentType.CLARIFICATION_NEEDED:
        return Route.CLARIFY.value

    return Route.FINAL_RESPONSE.value


def route_after_confidence(state: ParcelPilotAgentState) -> str:
    """Route after deterministic confidence assessment."""

    confidence = state.get("confidence_assessment")
    if confidence is None:
        return Route.ESCALATE_OR_UNCERTAIN.value

    if _should_escalate(confidence):
        return Route.ESCALATE_OR_UNCERTAIN.value

    if confidence.can_answer:
        return Route.FINAL_RESPONSE.value

    return Route.CLARIFY.value


def route_after_action_preparation(state: ParcelPilotAgentState) -> str:
    """Route after preparing a state-changing action."""

    action_result = _latest_action_result(state)
    if action_result is None:
        return Route.ESCALATE_OR_UNCERTAIN.value

    if action_result.status is ActionToolStatus.PREPARED or action_result.confirmation_required:
        return Route.AWAIT_CONFIRMATION.value
    if action_result.status is ActionToolStatus.EXECUTED:
        return Route.FINAL_RESPONSE.value
    if action_result.status is ActionToolStatus.ACCESS_DENIED:
        return Route.FINAL_RESPONSE.value
    if action_result.status in {
        ActionToolStatus.VALIDATION_ERROR,
        ActionToolStatus.EXECUTION_ERROR,
    }:
        return Route.ESCALATE_OR_UNCERTAIN.value

    return Route.AWAIT_CONFIRMATION.value


def route_after_confirmation(state: ParcelPilotAgentState) -> str:
    """Route after UI/application confirmation state is checked."""

    pending_action = state.get("pending_action")
    trusted_confirmation = state.get("trusted_confirmation")
    confirmed_action_id = state.get("confirmed_action_id")

    if pending_action is None:
        return Route.FINAL_RESPONSE.value

    if trusted_confirmation is not None:
        if trusted_confirmation.confirmed_action_id == pending_action.action_id:
            return Route.EXECUTE_ACTION.value
        return Route.AWAIT_CONFIRMATION.value

    if confirmed_action_id and confirmed_action_id == pending_action.action_id:
        return Route.EXECUTE_ACTION.value

    return Route.AWAIT_CONFIRMATION.value


def route_after_action_execution(state: ParcelPilotAgentState) -> str:
    """Route after attempting action execution."""

    action_result = state.get("action_result")
    if action_result is None:
        return Route.ESCALATE_OR_UNCERTAIN.value

    if action_result.status is ActionToolStatus.EXECUTED:
        return Route.FINAL_RESPONSE.value
    if action_result.status is ActionToolStatus.CONFIRMATION_REQUIRED:
        return Route.AWAIT_CONFIRMATION.value
    if action_result.status is ActionToolStatus.ACCESS_DENIED:
        return Route.FINAL_RESPONSE.value

    return Route.ESCALATE_OR_UNCERTAIN.value


def route_after_multi_tool(state: ParcelPilotAgentState) -> str:
    """Choose the next deterministic tool route from required tool order."""

    intent = state.get("current_intent")
    if intent is None or not intent.required_tools:
        return Route.ASSESS_CONFIDENCE.value

    for tool_name in intent.required_tools:
        if _tool_still_needed(state, tool_name):
            return TOOL_TO_ROUTE[tool_name].value

    if intent.intent is IntentType.ACTION_REQUEST:
        return Route.PREPARE_ACTION.value

    return Route.ASSESS_CONFIDENCE.value


def _tool_still_needed(state: ParcelPilotAgentState, tool_name: ToolName) -> bool:
    if tool_name is ToolName.DOCUMENT_SEARCH:
        return not state.get("retrieved_documents")
    if tool_name is ToolName.DATA_QUERY:
        return not state.get("structured_data_results")
    if tool_name is ToolName.CALCULATIONS:
        return not state.get("calculations")
    if tool_name is ToolName.ACTION_TOOLS:
        return state.get("pending_action") is None and state.get("action_result") is None
    if tool_name is ToolName.PROACTIVE_DETECTION:
        return state.get("proactive_alerts") is None
    return False


def _has_any_evidence(state: ParcelPilotAgentState) -> bool:
    return bool(
        state.get("retrieved_documents")
        or state.get("structured_data_results")
        or state.get("calculations")
        or state.get("proactive_alerts")
        or state.get("source_assessments")
    )


def _should_escalate(confidence: ConfidenceAssessment) -> bool:
    return confidence.should_escalate or not confidence.can_answer


def _latest_action_result(state: ParcelPilotAgentState):
    pending_action = state.get("pending_action")
    if pending_action is not None:
        return pending_action.action_result
    return state.get("action_result")


__all__ = [
    "INTENT_TO_ROUTE",
    "TOOL_TO_ROUTE",
    "Route",
    "route_after_action_execution",
    "route_after_action_preparation",
    "route_after_confidence",
    "route_after_confirmation",
    "route_after_intent",
    "route_after_multi_tool",
    "route_after_tools",
]
