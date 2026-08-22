"""LangGraph state definitions for ParcelPilot AI Support Copilot.

This module defines shared workflow state only. Graph nodes, routing logic,
authorization checks, and action execution are implemented elsewhere.

Trusted confirmation state must be written by the UI/application layer after an
explicit user confirmation. It must not be copied from LLM-generated tool
arguments.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Annotated, Any, NotRequired, TypedDict

from app.llm.schemas import (
    ActionIntent,
    AgentAnswer,
    EscalationRecommendation,
    IntentClassification,
)
from app.reliability.citation import Citation
from app.reliability.confidence import ConfidenceAssessment
from app.reliability.conflict_resolver import ConflictResolutionResult
from app.reliability.source_priority import SourceAuthorityAssessment
from app.security.authentication import UserContext
from app.tools.action_tools import ActionToolResult, VerifiedActionConfirmation
from app.tools.calculations import CalculationResult
from app.tools.data_query import ToolResult as DataQueryToolResult
from app.tools.document_search import ToolResult as DocumentSearchToolResult
from app.tools.proactive_detection import ProactiveDetectionResult


try:
    from langgraph.graph.message import add_messages
except ImportError:

    def add_messages(
        left: Sequence[Any] | None,
        right: Sequence[Any] | Any | None,
    ) -> list[Any]:
        """Small local fallback matching LangGraph's append-style reducer."""

        existing = list(left or ())
        if right is None:
            return existing
        if isinstance(right, Sequence) and not isinstance(right, str | bytes):
            return [*existing, *right]
        return [*existing, right]


class UserMode(str, Enum):
    """Active application mode for a chat turn."""

    CUSTOMER = "customer"
    INTERNAL = "internal"


class WorkflowPhase(str, Enum):
    """Coarse workflow phase useful for routing and UI display."""

    START = "start"
    INTENT_CLASSIFIED = "intent_classified"
    GATHERING_EVIDENCE = "gathering_evidence"
    ASSESSING_RELIABILITY = "assessing_reliability"
    AWAITING_CONFIRMATION = "awaiting_confirmation"
    ACTION_EXECUTED = "action_executed"
    FINALIZED = "finalized"


@dataclass(frozen=True, slots=True)
class PendingActionState:
    """Prepared action awaiting trusted user confirmation."""

    action_result: ActionToolResult
    action_id: str
    confirmation_prompt: str


@dataclass(frozen=True, slots=True)
class TrustedConfirmationState:
    """Trusted confirmation captured by the application/UI layer."""

    confirmed_action_id: str
    verified_confirmation: VerifiedActionConfirmation


class ParcelPilotAgentState(TypedDict, total=False):
    """Shared state carried between LangGraph nodes."""

    messages: Annotated[list[Any], add_messages]
    user_context: UserContext
    user_mode: UserMode
    workflow_phase: WorkflowPhase

    current_intent: NotRequired[IntentClassification | None]
    identified_account_id: NotRequired[str | None]
    identified_order_id: NotRequired[str | None]
    identified_ticket_id: NotRequired[str | None]

    retrieved_documents: NotRequired[tuple[DocumentSearchToolResult, ...]]
    structured_data_results: NotRequired[tuple[DataQueryToolResult, ...]]
    calculations: NotRequired[tuple[CalculationResult, ...]]
    proactive_alerts: NotRequired[ProactiveDetectionResult | None]

    source_assessments: NotRequired[tuple[SourceAuthorityAssessment, ...]]
    conflicts: NotRequired[ConflictResolutionResult | None]
    confidence_assessment: NotRequired[ConfidenceAssessment | None]
    citations: NotRequired[tuple[Citation, ...]]

    requested_action: NotRequired[ActionIntent | EscalationRecommendation | None]
    pending_action: NotRequired[PendingActionState | None]
    confirmation_required: NotRequired[bool]
    confirmed_action_id: NotRequired[str | None]
    trusted_confirmation: NotRequired[TrustedConfirmationState | None]
    action_result: NotRequired[ActionToolResult | None]
    escalation_recommended: NotRequired[EscalationRecommendation | None]

    final_answer: NotRequired[str | AgentAnswer | None]
    errors: NotRequired[tuple[str, ...]]


def create_initial_state(
    *,
    user_context: UserContext,
    user_mode: UserMode | str,
    messages: Sequence[Any] = (),
) -> ParcelPilotAgentState:
    """Create a minimal starting state for a new graph invocation."""

    normalized_mode = user_mode if isinstance(user_mode, UserMode) else UserMode(user_mode)
    return ParcelPilotAgentState(
        messages=list(messages),
        user_context=user_context,
        user_mode=normalized_mode,
        workflow_phase=WorkflowPhase.START,
        current_intent=None,
        identified_account_id=None,
        identified_order_id=None,
        identified_ticket_id=None,
        retrieved_documents=(),
        structured_data_results=(),
        calculations=(),
        proactive_alerts=None,
        source_assessments=(),
        conflicts=None,
        confidence_assessment=None,
        citations=(),
        requested_action=None,
        pending_action=None,
        confirmation_required=False,
        confirmed_action_id=None,
        trusted_confirmation=None,
        action_result=None,
        escalation_recommended=None,
        final_answer=None,
        errors=(),
    )


__all__ = [
    "ParcelPilotAgentState",
    "PendingActionState",
    "TrustedConfirmationState",
    "UserMode",
    "WorkflowPhase",
    "add_messages",
    "create_initial_state",
]
