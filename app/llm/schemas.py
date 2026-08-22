"""Pydantic schemas for untrusted LLM structured output.

These models define the boundary between model-generated JSON and application
logic. They intentionally do not contain trusted authorization, permission, or
confirmation state; those values must come from security modules and UI/agent
state controlled by the application.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


FORBIDDEN_TRUSTED_KEYS: frozenset[str] = frozenset(
    {
        "authorized",
        "confirmed",
        "has_permission",
        "is_authorized",
        "permission_granted",
        "permissions",
        "trusted",
        "user_context",
    }
)
"""Keys that must never be accepted from LLM-generated structured output."""


class IntentType(str, Enum):
    """High-level user intent categories the LLM may classify."""

    DOCUMENT_QUESTION = "document_question"
    STRUCTURED_DATA_QUERY = "structured_data_query"
    CALCULATION = "calculation"
    ACTION_REQUEST = "action_request"
    PROACTIVE_ALERTS = "proactive_alerts"
    CLARIFICATION_NEEDED = "clarification_needed"
    UNSUPPORTED = "unsupported"


class ToolName(str, Enum):
    """Agent tool families the LLM may request."""

    DOCUMENT_SEARCH = "document_search"
    DATA_QUERY = "data_query"
    CALCULATIONS = "calculations"
    ACTION_TOOLS = "action_tools"
    PROACTIVE_DETECTION = "proactive_detection"


class ActionIntentType(str, Enum):
    """State-changing action intents the LLM may propose for preparation."""

    ESCALATION = "escalation"
    TICKET_UPDATE = "ticket_update"
    FOLLOWUP = "followup"


class AnswerDisposition(str, Enum):
    """How the final answer should be handled."""

    ANSWER = "answer"
    ASK_CLARIFYING_QUESTION = "ask_clarifying_question"
    RECOMMEND_ESCALATION = "recommend_escalation"
    CANNOT_ANSWER = "cannot_answer"


class BoundaryModel(BaseModel):
    """Base model for untrusted LLM output schemas."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    forbidden_trusted_keys: ClassVar[frozenset[str]] = FORBIDDEN_TRUSTED_KEYS

    @model_validator(mode="before")
    @classmethod
    def reject_trusted_state_keys(cls, data: Any) -> Any:
        """Reject trusted-state keys anywhere in model-generated output."""

        _reject_forbidden_keys(data)
        return data


class EvidenceReference(BoundaryModel):
    """A model-generated reference to evidence already provided to the LLM."""

    source_id: str = Field(min_length=1, max_length=200)
    source_type: Literal["document", "structured_data", "calculation", "action", "alert"]
    relevance: str | None = Field(default=None, max_length=500)


class IntentClassification(BoundaryModel):
    """LLM output for routing the user request."""

    intent: IntentType
    confidence_label: Literal["high", "medium", "low"] = "medium"
    rationale: str = Field(min_length=1, max_length=1000)
    required_tools: tuple[ToolName, ...] = ()
    referenced_account_id: str | None = Field(default=None, max_length=100)
    referenced_order_id: str | None = Field(default=None, max_length=100)
    referenced_ticket_id: str | None = Field(default=None, max_length=100)
    clarification_question: str | None = Field(default=None, max_length=500)


class ToolCallPlan(BoundaryModel):
    """One proposed safe tool call.

    ``arguments`` may contain ordinary tool inputs, but trusted authorization or
    confirmation fields are rejected recursively.
    """

    tool_name: ToolName
    operation: str = Field(min_length=1, max_length=100)
    arguments: dict[str, Any] = Field(default_factory=dict)
    purpose: str = Field(min_length=1, max_length=500)

    @field_validator("operation")
    @classmethod
    def reject_execute_action_operations(cls, value: str) -> str:
        """Prevent the LLM from planning state-changing execution directly."""

        normalized = value.strip().lower()
        if normalized.startswith("execute"):
            raise ValueError("LLM tool plans may not execute state-changing actions.")
        return value


class ToolPlan(BoundaryModel):
    """LLM-generated plan for the next deterministic tool calls."""

    calls: tuple[ToolCallPlan, ...] = Field(default_factory=tuple, max_length=8)
    needs_tools: bool = True
    plan_summary: str = Field(min_length=1, max_length=1000)


class ActionIntent(BoundaryModel):
    """LLM proposal to prepare a state-changing action."""

    action_type: ActionIntentType
    target_account_id: str | None = Field(default=None, max_length=100)
    target_order_id: str | None = Field(default=None, max_length=100)
    target_ticket_id: str | None = Field(default=None, max_length=100)
    proposed_changes: dict[str, Any] = Field(default_factory=dict)
    reason: str = Field(min_length=1, max_length=1000)
    user_visible_confirmation_summary: str = Field(min_length=1, max_length=1000)


class EscalationRecommendation(BoundaryModel):
    """LLM recommendation that the app may turn into a prepared escalation."""

    should_recommend: bool
    reason: str = Field(min_length=1, max_length=1000)
    suggested_severity: Literal["P1", "P2", "P3"] | None = None
    target_account_id: str | None = Field(default=None, max_length=100)
    target_order_id: str | None = Field(default=None, max_length=100)
    target_ticket_id: str | None = Field(default=None, max_length=100)
    evidence_references: tuple[EvidenceReference, ...] = ()


class AgentAnswer(BoundaryModel):
    """LLM-composed final response text grounded in supplied evidence."""

    disposition: AnswerDisposition
    answer: str = Field(min_length=1, max_length=6000)
    evidence_references: tuple[EvidenceReference, ...] = ()
    limitations: tuple[str, ...] = ()
    recommended_next_steps: tuple[str, ...] = ()

    @field_validator("limitations", "recommended_next_steps")
    @classmethod
    def limit_short_lists(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        """Keep generated lists bounded for UI display."""

        if len(values) > 8:
            raise ValueError("List contains too many items.")
        if any(not value.strip() for value in values):
            raise ValueError("List items must not be empty.")
        return values


def _reject_forbidden_keys(value: Any, *, path: str = "") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            normalized_key = str(key).strip().lower()
            if normalized_key in FORBIDDEN_TRUSTED_KEYS:
                location = path or "root"
                raise ValueError(
                    f"LLM output may not contain trusted-state key {key!r} at {location}."
                )
            child_path = f"{path}.{key}" if path else str(key)
            _reject_forbidden_keys(item, path=child_path)
    elif isinstance(value, list | tuple):
        for index, item in enumerate(value):
            _reject_forbidden_keys(item, path=f"{path}[{index}]")


__all__ = [
    "ActionIntent",
    "ActionIntentType",
    "AgentAnswer",
    "AnswerDisposition",
    "BoundaryModel",
    "EscalationRecommendation",
    "EvidenceReference",
    "FORBIDDEN_TRUSTED_KEYS",
    "IntentClassification",
    "IntentType",
    "ToolCallPlan",
    "ToolName",
    "ToolPlan",
]
