"""Agent-facing wrappers for ParcelPilot state-changing actions.

The agent may prepare an action proposal, but execution requires a trusted
confirmation object created by the application/UI state. This module never
accepts a raw ``confirmed=True`` argument from an LLM-callable surface.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

from app.actions.escalation import (
    ConfirmationRequiredError as EscalationConfirmationRequiredError,
    EscalationDraft,
    EscalationError,
    EscalationRecord,
    EscalationSeverity,
    EscalationTargetType,
    execute_escalation,
    prepare_escalation,
)
from app.actions.followup import (
    ConfirmationRequiredError as FollowupConfirmationRequiredError,
    FollowupDraft,
    FollowupError,
    FollowupRecord,
    execute_followup,
    prepare_followup,
)
from app.actions.ticket_update import (
    ConfirmationRequiredError as TicketUpdateConfirmationRequiredError,
    TicketUpdateDraft,
    TicketUpdateError,
    TicketUpdateRecord,
    execute_ticket_update,
    prepare_ticket_update,
)
from app.data.access_control import (
    ACCESS_DENIED_MESSAGE,
    AccessDeniedError,
    ActionType,
    authorize_action,
)
from app.security.authentication import UserContext


class ActionToolStatus(str, Enum):
    """Outcome status for action tool calls."""

    PREPARED = "prepared"
    EXECUTED = "executed"
    CONFIRMATION_REQUIRED = "confirmation_required"
    ACCESS_DENIED = "access_denied"
    VALIDATION_ERROR = "validation_error"
    EXECUTION_ERROR = "execution_error"


class ActionKind(str, Enum):
    """Supported state-changing action families."""

    ESCALATION = "escalation"
    TICKET_UPDATE = "ticket_update"
    FOLLOWUP = "followup"


@dataclass(frozen=True, slots=True)
class VerifiedActionConfirmation:
    """Trusted confirmation state produced by the application/UI layer.

    Do not expose construction of this object as an LLM-callable tool. The
    LangGraph/UI layer should create it only after the user explicitly confirms
    the exact prepared draft.
    """

    action_kind: ActionKind
    draft_id: str
    confirmation_token: str
    confirmed_by: str
    confirmed_at: datetime


@dataclass(frozen=True, slots=True)
class ActionToolResult:
    """Typed result returned by action tool wrappers."""

    action_kind: ActionKind
    status: ActionToolStatus
    draft: EscalationDraft | TicketUpdateDraft | FollowupDraft | None = None
    record: EscalationRecord | TicketUpdateRecord | FollowupRecord | None = None
    message: str | None = None
    confirmation_required: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


def prepare_escalation_tool(
    *,
    user_context: UserContext,
    reason: str,
    severity: EscalationSeverity | str,
    target_type: EscalationTargetType | str,
    target_record: Mapping[str, Any] | None = None,
    account_id: str | None = None,
    order_id: str | None = None,
    ticket_id: str | None = None,
) -> ActionToolResult:
    """Prepare an escalation proposal without mutating state."""

    target_scope = _target_scope(account_id=account_id, target_record=target_record)
    authorization = _authorize_or_result(
        ActionKind.ESCALATION,
        user_context,
        ActionType.CREATE_ESCALATION,
        target_scope,
    )
    if authorization is not None:
        return authorization

    try:
        draft = prepare_escalation(
            user_context=user_context,
            reason=reason,
            severity=severity,
            target_type=target_type,
            target_record=target_record,
            account_id=account_id,
            order_id=order_id,
            ticket_id=ticket_id,
        )
    except EscalationError as exc:
        return _validation_error(ActionKind.ESCALATION, exc)

    return _prepared(ActionKind.ESCALATION, draft, draft_id=draft.escalation_id)


def execute_escalation_tool(
    *,
    user_context: UserContext,
    draft: EscalationDraft,
    confirmation: VerifiedActionConfirmation | None,
    db_path: str | Path | None = None,
) -> ActionToolResult:
    """Execute a prepared escalation only with trusted confirmation state."""

    confirmation_result = _require_verified_confirmation(
        ActionKind.ESCALATION,
        draft_id=draft.escalation_id,
        user_context=user_context,
        confirmation=confirmation,
    )
    if confirmation_result is not None:
        return confirmation_result

    try:
        record = execute_escalation(
            user_context=user_context,
            draft=draft,
            confirmed=True,
            confirmation_token=confirmation.confirmation_token,
            db_path=db_path,
        )
    except EscalationConfirmationRequiredError as exc:
        return _confirmation_required(ActionKind.ESCALATION, str(exc))
    except AccessDeniedError:
        return _access_denied(ActionKind.ESCALATION)
    except EscalationError as exc:
        return _execution_error(ActionKind.ESCALATION, exc)

    return _executed(ActionKind.ESCALATION, record, record_id=record.escalation_id)


def prepare_ticket_update_tool(
    *,
    user_context: UserContext,
    ticket_record: Mapping[str, Any] | None,
    updates: Mapping[str, Any],
    reason: str,
) -> ActionToolResult:
    """Prepare a ticket update proposal without mutating state."""

    authorization = _authorize_or_result(
        ActionKind.TICKET_UPDATE,
        user_context,
        ActionType.UPDATE_TICKET,
        ticket_record,
    )
    if authorization is not None:
        return authorization

    try:
        draft = prepare_ticket_update(
            user_context=user_context,
            ticket_record=ticket_record,
            updates=updates,
            reason=reason,
        )
    except TicketUpdateError as exc:
        return _validation_error(ActionKind.TICKET_UPDATE, exc)

    return _prepared(ActionKind.TICKET_UPDATE, draft, draft_id=draft.update_id)


def execute_ticket_update_tool(
    *,
    user_context: UserContext,
    draft: TicketUpdateDraft,
    confirmation: VerifiedActionConfirmation | None,
    current_ticket_record: Mapping[str, Any] | None = None,
    db_path: str | Path | None = None,
) -> ActionToolResult:
    """Execute a prepared ticket update only with trusted confirmation state."""

    confirmation_result = _require_verified_confirmation(
        ActionKind.TICKET_UPDATE,
        draft_id=draft.update_id,
        user_context=user_context,
        confirmation=confirmation,
    )
    if confirmation_result is not None:
        return confirmation_result

    try:
        record = execute_ticket_update(
            user_context=user_context,
            draft=draft,
            confirmed=True,
            confirmation_token=confirmation.confirmation_token,
            current_ticket_record=current_ticket_record,
            db_path=db_path,
        )
    except TicketUpdateConfirmationRequiredError as exc:
        return _confirmation_required(ActionKind.TICKET_UPDATE, str(exc))
    except AccessDeniedError:
        return _access_denied(ActionKind.TICKET_UPDATE)
    except TicketUpdateError as exc:
        return _execution_error(ActionKind.TICKET_UPDATE, exc)

    return _executed(ActionKind.TICKET_UPDATE, record, record_id=record.update_id)


def prepare_followup_tool(
    *,
    user_context: UserContext,
    assigned_team: str,
    description: str,
    account_id: str | None = None,
    ticket_id: str | None = None,
    order_id: str | None = None,
    target_record: Mapping[str, Any] | None = None,
    due_at: datetime | str | None = None,
    due_in_hours: int | float | None = None,
    reference_time: datetime | None = None,
) -> ActionToolResult:
    """Prepare a follow-up task proposal without mutating state."""

    target_scope = _target_scope(account_id=account_id, target_record=target_record)
    authorization = _authorize_or_result(
        ActionKind.FOLLOWUP,
        user_context,
        ActionType.CREATE_FOLLOWUP,
        target_scope,
    )
    if authorization is not None:
        return authorization

    try:
        draft = prepare_followup(
            user_context=user_context,
            account_id=account_id,
            ticket_id=ticket_id,
            order_id=order_id,
            target_record=target_record,
            assigned_team=assigned_team,
            description=description,
            due_at=due_at,
            due_in_hours=due_in_hours,
            reference_time=reference_time,
        )
    except FollowupError as exc:
        return _validation_error(ActionKind.FOLLOWUP, exc)

    return _prepared(ActionKind.FOLLOWUP, draft, draft_id=draft.followup_id)


def execute_followup_tool(
    *,
    user_context: UserContext,
    draft: FollowupDraft,
    confirmation: VerifiedActionConfirmation | None,
    db_path: str | Path | None = None,
) -> ActionToolResult:
    """Execute a prepared follow-up only with trusted confirmation state."""

    confirmation_result = _require_verified_confirmation(
        ActionKind.FOLLOWUP,
        draft_id=draft.followup_id,
        user_context=user_context,
        confirmation=confirmation,
    )
    if confirmation_result is not None:
        return confirmation_result

    try:
        record = execute_followup(
            user_context=user_context,
            draft=draft,
            confirmed=True,
            confirmation_token=confirmation.confirmation_token,
            db_path=db_path,
        )
    except FollowupConfirmationRequiredError as exc:
        return _confirmation_required(ActionKind.FOLLOWUP, str(exc))
    except AccessDeniedError:
        return _access_denied(ActionKind.FOLLOWUP)
    except FollowupError as exc:
        return _execution_error(ActionKind.FOLLOWUP, exc)

    return _executed(ActionKind.FOLLOWUP, record, record_id=record.followup_id)


def _authorize_or_result(
    action_kind: ActionKind,
    user_context: UserContext,
    action_type: ActionType,
    target_record: Mapping[str, Any] | None,
) -> ActionToolResult | None:
    try:
        authorize_action(user_context, action_type, target_record)
    except AccessDeniedError:
        return _access_denied(action_kind)
    return None


def _require_verified_confirmation(
    action_kind: ActionKind,
    *,
    draft_id: str,
    user_context: UserContext,
    confirmation: VerifiedActionConfirmation | None,
) -> ActionToolResult | None:
    if confirmation is None:
        return _confirmation_required(
            action_kind,
            "Execution requires explicit user confirmation from trusted application state.",
        )
    if confirmation.action_kind is not action_kind or confirmation.draft_id != draft_id:
        return _confirmation_required(
            action_kind,
            "Confirmation does not match the prepared action draft.",
        )
    if confirmation.confirmed_by != user_context.user_id:
        return _confirmation_required(
            action_kind,
            "Confirmation user does not match the executing user.",
        )
    return None


def _target_scope(
    *,
    account_id: str | None,
    target_record: Mapping[str, Any] | None,
) -> Mapping[str, str] | None:
    normalized_account_id = _first_present(account_id, _record_value(target_record, "account_id"))
    if normalized_account_id is None:
        return None
    return {"account_id": normalized_account_id}


def _record_value(record: Mapping[str, Any] | None, key: str) -> str | None:
    if record is None:
        return None
    value = record.get(key)
    if value is None:
        return None
    normalized = str(value).strip()
    return normalized or None


def _first_present(*values: str | None) -> str | None:
    for value in values:
        if value is not None and value.strip():
            return value.strip()
    return None


def _prepared(
    action_kind: ActionKind,
    draft: EscalationDraft | TicketUpdateDraft | FollowupDraft,
    *,
    draft_id: str,
) -> ActionToolResult:
    return ActionToolResult(
        action_kind=action_kind,
        status=ActionToolStatus.PREPARED,
        draft=draft,
        message="Action prepared. Explicit confirmation is required before execution.",
        confirmation_required=True,
        metadata={"draft_id": draft_id},
    )


def _executed(
    action_kind: ActionKind,
    record: EscalationRecord | TicketUpdateRecord | FollowupRecord,
    *,
    record_id: str,
) -> ActionToolResult:
    return ActionToolResult(
        action_kind=action_kind,
        status=ActionToolStatus.EXECUTED,
        record=record,
        message="Action executed after verified confirmation.",
        metadata={"record_id": record_id},
    )


def _confirmation_required(action_kind: ActionKind, message: str) -> ActionToolResult:
    return ActionToolResult(
        action_kind=action_kind,
        status=ActionToolStatus.CONFIRMATION_REQUIRED,
        message=message,
        confirmation_required=True,
    )


def _access_denied(action_kind: ActionKind) -> ActionToolResult:
    return ActionToolResult(
        action_kind=action_kind,
        status=ActionToolStatus.ACCESS_DENIED,
        message=ACCESS_DENIED_MESSAGE,
    )


def _validation_error(action_kind: ActionKind, error: Exception) -> ActionToolResult:
    return ActionToolResult(
        action_kind=action_kind,
        status=ActionToolStatus.VALIDATION_ERROR,
        message=str(error),
    )


def _execution_error(action_kind: ActionKind, error: Exception) -> ActionToolResult:
    return ActionToolResult(
        action_kind=action_kind,
        status=ActionToolStatus.EXECUTION_ERROR,
        message=str(error),
    )


__all__ = [
    "ActionKind",
    "ActionToolResult",
    "ActionToolStatus",
    "VerifiedActionConfirmation",
    "execute_escalation_tool",
    "execute_followup_tool",
    "execute_ticket_update_tool",
    "prepare_escalation_tool",
    "prepare_followup_tool",
    "prepare_ticket_update_tool",
]
