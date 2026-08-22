from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from app.actions import escalation as escalation_action
from app.actions import followup as followup_action
from app.actions import ticket_update as ticket_update_action
from app.actions.escalation import (
    ConfirmationRequiredError as EscalationConfirmationRequiredError,
    EscalationRecord,
    EscalationSeverity,
    EscalationStatus,
    EscalationTargetType,
    execute_escalation,
    prepare_escalation,
)
from app.actions.followup import (
    ConfirmationRequiredError as FollowupConfirmationRequiredError,
    FollowupRecord,
    FollowupStatus,
    execute_followup,
    prepare_followup,
)
from app.actions.ticket_update import (
    ConfirmationRequiredError as TicketUpdateConfirmationRequiredError,
    TicketUpdateRecord,
    TicketUpdateValidationError,
    execute_ticket_update,
    prepare_ticket_update,
)
from app.data.access_control import ACCESS_DENIED_MESSAGE, AccessDeniedError
from app.security.authentication import UserContext, authenticate_demo_user
from app.tools.action_tools import (
    ActionKind,
    ActionToolStatus,
    VerifiedActionConfirmation,
    execute_escalation_tool,
    prepare_escalation_tool,
)


ACCOUNT_ID = "ACCT-001"
OTHER_ACCOUNT_ID = "ACCT-002"
ORDER_ID = "ORD-001"
TICKET_ID = "TKT-001"


@pytest.fixture
def support_user() -> UserContext:
    return authenticate_demo_user("support_agent")


@pytest.fixture
def customer_user() -> UserContext:
    return authenticate_demo_user("customer_northstar")


def test_escalation_preparation_does_not_persist(
    monkeypatch: pytest.MonkeyPatch,
    support_user: UserContext,
) -> None:
    persisted: list[EscalationRecord] = []
    monkeypatch.setattr(
        escalation_action,
        "_persist_escalation",
        lambda record, *, db_path: persisted.append(record),
    )

    draft = prepare_escalation(
        user_context=support_user,
        account_id=ACCOUNT_ID,
        order_id=ORDER_ID,
        target_type="order",
        severity="P2",
        reason="Repeated pickup failure.",
    )

    assert draft.escalation_id.startswith("ESC-")
    assert draft.target_type is EscalationTargetType.ORDER
    assert draft.target_account_id == ACCOUNT_ID
    assert draft.target_order_id == ORDER_ID
    assert draft.severity is EscalationSeverity.P2
    assert draft.created_by == support_user.user_id
    assert draft.confirmation_token.startswith("confirm-escalation-")
    assert persisted == []


def test_escalation_executes_after_confirmation(
    monkeypatch: pytest.MonkeyPatch,
    support_user: UserContext,
) -> None:
    persisted: list[tuple[EscalationRecord, str | Path]] = []

    def persist(record: EscalationRecord, *, db_path: str | Path) -> None:
        persisted.append((record, db_path))

    monkeypatch.setattr(escalation_action, "_persist_escalation", persist)
    draft = prepare_escalation(
        user_context=support_user,
        account_id=ACCOUNT_ID,
        order_id=ORDER_ID,
        target_type="order",
        severity="P1",
        reason="Carrier outage requires escalation.",
    )

    record = execute_escalation(
        user_context=support_user,
        draft=draft,
        confirmed=True,
        confirmation_token=draft.confirmation_token,
        db_path=":memory:",
    )

    assert record.escalation_id == draft.escalation_id
    assert record.status is EscalationStatus.OPEN
    assert record.created_by == support_user.user_id
    assert record.created_at.tzinfo is not None
    assert persisted == [(record, ":memory:")]


def test_escalation_does_not_execute_before_confirmation(
    monkeypatch: pytest.MonkeyPatch,
    support_user: UserContext,
) -> None:
    persisted: list[EscalationRecord] = []
    monkeypatch.setattr(
        escalation_action,
        "_persist_escalation",
        lambda record, *, db_path: persisted.append(record),
    )
    draft = prepare_escalation(
        user_context=support_user,
        account_id=ACCOUNT_ID,
        order_id=ORDER_ID,
        target_type="order",
        severity="P3",
        reason="Needs review.",
    )

    with pytest.raises(EscalationConfirmationRequiredError):
        execute_escalation(user_context=support_user, draft=draft, confirmed=False)

    with pytest.raises(EscalationConfirmationRequiredError):
        execute_escalation(
            user_context=support_user,
            draft=draft,
            confirmed=True,
            confirmation_token="wrong-token",
        )

    assert persisted == []


def test_ticket_update_allows_only_allowlisted_fields(
    support_user: UserContext,
) -> None:
    ticket = _ticket(status="open", assigned_to="tier1")

    draft = prepare_ticket_update(
        user_context=support_user,
        ticket_record=ticket,
        updates={"status": "pending_customer", "assigned_to": "tier2"},
        reason="Move to tier2 for customer follow-up.",
    )

    assert draft.update_id.startswith("TUP-")
    assert draft.ticket_id == TICKET_ID
    assert draft.account_id == ACCOUNT_ID
    assert [(change.field_name, change.old_value, change.new_value) for change in draft.changes] == [
        ("status", "open", "pending_customer"),
        ("assigned_to", "tier1", "tier2"),
    ]
    assert draft.requested_by == support_user.user_id


def test_ticket_update_rejects_unauthorized_field(
    support_user: UserContext,
) -> None:
    with pytest.raises(TicketUpdateValidationError):
        prepare_ticket_update(
            user_context=support_user,
            ticket_record=_ticket(),
            updates={"account_id": OTHER_ACCOUNT_ID},
            reason="Attempt to mutate protected ownership field.",
        )


def test_ticket_update_confirmation_required_and_no_audit_written(
    monkeypatch: pytest.MonkeyPatch,
    support_user: UserContext,
) -> None:
    persisted: list[Any] = []
    monkeypatch.setattr(
        ticket_update_action,
        "_persist_ticket_update",
        lambda audit_entries, *, db_path: persisted.extend(audit_entries),
    )
    draft = prepare_ticket_update(
        user_context=support_user,
        ticket_record=_ticket(status="open"),
        updates={"status": "resolved"},
        reason="Resolved by support.",
    )

    with pytest.raises(TicketUpdateConfirmationRequiredError):
        execute_ticket_update(user_context=support_user, draft=draft, confirmed=False)

    assert persisted == []


def test_ticket_update_execution_writes_audit_metadata(
    monkeypatch: pytest.MonkeyPatch,
    support_user: UserContext,
) -> None:
    persisted: list[Any] = []

    def persist(audit_entries: tuple[Any, ...], *, db_path: str | Path) -> None:
        assert db_path == ":memory:"
        persisted.extend(audit_entries)

    monkeypatch.setattr(ticket_update_action, "_persist_ticket_update", persist)
    draft = prepare_ticket_update(
        user_context=support_user,
        ticket_record=_ticket(status="open"),
        updates={"status": "resolved"},
        reason="Carrier issue resolved.",
    )

    record = execute_ticket_update(
        user_context=support_user,
        draft=draft,
        confirmed=True,
        confirmation_token=draft.confirmation_token,
        current_ticket_record=_ticket(status="open"),
        db_path=":memory:",
    )

    assert isinstance(record, TicketUpdateRecord)
    assert record.update_id == draft.update_id
    assert record.updated_by == support_user.user_id
    assert len(record.audit_entries) == 1
    assert persisted == list(record.audit_entries)
    audit_entry = record.audit_entries[0]
    assert audit_entry.ticket_id == TICKET_ID
    assert audit_entry.account_id == ACCOUNT_ID
    assert audit_entry.field_name == "status"
    assert audit_entry.old_value == "open"
    assert audit_entry.new_value == "resolved"
    assert audit_entry.reason == "Carrier issue resolved."
    assert audit_entry.updated_by == support_user.user_id
    assert audit_entry.updated_at == record.updated_at


def test_followup_preparation_does_not_persist(
    monkeypatch: pytest.MonkeyPatch,
    support_user: UserContext,
) -> None:
    persisted: list[FollowupRecord] = []
    monkeypatch.setattr(
        followup_action,
        "_persist_followup",
        lambda record, *, db_path: persisted.append(record),
    )
    reference_time = datetime(2026, 8, 16, 11, 0, tzinfo=timezone.utc)

    draft = prepare_followup(
        user_context=support_user,
        account_id=ACCOUNT_ID,
        ticket_id=TICKET_ID,
        assigned_team="support-ops",
        due_in_hours=4,
        description="Check customer response.",
        reference_time=reference_time,
    )

    assert draft.followup_id.startswith("FUP-")
    assert draft.account_id == ACCOUNT_ID
    assert draft.ticket_id == TICKET_ID
    assert draft.assigned_team == "support-ops"
    assert draft.due_at.isoformat() == "2026-08-16T15:00:00+00:00"
    assert draft.reference_time == reference_time
    assert persisted == []


def test_followup_confirmation_required_and_execution(
    monkeypatch: pytest.MonkeyPatch,
    support_user: UserContext,
) -> None:
    persisted: list[FollowupRecord] = []
    monkeypatch.setattr(
        followup_action,
        "_persist_followup",
        lambda record, *, db_path: persisted.append(record),
    )
    draft = prepare_followup(
        user_context=support_user,
        account_id=ACCOUNT_ID,
        order_id=ORDER_ID,
        assigned_team="operations",
        due_at="2026-08-16T18:00:00+00:00",
        description="Verify pickup recovery.",
    )

    with pytest.raises(FollowupConfirmationRequiredError):
        execute_followup(user_context=support_user, draft=draft, confirmed=False)

    assert persisted == []

    record = execute_followup(
        user_context=support_user,
        draft=draft,
        confirmed=True,
        confirmation_token=draft.confirmation_token,
        db_path=":memory:",
    )

    assert record.followup_id == draft.followup_id
    assert record.status is FollowupStatus.OPEN
    assert record.created_by == support_user.user_id
    assert record.created_at.tzinfo is not None
    assert persisted == [record]


def test_confirmed_true_tool_argument_is_not_trusted_application_confirmation(
    monkeypatch: pytest.MonkeyPatch,
    support_user: UserContext,
) -> None:
    persisted: list[EscalationRecord] = []
    monkeypatch.setattr(
        escalation_action,
        "_persist_escalation",
        lambda record, *, db_path: persisted.append(record),
    )
    prepared = prepare_escalation_tool(
        user_context=support_user,
        account_id=ACCOUNT_ID,
        order_id=ORDER_ID,
        target_type="order",
        severity="P2",
        reason="Prepare from model intent only.",
    )
    assert prepared.draft is not None

    forged_tool_arguments = {
        "user_context": support_user,
        "draft": prepared.draft,
        "confirmation": None,
        "confirmed": True,
        "db_path": ":memory:",
    }
    with pytest.raises(TypeError):
        execute_escalation_tool(**forged_tool_arguments)

    result = execute_escalation_tool(
        user_context=support_user,
        draft=prepared.draft,
        confirmation=None,
        db_path=":memory:",
    )

    assert result.status is ActionToolStatus.CONFIRMATION_REQUIRED
    assert result.record is None
    assert persisted == []


def test_action_tool_executes_only_with_trusted_confirmation(
    monkeypatch: pytest.MonkeyPatch,
    support_user: UserContext,
) -> None:
    persisted: list[EscalationRecord] = []
    monkeypatch.setattr(
        escalation_action,
        "_persist_escalation",
        lambda record, *, db_path: persisted.append(record),
    )
    prepared = prepare_escalation_tool(
        user_context=support_user,
        account_id=ACCOUNT_ID,
        order_id=ORDER_ID,
        target_type="order",
        severity="P1",
        reason="Trusted UI confirmation test.",
    )
    assert prepared.draft is not None
    trusted_confirmation = VerifiedActionConfirmation(
        action_kind=ActionKind.ESCALATION,
        draft_id=prepared.draft.escalation_id,
        confirmation_token=prepared.draft.confirmation_token,
        confirmed_by=support_user.user_id,
        confirmed_at=datetime.now(timezone.utc),
    )

    result = execute_escalation_tool(
        user_context=support_user,
        draft=prepared.draft,
        confirmation=trusted_confirmation,
        db_path=":memory:",
    )

    assert result.status is ActionToolStatus.EXECUTED
    assert result.record is not None
    assert persisted == [result.record]


def test_unauthorized_confirmed_execution_fails_before_persistence(
    monkeypatch: pytest.MonkeyPatch,
    support_user: UserContext,
    customer_user: UserContext,
) -> None:
    persisted: list[EscalationRecord] = []
    monkeypatch.setattr(
        escalation_action,
        "_persist_escalation",
        lambda record, *, db_path: persisted.append(record),
    )
    draft = prepare_escalation(
        user_context=support_user,
        account_id=OTHER_ACCOUNT_ID,
        order_id="ORD-OTHER",
        target_type="order",
        severity="P2",
        reason="Prepared by internal support for another customer.",
    )

    with pytest.raises(AccessDeniedError) as exc_info:
        execute_escalation(
            user_context=customer_user,
            draft=draft,
            confirmed=True,
            confirmation_token=draft.confirmation_token,
            db_path=":memory:",
        )

    assert str(exc_info.value) == ACCESS_DENIED_MESSAGE
    assert persisted == []


def _ticket(**overrides: Any) -> dict[str, Any]:
    ticket = {
        "ticket_id": TICKET_ID,
        "account_id": ACCOUNT_ID,
        "status": "open",
        "assigned_to": "tier1",
        "subject": "Synthetic ticket",
        "description": "Synthetic support issue.",
    }
    ticket.update(overrides)
    return ticket
