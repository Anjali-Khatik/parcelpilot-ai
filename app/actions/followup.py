"""Follow-up task preparation and confirmed execution."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
import os
from pathlib import Path
import secrets
from typing import Any, Mapping
from uuid import uuid4

from app.data.access_control import ActionType, authorize_action
from app.security.authentication import UserContext


DUCKDB_PATH_ENV = "DUCKDB_PATH"
DEFAULT_ACTION_DB_PATH = Path("data/parcelpilot.duckdb")


class FollowupError(Exception):
    """Base class for follow-up action errors."""


class FollowupValidationError(FollowupError):
    """Raised when a follow-up draft is invalid."""


class ConfirmationRequiredError(FollowupError):
    """Raised when execution is attempted without explicit confirmation."""


class FollowupPersistenceError(FollowupError):
    """Raised when mocked follow-up persistence fails."""


class FollowupStatus(str, Enum):
    """Follow-up lifecycle status values."""

    OPEN = "open"


@dataclass(frozen=True, slots=True)
class FollowupDraft:
    """Proposed follow-up task that has not changed persistent state."""

    followup_id: str
    account_id: str
    ticket_id: str | None
    order_id: str | None
    assigned_team: str
    due_at: datetime
    description: str
    created_by: str
    confirmation_token: str
    reference_time: datetime | None = None

    @property
    def target_record(self) -> Mapping[str, str]:
        """Return minimal target scope for action authorization."""

        return {"account_id": self.account_id}


@dataclass(frozen=True, slots=True)
class FollowupRecord:
    """Persisted mocked follow-up task."""

    followup_id: str
    account_id: str
    ticket_id: str | None
    order_id: str | None
    assigned_team: str
    due_at: datetime
    description: str
    created_by: str
    created_at: datetime
    status: FollowupStatus
    reference_time: datetime | None = None


def prepare_followup(
    *,
    user_context: UserContext,
    account_id: str | None = None,
    ticket_id: str | None = None,
    order_id: str | None = None,
    target_record: Mapping[str, Any] | None = None,
    assigned_team: str,
    description: str,
    due_at: datetime | str | None = None,
    due_in_hours: int | float | None = None,
    reference_time: datetime | None = None,
) -> FollowupDraft:
    """Validate inputs and create a proposed follow-up without persistence."""

    normalized_account_id = _first_present(account_id, _record_value(target_record, "account_id"))
    if normalized_account_id is None:
        raise FollowupValidationError("Follow-up requires account_id.")

    normalized_ticket_id = _first_present(ticket_id, _record_value(target_record, "ticket_id"))
    normalized_order_id = _first_present(order_id, _record_value(target_record, "order_id"))
    normalized_assigned_team = _normalize_required_text(assigned_team, "assigned_team")
    normalized_description = _normalize_required_text(description, "description")
    normalized_due_at = _resolve_due_at(
        due_at=due_at,
        due_in_hours=due_in_hours,
        reference_time=reference_time,
    )

    return FollowupDraft(
        followup_id=f"FUP-{uuid4().hex[:12].upper()}",
        account_id=normalized_account_id,
        ticket_id=normalized_ticket_id,
        order_id=normalized_order_id,
        assigned_team=normalized_assigned_team,
        due_at=normalized_due_at,
        description=normalized_description,
        created_by=user_context.user_id,
        confirmation_token=_new_confirmation_token(),
        reference_time=reference_time,
    )


def execute_followup(
    *,
    user_context: UserContext,
    draft: FollowupDraft,
    confirmed: bool = False,
    confirmation_token: str | None = None,
    db_path: str | Path | None = None,
) -> FollowupRecord:
    """Execute a confirmed follow-up creation and persist the mocked task."""

    _require_confirmation(
        draft=draft,
        confirmed=confirmed,
        confirmation_token=confirmation_token,
    )
    authorize_action(user_context, ActionType.CREATE_FOLLOWUP, draft.target_record)

    record = FollowupRecord(
        followup_id=draft.followup_id,
        account_id=draft.account_id,
        ticket_id=draft.ticket_id,
        order_id=draft.order_id,
        assigned_team=draft.assigned_team,
        due_at=draft.due_at,
        description=draft.description,
        created_by=user_context.user_id,
        created_at=datetime.now(timezone.utc),
        status=FollowupStatus.OPEN,
        reference_time=draft.reference_time,
    )
    _persist_followup(record, db_path=_resolve_db_path(db_path))
    return record


def _persist_followup(record: FollowupRecord, *, db_path: str | Path) -> None:
    duckdb = _import_duckdb()
    try:
        connection = duckdb.connect(str(db_path))
        try:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS followups (
                    followup_id VARCHAR PRIMARY KEY,
                    account_id VARCHAR NOT NULL,
                    ticket_id VARCHAR,
                    order_id VARCHAR,
                    assigned_team VARCHAR NOT NULL,
                    due_at TIMESTAMP NOT NULL,
                    description VARCHAR NOT NULL,
                    created_by VARCHAR NOT NULL,
                    created_at TIMESTAMP NOT NULL,
                    status VARCHAR NOT NULL,
                    reference_time TIMESTAMP
                )
                """
            )
            connection.execute(
                """
                INSERT INTO followups (
                    followup_id,
                    account_id,
                    ticket_id,
                    order_id,
                    assigned_team,
                    due_at,
                    description,
                    created_by,
                    created_at,
                    status,
                    reference_time
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    record.followup_id,
                    record.account_id,
                    record.ticket_id,
                    record.order_id,
                    record.assigned_team,
                    record.due_at,
                    record.description,
                    record.created_by,
                    record.created_at,
                    record.status.value,
                    record.reference_time,
                ],
            )
        finally:
            connection.close()
    except Exception as exc:
        raise FollowupPersistenceError("Unable to persist follow-up task.") from exc


def _resolve_due_at(
    *,
    due_at: datetime | str | None,
    due_in_hours: int | float | None,
    reference_time: datetime | None,
) -> datetime:
    if due_at is not None and due_in_hours is not None:
        raise FollowupValidationError("Provide either due_at or due_in_hours, not both.")
    if due_at is None and due_in_hours is None:
        raise FollowupValidationError("Follow-up requires due_at or due_in_hours.")

    if due_at is not None:
        return _parse_due_at(due_at)

    if due_in_hours is None or due_in_hours <= 0:
        raise FollowupValidationError("due_in_hours must be greater than zero.")

    anchor_time = reference_time or datetime.now(timezone.utc)
    if anchor_time.tzinfo is None:
        anchor_time = anchor_time.replace(tzinfo=timezone.utc)
    return anchor_time + timedelta(hours=float(due_in_hours))


def _parse_due_at(value: datetime | str) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    else:
        text = str(value).strip()
        if not text:
            raise FollowupValidationError("due_at must not be empty.")
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError as exc:
            raise FollowupValidationError("due_at must be an ISO datetime.") from exc

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _require_confirmation(
    *,
    draft: FollowupDraft,
    confirmed: bool,
    confirmation_token: str | None,
) -> None:
    if not confirmed or confirmation_token != draft.confirmation_token:
        raise ConfirmationRequiredError(
            "Follow-up execution requires explicit confirmation."
        )


def _normalize_required_text(value: str, field_name: str) -> str:
    normalized = str(value).strip()
    if not normalized:
        raise FollowupValidationError(f"Follow-up {field_name} is required.")
    return normalized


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


def _new_confirmation_token() -> str:
    return f"confirm-followup-{secrets.token_urlsafe(12)}"


def _resolve_db_path(db_path: str | Path | None) -> str | Path:
    if db_path is not None:
        return db_path
    configured_path = os.getenv(DUCKDB_PATH_ENV, "").strip()
    return configured_path or DEFAULT_ACTION_DB_PATH


def _import_duckdb() -> Any:
    try:
        import duckdb
    except ImportError as exc:
        raise FollowupPersistenceError("duckdb is required to persist follow-ups.") from exc

    return duckdb


__all__ = [
    "DEFAULT_ACTION_DB_PATH",
    "DUCKDB_PATH_ENV",
    "ConfirmationRequiredError",
    "FollowupDraft",
    "FollowupError",
    "FollowupPersistenceError",
    "FollowupRecord",
    "FollowupStatus",
    "FollowupValidationError",
    "execute_followup",
    "prepare_followup",
]
