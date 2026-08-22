"""Escalation action preparation and confirmed execution."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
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


class EscalationError(Exception):
    """Base class for escalation action errors."""


class EscalationValidationError(EscalationError):
    """Raised when an escalation draft is missing required information."""


class ConfirmationRequiredError(EscalationError):
    """Raised when execution is attempted without explicit confirmation."""


class EscalationPersistenceError(EscalationError):
    """Raised when the mocked escalation action cannot be persisted."""


class EscalationSeverity(str, Enum):
    """Supported escalation severity values."""

    P1 = "P1"
    P2 = "P2"
    P3 = "P3"


class EscalationStatus(str, Enum):
    """Escalation lifecycle status values for mocked persistence."""

    OPEN = "open"


class EscalationTargetType(str, Enum):
    """Supported escalation target categories."""

    ACCOUNT = "account"
    ORDER = "order"
    TICKET = "ticket"


@dataclass(frozen=True, slots=True)
class EscalationDraft:
    """Proposed escalation that has not changed persistent state."""

    escalation_id: str
    target_type: EscalationTargetType
    target_account_id: str | None
    target_order_id: str | None
    target_ticket_id: str | None
    reason: str
    severity: EscalationSeverity
    created_by: str
    confirmation_token: str

    @property
    def target_record(self) -> Mapping[str, str]:
        """Return minimal target scope for action authorization."""

        if self.target_account_id is None:
            return {}
        return {"account_id": self.target_account_id}


@dataclass(frozen=True, slots=True)
class EscalationRecord:
    """Persisted mocked escalation action record."""

    escalation_id: str
    target_type: EscalationTargetType
    target_account_id: str | None
    target_order_id: str | None
    target_ticket_id: str | None
    reason: str
    severity: EscalationSeverity
    created_by: str
    created_at: datetime
    status: EscalationStatus


def prepare_escalation(
    *,
    user_context: UserContext,
    reason: str,
    severity: EscalationSeverity | str,
    target_type: EscalationTargetType | str,
    target_record: Mapping[str, Any] | None = None,
    account_id: str | None = None,
    order_id: str | None = None,
    ticket_id: str | None = None,
) -> EscalationDraft:
    """Validate inputs and create a proposed escalation without persistence."""

    normalized_target_type = _normalize_target_type(target_type)
    normalized_reason = _normalize_required_text(reason, "reason")
    normalized_severity = _normalize_severity(severity)

    target_account_id = _first_present(
        account_id,
        _record_value(target_record, "account_id"),
    )
    target_order_id = _first_present(
        order_id,
        _record_value(target_record, "order_id"),
    )
    target_ticket_id = _first_present(
        ticket_id,
        _record_value(target_record, "ticket_id"),
    )

    _validate_target(
        target_type=normalized_target_type,
        account_id=target_account_id,
        order_id=target_order_id,
        ticket_id=target_ticket_id,
    )

    return EscalationDraft(
        escalation_id=f"ESC-{uuid4().hex[:12].upper()}",
        target_type=normalized_target_type,
        target_account_id=target_account_id,
        target_order_id=target_order_id,
        target_ticket_id=target_ticket_id,
        reason=normalized_reason,
        severity=normalized_severity,
        created_by=user_context.user_id,
        confirmation_token=_new_confirmation_token(),
    )


def execute_escalation(
    *,
    user_context: UserContext,
    draft: EscalationDraft,
    confirmed: bool = False,
    confirmation_token: str | None = None,
    db_path: str | Path | None = None,
) -> EscalationRecord:
    """Execute a confirmed escalation and persist the mocked action record."""

    _require_confirmation(
        draft=draft,
        confirmed=confirmed,
        confirmation_token=confirmation_token,
    )
    authorize_action(user_context, ActionType.CREATE_ESCALATION, draft.target_record)

    record = EscalationRecord(
        escalation_id=draft.escalation_id,
        target_type=draft.target_type,
        target_account_id=draft.target_account_id,
        target_order_id=draft.target_order_id,
        target_ticket_id=draft.target_ticket_id,
        reason=draft.reason,
        severity=draft.severity,
        created_by=user_context.user_id,
        created_at=datetime.now(timezone.utc),
        status=EscalationStatus.OPEN,
    )
    _persist_escalation(record, db_path=_resolve_db_path(db_path))
    return record


def _persist_escalation(record: EscalationRecord, *, db_path: str | Path) -> None:
    duckdb = _import_duckdb()
    try:
        connection = duckdb.connect(str(db_path))
        try:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS escalations (
                    escalation_id VARCHAR PRIMARY KEY,
                    target_type VARCHAR NOT NULL,
                    target_account_id VARCHAR,
                    target_order_id VARCHAR,
                    target_ticket_id VARCHAR,
                    reason VARCHAR NOT NULL,
                    severity VARCHAR NOT NULL,
                    created_by VARCHAR NOT NULL,
                    created_at TIMESTAMP NOT NULL,
                    status VARCHAR NOT NULL
                )
                """
            )
            connection.execute(
                """
                INSERT INTO escalations (
                    escalation_id,
                    target_type,
                    target_account_id,
                    target_order_id,
                    target_ticket_id,
                    reason,
                    severity,
                    created_by,
                    created_at,
                    status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    record.escalation_id,
                    record.target_type.value,
                    record.target_account_id,
                    record.target_order_id,
                    record.target_ticket_id,
                    record.reason,
                    record.severity.value,
                    record.created_by,
                    record.created_at,
                    record.status.value,
                ],
            )
        finally:
            connection.close()
    except Exception as exc:
        raise EscalationPersistenceError("Unable to persist escalation action.") from exc


def _require_confirmation(
    *,
    draft: EscalationDraft,
    confirmed: bool,
    confirmation_token: str | None,
) -> None:
    if not confirmed or confirmation_token != draft.confirmation_token:
        raise ConfirmationRequiredError(
            "Escalation execution requires explicit confirmation."
        )


def _validate_target(
    *,
    target_type: EscalationTargetType,
    account_id: str | None,
    order_id: str | None,
    ticket_id: str | None,
) -> None:
    if account_id is None:
        raise EscalationValidationError("Escalation target requires account_id.")
    if target_type is EscalationTargetType.ORDER and order_id is None:
        raise EscalationValidationError("Order escalation requires order_id.")
    if target_type is EscalationTargetType.TICKET and ticket_id is None:
        raise EscalationValidationError("Ticket escalation requires ticket_id.")


def _normalize_target_type(value: EscalationTargetType | str) -> EscalationTargetType:
    try:
        return value if isinstance(value, EscalationTargetType) else EscalationTargetType(value)
    except ValueError as exc:
        raise EscalationValidationError(f"Unsupported escalation target type: {value}") from exc


def _normalize_severity(value: EscalationSeverity | str) -> EscalationSeverity:
    if isinstance(value, EscalationSeverity):
        return value

    normalized = str(value).strip().upper()
    try:
        return EscalationSeverity(normalized)
    except ValueError as exc:
        raise EscalationValidationError(f"Unsupported escalation severity: {value}") from exc


def _normalize_required_text(value: str, field_name: str) -> str:
    normalized = str(value).strip()
    if not normalized:
        raise EscalationValidationError(f"Escalation {field_name} is required.")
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
    return f"confirm-escalation-{secrets.token_urlsafe(12)}"


def _resolve_db_path(db_path: str | Path | None) -> str | Path:
    if db_path is not None:
        return db_path
    configured_path = os.getenv(DUCKDB_PATH_ENV, "").strip()
    return configured_path or DEFAULT_ACTION_DB_PATH


def _import_duckdb() -> Any:
    try:
        import duckdb
    except ImportError as exc:
        raise EscalationPersistenceError("duckdb is required to persist escalations.") from exc

    return duckdb


__all__ = [
    "DEFAULT_ACTION_DB_PATH",
    "DUCKDB_PATH_ENV",
    "ConfirmationRequiredError",
    "EscalationDraft",
    "EscalationError",
    "EscalationPersistenceError",
    "EscalationRecord",
    "EscalationSeverity",
    "EscalationStatus",
    "EscalationTargetType",
    "EscalationValidationError",
    "execute_escalation",
    "prepare_escalation",
]
