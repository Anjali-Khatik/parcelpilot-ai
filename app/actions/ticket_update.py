"""Safe mocked ticket-update action with confirmation and audit logging."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
import secrets
from typing import Any, Mapping
from uuid import uuid4

from app.data.access_control import ActionType, authorize_action
from app.security.authentication import UserContext


DUCKDB_PATH_ENV = "DUCKDB_PATH"
DEFAULT_ACTION_DB_PATH = Path("data/parcelpilot.duckdb")
ALLOWED_TICKET_UPDATE_FIELDS: frozenset[str] = frozenset(
    {
        "status",
        "assigned_to",
        "severity",
        "subject",
        "description",
    }
)


class TicketUpdateError(Exception):
    """Base class for ticket-update action errors."""


class TicketUpdateValidationError(TicketUpdateError):
    """Raised when a ticket-update draft is invalid."""


class TicketNotFoundError(TicketUpdateError):
    """Raised when execution is attempted without an existing ticket."""


class ConfirmationRequiredError(TicketUpdateError):
    """Raised when execution is attempted without explicit confirmation."""


class TicketUpdatePersistenceError(TicketUpdateError):
    """Raised when mocked ticket-update persistence fails."""


@dataclass(frozen=True, slots=True)
class TicketFieldChange:
    """One allowed ticket field change."""

    field_name: str
    old_value: str | None
    new_value: str | None


@dataclass(frozen=True, slots=True)
class TicketUpdateDraft:
    """Proposed ticket update that has not changed persistent state."""

    update_id: str
    ticket_id: str
    account_id: str
    changes: tuple[TicketFieldChange, ...]
    reason: str
    requested_by: str
    confirmation_token: str

    @property
    def target_record(self) -> Mapping[str, str]:
        """Return minimal target scope for action authorization."""

        return {
            "ticket_id": self.ticket_id,
            "account_id": self.account_id,
        }


@dataclass(frozen=True, slots=True)
class TicketUpdateAuditEntry:
    """Persisted audit entry for one changed ticket field."""

    update_id: str
    ticket_id: str
    account_id: str
    field_name: str
    old_value: str | None
    new_value: str | None
    reason: str
    updated_by: str
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class TicketUpdateRecord:
    """Result of a confirmed mocked ticket update."""

    update_id: str
    ticket_id: str
    account_id: str
    updated_by: str
    updated_at: datetime
    audit_entries: tuple[TicketUpdateAuditEntry, ...]


def prepare_ticket_update(
    *,
    user_context: UserContext,
    ticket_record: Mapping[str, Any] | None,
    updates: Mapping[str, Any],
    reason: str,
) -> TicketUpdateDraft:
    """Validate an existing ticket and propose allowed field changes."""

    ticket_id, account_id = _extract_existing_ticket_identity(ticket_record)
    normalized_reason = _normalize_required_text(reason, "reason")
    changes = _build_field_changes(ticket_record or {}, updates)
    if not changes:
        raise TicketUpdateValidationError("Ticket update requires at least one changed field.")

    return TicketUpdateDraft(
        update_id=f"TUP-{uuid4().hex[:12].upper()}",
        ticket_id=ticket_id,
        account_id=account_id,
        changes=changes,
        reason=normalized_reason,
        requested_by=user_context.user_id,
        confirmation_token=_new_confirmation_token(),
    )


def execute_ticket_update(
    *,
    user_context: UserContext,
    draft: TicketUpdateDraft,
    confirmed: bool = False,
    confirmation_token: str | None = None,
    current_ticket_record: Mapping[str, Any] | None = None,
    db_path: str | Path | None = None,
) -> TicketUpdateRecord:
    """Execute a confirmed mocked ticket update and persist audit entries."""

    _require_confirmation(
        draft=draft,
        confirmed=confirmed,
        confirmation_token=confirmation_token,
    )
    if current_ticket_record is not None:
        ticket_id, account_id = _extract_existing_ticket_identity(current_ticket_record)
        if ticket_id != draft.ticket_id or account_id != draft.account_id:
            raise TicketUpdateValidationError(
                "Current ticket record does not match the prepared update draft."
            )

    authorize_action(user_context, ActionType.UPDATE_TICKET, draft.target_record)

    updated_at = datetime.now(timezone.utc)
    audit_entries = tuple(
        TicketUpdateAuditEntry(
            update_id=draft.update_id,
            ticket_id=draft.ticket_id,
            account_id=draft.account_id,
            field_name=change.field_name,
            old_value=change.old_value,
            new_value=change.new_value,
            reason=draft.reason,
            updated_by=user_context.user_id,
            updated_at=updated_at,
        )
        for change in draft.changes
    )
    _persist_ticket_update(audit_entries, db_path=_resolve_db_path(db_path))
    return TicketUpdateRecord(
        update_id=draft.update_id,
        ticket_id=draft.ticket_id,
        account_id=draft.account_id,
        updated_by=user_context.user_id,
        updated_at=updated_at,
        audit_entries=audit_entries,
    )


def _build_field_changes(
    ticket_record: Mapping[str, Any],
    updates: Mapping[str, Any],
) -> tuple[TicketFieldChange, ...]:
    if not updates:
        raise TicketUpdateValidationError("Ticket update requires fields to update.")

    changes: list[TicketFieldChange] = []
    for field_name, new_value in updates.items():
        normalized_field_name = str(field_name).strip().lower()
        if normalized_field_name not in ALLOWED_TICKET_UPDATE_FIELDS:
            raise TicketUpdateValidationError(
                f"Ticket field is not allowed for updates: {field_name}"
            )

        old_value = _normalize_optional_value(ticket_record.get(normalized_field_name))
        normalized_new_value = _normalize_optional_value(new_value)
        if old_value == normalized_new_value:
            continue

        changes.append(
            TicketFieldChange(
                field_name=normalized_field_name,
                old_value=old_value,
                new_value=normalized_new_value,
            )
        )

    return tuple(changes)


def _persist_ticket_update(
    audit_entries: tuple[TicketUpdateAuditEntry, ...],
    *,
    db_path: str | Path,
) -> None:
    duckdb = _import_duckdb()
    try:
        connection = duckdb.connect(str(db_path))
        try:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS ticket_update_audit (
                    update_id VARCHAR NOT NULL,
                    ticket_id VARCHAR NOT NULL,
                    account_id VARCHAR NOT NULL,
                    field_name VARCHAR NOT NULL,
                    old_value VARCHAR,
                    new_value VARCHAR,
                    reason VARCHAR NOT NULL,
                    updated_by VARCHAR NOT NULL,
                    updated_at TIMESTAMP NOT NULL
                )
                """
            )
            connection.executemany(
                """
                INSERT INTO ticket_update_audit (
                    update_id,
                    ticket_id,
                    account_id,
                    field_name,
                    old_value,
                    new_value,
                    reason,
                    updated_by,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    [
                        entry.update_id,
                        entry.ticket_id,
                        entry.account_id,
                        entry.field_name,
                        entry.old_value,
                        entry.new_value,
                        entry.reason,
                        entry.updated_by,
                        entry.updated_at,
                    ]
                    for entry in audit_entries
                ],
            )
        finally:
            connection.close()
    except Exception as exc:
        raise TicketUpdatePersistenceError("Unable to persist ticket update audit.") from exc


def _extract_existing_ticket_identity(
    ticket_record: Mapping[str, Any] | None,
) -> tuple[str, str]:
    if ticket_record is None:
        raise TicketNotFoundError("Existing ticket record is required.")

    ticket_id = _record_value(ticket_record, "ticket_id")
    account_id = _record_value(ticket_record, "account_id")
    if ticket_id is None or account_id is None:
        raise TicketNotFoundError("Existing ticket record requires ticket_id and account_id.")
    return ticket_id, account_id


def _require_confirmation(
    *,
    draft: TicketUpdateDraft,
    confirmed: bool,
    confirmation_token: str | None,
) -> None:
    if not confirmed or confirmation_token != draft.confirmation_token:
        raise ConfirmationRequiredError(
            "Ticket update execution requires explicit confirmation."
        )


def _normalize_required_text(value: str, field_name: str) -> str:
    normalized = str(value).strip()
    if not normalized:
        raise TicketUpdateValidationError(f"Ticket update {field_name} is required.")
    return normalized


def _normalize_optional_value(value: Any) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip()
    return normalized or None


def _record_value(record: Mapping[str, Any], key: str) -> str | None:
    value = record.get(key)
    if value is None:
        return None
    normalized = str(value).strip()
    return normalized or None


def _new_confirmation_token() -> str:
    return f"confirm-ticket-update-{secrets.token_urlsafe(12)}"


def _resolve_db_path(db_path: str | Path | None) -> str | Path:
    if db_path is not None:
        return db_path
    configured_path = os.getenv(DUCKDB_PATH_ENV, "").strip()
    return configured_path or DEFAULT_ACTION_DB_PATH


def _import_duckdb() -> Any:
    try:
        import duckdb
    except ImportError as exc:
        raise TicketUpdatePersistenceError(
            "duckdb is required to persist ticket update audit entries."
        ) from exc

    return duckdb


__all__ = [
    "ALLOWED_TICKET_UPDATE_FIELDS",
    "DEFAULT_ACTION_DB_PATH",
    "DUCKDB_PATH_ENV",
    "ConfirmationRequiredError",
    "TicketFieldChange",
    "TicketNotFoundError",
    "TicketUpdateAuditEntry",
    "TicketUpdateDraft",
    "TicketUpdateError",
    "TicketUpdatePersistenceError",
    "TicketUpdateRecord",
    "TicketUpdateValidationError",
    "execute_ticket_update",
    "prepare_ticket_update",
]
