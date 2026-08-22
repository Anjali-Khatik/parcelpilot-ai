"""Agent-facing structured-data tools for ParcelPilot records.

This module exposes safe, domain-specific operations over the DuckDB data
layer. It never accepts raw SQL and never returns protected records before
record-level authorization succeeds.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from math import isnan
from typing import Any

from app.data.access_control import (
    ACCESS_DENIED_MESSAGE,
    AccessDeniedError,
    authorize_account_access,
    authorize_order_access,
    authorize_ticket_access,
)
from app.data.database import MAX_QUERY_LIMIT, ParcelPilotDatabase
from app.security.authentication import UserContext
from app.security.roles import Role


DEFAULT_TOOL_LIMIT = 25
MAX_TOOL_LIMIT = min(100, MAX_QUERY_LIMIT)

ACCOUNT_CUSTOMER_FIELDS: tuple[str, ...] = (
    "account_id",
    "account_name",
    "plan",
    "status",
    "premium_support",
)
ACCOUNT_INTERNAL_FIELDS: tuple[str, ...] = (
    *ACCOUNT_CUSTOMER_FIELDS,
    "csm",
    "contract_file",
    "notes",
)
ORDER_FIELDS: tuple[str, ...] = (
    "order_id",
    "account_id",
    "carrier",
    "status",
    "booked_at",
    "pickup_window_start",
    "pickup_window_end",
    "pickup_actual_at",
    "shipment_fee_inr",
    "carrier_fault",
    "customer_fault",
    "cancellation_requested_at",
    "notes",
)
TICKET_CUSTOMER_FIELDS: tuple[str, ...] = (
    "ticket_id",
    "account_id",
    "created_at",
    "status",
    "subject",
    "description",
    "channel",
    "assigned_to",
    "last_customer_message_at",
)
TICKET_INTERNAL_FIELDS: tuple[str, ...] = (
    *TICKET_CUSTOMER_FIELDS,
    "severity",
    "sla_deadline_at",
    "historical_resolution",
)


class DataQueryStatus(str, Enum):
    """Outcome status for structured-data tool calls."""

    OK = "ok"
    NOT_FOUND = "not_found"
    ACCESS_DENIED = "access_denied"


class DataRecordType(str, Enum):
    """Structured record types returned by this tool module."""

    ACCOUNT = "account"
    ORDER = "order"
    TICKET = "ticket"


@dataclass(frozen=True, slots=True)
class DataRecord:
    """A sanitized structured-data record safe for downstream agent use."""

    record_type: DataRecordType
    record_id: str
    data: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ToolResult:
    """Typed result returned by every structured-data tool operation."""

    operation: str
    status: DataQueryStatus
    records: tuple[DataRecord, ...] = ()
    message: str | None = None
    filters_applied: dict[str, Any] = field(default_factory=dict)

    @property
    def count(self) -> int:
        """Number of records included in the result."""

        return len(self.records)


def lookup_account(
    database: ParcelPilotDatabase,
    user_context: UserContext,
    account_id: str,
) -> ToolResult:
    """Return one authorized account record, or a safe status result."""

    operation = "lookup_account"
    normalized_account_id = _require_identifier(account_id, "account_id")
    try:
        authorize_account_access(user_context, normalized_account_id)
        account = database.get_account(normalized_account_id)
    except AccessDeniedError:
        return _access_denied(operation)

    if account is None:
        return _not_found(operation, {"account_id": normalized_account_id})

    return _ok(
        operation,
        [_sanitize_account(account, user_context)],
        {"account_id": normalized_account_id},
    )


def lookup_order(
    database: ParcelPilotDatabase,
    user_context: UserContext,
    order_id: str,
) -> ToolResult:
    """Return one authorized order record by ID."""

    operation = "lookup_order"
    normalized_order_id = _require_identifier(order_id, "order_id")
    order = database.get_order(normalized_order_id)
    if order is None:
        return _not_found(operation, {"order_id": normalized_order_id})

    try:
        authorize_order_access(user_context, order)
    except AccessDeniedError:
        return _access_denied(operation)

    return _ok(
        operation,
        [_sanitize_order(order, user_context)],
        {"order_id": normalized_order_id},
    )


def lookup_ticket(
    database: ParcelPilotDatabase,
    user_context: UserContext,
    ticket_id: str,
) -> ToolResult:
    """Return one authorized ticket record by ID."""

    operation = "lookup_ticket"
    normalized_ticket_id = _require_identifier(ticket_id, "ticket_id")
    ticket = database.get_ticket(normalized_ticket_id)
    if ticket is None:
        return _not_found(operation, {"ticket_id": normalized_ticket_id})

    try:
        authorize_ticket_access(user_context, ticket)
    except AccessDeniedError:
        return _access_denied(operation)

    return _ok(
        operation,
        [_sanitize_ticket(ticket, user_context)],
        {"ticket_id": normalized_ticket_id},
    )


def list_account_orders(
    database: ParcelPilotDatabase,
    user_context: UserContext,
    account_id: str | None = None,
    *,
    status: str | Iterable[str] | None = None,
    limit: int = DEFAULT_TOOL_LIMIT,
) -> ToolResult:
    """List authorized orders for one account with an optional status filter."""

    operation = "list_account_orders"
    try:
        normalized_account_id = _resolve_account_id(user_context, account_id)
    except AccessDeniedError:
        return _access_denied(operation)

    normalized_limit = _validate_limit(limit)
    normalized_status = _normalize_status_filter(status)

    try:
        authorize_account_access(user_context, normalized_account_id)
    except AccessDeniedError:
        return _access_denied(operation)

    if database.get_account(normalized_account_id) is None:
        return _not_found(operation, {"account_id": normalized_account_id})

    frame = database.get_orders_for_account(
        normalized_account_id,
        status=normalized_status,
        limit=normalized_limit,
    )
    records = [
        _sanitize_order(record, user_context)
        for record in _records_from_frame(frame)
        if _authorized_order(user_context, record)
    ]
    return _ok(
        operation,
        records,
        _filters(account_id=normalized_account_id, status=normalized_status, limit=normalized_limit),
    )


def list_account_tickets(
    database: ParcelPilotDatabase,
    user_context: UserContext,
    account_id: str | None = None,
    *,
    status: str | Iterable[str] | None = None,
    limit: int = DEFAULT_TOOL_LIMIT,
) -> ToolResult:
    """List authorized tickets for one account with an optional status filter."""

    operation = "list_account_tickets"
    try:
        normalized_account_id = _resolve_account_id(user_context, account_id)
    except AccessDeniedError:
        return _access_denied(operation)

    normalized_limit = _validate_limit(limit)
    normalized_status = _normalize_status_filter(status)

    try:
        authorize_account_access(user_context, normalized_account_id)
    except AccessDeniedError:
        return _access_denied(operation)

    if database.get_account(normalized_account_id) is None:
        return _not_found(operation, {"account_id": normalized_account_id})

    frame = database.get_tickets_for_account(
        normalized_account_id,
        status=normalized_status,
        limit=normalized_limit,
    )
    records = [
        _sanitize_ticket(record, user_context)
        for record in _records_from_frame(frame)
        if _authorized_ticket(user_context, record)
    ]
    return _ok(
        operation,
        records,
        _filters(account_id=normalized_account_id, status=normalized_status, limit=normalized_limit),
    )


def search_orders_by_status(
    database: ParcelPilotDatabase,
    user_context: UserContext,
    status: str | Iterable[str],
    *,
    account_id: str | None = None,
    limit: int = DEFAULT_TOOL_LIMIT,
) -> ToolResult:
    """Search authorized orders by status without exposing raw SQL."""

    operation = "search_orders_by_status"
    normalized_status = _require_status_filter(status)
    normalized_limit = _validate_limit(limit)

    try:
        account_ids = _authorized_query_account_ids(user_context, account_id)
    except AccessDeniedError:
        return _access_denied(operation)

    records = _collect_order_search_results(
        database,
        user_context,
        account_ids=account_ids,
        status=normalized_status,
        limit=normalized_limit,
    )
    return _ok(
        operation,
        records,
        _filters(account_id=account_id, status=normalized_status, limit=normalized_limit),
    )


def search_tickets_by_status(
    database: ParcelPilotDatabase,
    user_context: UserContext,
    status: str | Iterable[str],
    *,
    account_id: str | None = None,
    limit: int = DEFAULT_TOOL_LIMIT,
) -> ToolResult:
    """Search authorized tickets by status without exposing raw SQL."""

    operation = "search_tickets_by_status"
    normalized_status = _require_status_filter(status)
    normalized_limit = _validate_limit(limit)

    try:
        account_ids = _authorized_query_account_ids(user_context, account_id)
    except AccessDeniedError:
        return _access_denied(operation)

    records = _collect_ticket_search_results(
        database,
        user_context,
        account_ids=account_ids,
        status=normalized_status,
        limit=normalized_limit,
    )
    return _ok(
        operation,
        records,
        _filters(account_id=account_id, status=normalized_status, limit=normalized_limit),
    )


def _collect_order_search_results(
    database: ParcelPilotDatabase,
    user_context: UserContext,
    *,
    account_ids: Sequence[str],
    status: tuple[str, ...],
    limit: int,
) -> tuple[DataRecord, ...]:
    records: list[DataRecord] = []
    for account_id in account_ids:
        remaining = limit - len(records)
        if remaining <= 0:
            break
        frame = database.find_orders(account_id=account_id, status=status, limit=remaining)
        for record in _records_from_frame(frame):
            if _authorized_order(user_context, record):
                records.append(_sanitize_order(record, user_context))
            if len(records) >= limit:
                break
    return tuple(records)


def _collect_ticket_search_results(
    database: ParcelPilotDatabase,
    user_context: UserContext,
    *,
    account_ids: Sequence[str],
    status: tuple[str, ...],
    limit: int,
) -> tuple[DataRecord, ...]:
    records: list[DataRecord] = []
    for account_id in account_ids:
        remaining = limit - len(records)
        if remaining <= 0:
            break
        frame = database.find_tickets(account_id=account_id, status=status, limit=remaining)
        for record in _records_from_frame(frame):
            if _authorized_ticket(user_context, record):
                records.append(_sanitize_ticket(record, user_context))
            if len(records) >= limit:
                break
    return tuple(records)


def _authorized_query_account_ids(
    user_context: UserContext,
    account_id: str | None,
) -> tuple[str, ...]:
    if account_id is not None:
        normalized_account_id = _require_identifier(account_id, "account_id")
        authorize_account_access(user_context, normalized_account_id)
        return (normalized_account_id,)

    if user_context.role is Role.CUSTOMER:
        if user_context.account_id is None:
            raise AccessDeniedError()
        authorize_account_access(user_context, user_context.account_id)
        return (user_context.account_id,)

    return tuple(sorted(user_context.authorized_account_ids))


def _resolve_account_id(user_context: UserContext, account_id: str | None) -> str:
    if account_id is not None:
        return _require_identifier(account_id, "account_id")
    if user_context.role is Role.CUSTOMER and user_context.account_id is not None:
        return user_context.account_id
    raise AccessDeniedError()


def _authorized_order(user_context: UserContext, record: Mapping[str, Any]) -> bool:
    try:
        authorize_order_access(user_context, record)
    except AccessDeniedError:
        return False
    return True


def _authorized_ticket(user_context: UserContext, record: Mapping[str, Any]) -> bool:
    try:
        authorize_ticket_access(user_context, record)
    except AccessDeniedError:
        return False
    return True


def _sanitize_account(record: Mapping[str, Any], user_context: UserContext) -> DataRecord:
    fields = ACCOUNT_CUSTOMER_FIELDS if user_context.role is Role.CUSTOMER else ACCOUNT_INTERNAL_FIELDS
    data = _select_fields(record, fields)
    return DataRecord(
        record_type=DataRecordType.ACCOUNT,
        record_id=str(data.get("account_id", "")),
        data=data,
    )


def _sanitize_order(record: Mapping[str, Any], _user_context: UserContext) -> DataRecord:
    data = _select_fields(record, ORDER_FIELDS)
    return DataRecord(
        record_type=DataRecordType.ORDER,
        record_id=str(data.get("order_id", "")),
        data=data,
    )


def _sanitize_ticket(record: Mapping[str, Any], user_context: UserContext) -> DataRecord:
    fields = TICKET_CUSTOMER_FIELDS if user_context.role is Role.CUSTOMER else TICKET_INTERNAL_FIELDS
    data = _select_fields(record, fields)
    return DataRecord(
        record_type=DataRecordType.TICKET,
        record_id=str(data.get("ticket_id", "")),
        data=data,
    )


def _select_fields(record: Mapping[str, Any], fields: Sequence[str]) -> dict[str, Any]:
    return {
        field: _clean_value(record[field])
        for field in fields
        if field in record and _clean_value(record[field]) is not None
    }


def _records_from_frame(frame: Any) -> tuple[dict[str, Any], ...]:
    if frame is None:
        return ()
    if hasattr(frame, "empty") and frame.empty:
        return ()
    if hasattr(frame, "to_dict"):
        return tuple(dict(record) for record in frame.to_dict("records"))
    if isinstance(frame, Iterable):
        return tuple(dict(record) for record in frame)
    return ()


def _ok(
    operation: str,
    records: Sequence[DataRecord],
    filters_applied: Mapping[str, Any],
) -> ToolResult:
    return ToolResult(
        operation=operation,
        status=DataQueryStatus.OK,
        records=tuple(records),
        filters_applied=dict(filters_applied),
    )


def _not_found(operation: str, filters_applied: Mapping[str, Any]) -> ToolResult:
    return ToolResult(
        operation=operation,
        status=DataQueryStatus.NOT_FOUND,
        message="No matching resource was found.",
        filters_applied=dict(filters_applied),
    )


def _access_denied(operation: str) -> ToolResult:
    return ToolResult(
        operation=operation,
        status=DataQueryStatus.ACCESS_DENIED,
        message=ACCESS_DENIED_MESSAGE,
    )


def _filters(
    *,
    account_id: str | None,
    status: tuple[str, ...] | None,
    limit: int,
) -> dict[str, Any]:
    filters: dict[str, Any] = {"limit": limit}
    if account_id:
        filters["account_id"] = account_id
    if status:
        filters["status"] = status
    return filters


def _require_identifier(value: str, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} must not be empty.")
    return normalized


def _require_status_filter(status: str | Iterable[str]) -> tuple[str, ...]:
    normalized = _normalize_status_filter(status)
    if not normalized:
        raise ValueError("status must not be empty.")
    return normalized


def _normalize_status_filter(status: str | Iterable[str] | None) -> tuple[str, ...] | None:
    if status is None:
        return None
    if isinstance(status, str):
        values = (status,)
    else:
        values = tuple(status)

    normalized = tuple(value.strip() for value in values if isinstance(value, str) and value.strip())
    return normalized or None


def _validate_limit(limit: int) -> int:
    if not isinstance(limit, int):
        raise ValueError("limit must be an integer.")
    if limit < 1:
        raise ValueError("limit must be at least 1.")
    if limit > MAX_TOOL_LIMIT:
        raise ValueError(f"limit cannot exceed {MAX_TOOL_LIMIT}.")
    return limit


def _clean_value(value: Any) -> Any:
    if isinstance(value, datetime | date):
        return value.isoformat()
    if isinstance(value, float) and isnan(value):
        return None
    if isinstance(value, bool | int | str):
        return value
    if value is None:
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


__all__ = [
    "ACCOUNT_CUSTOMER_FIELDS",
    "ACCOUNT_INTERNAL_FIELDS",
    "DEFAULT_TOOL_LIMIT",
    "DataQueryStatus",
    "DataRecord",
    "DataRecordType",
    "MAX_TOOL_LIMIT",
    "ORDER_FIELDS",
    "TICKET_CUSTOMER_FIELDS",
    "TICKET_INTERNAL_FIELDS",
    "ToolResult",
    "list_account_orders",
    "list_account_tickets",
    "lookup_account",
    "lookup_order",
    "lookup_ticket",
    "search_orders_by_status",
    "search_tickets_by_status",
]
