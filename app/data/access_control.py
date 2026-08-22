"""Record-level authorization for ParcelPilot structured data.

This module enforces access decisions before protected records are returned to
callers. It does not query storage, authenticate users, or make business
decisions beyond authorization.
"""

from enum import Enum
from typing import Any, Mapping

from app.security.authentication import UserContext
from app.security.permissions import Permission, has_permission
from app.security.roles import Role


ACCESS_DENIED_MESSAGE = "You are not authorized to access this resource."


class AccessDeniedError(Exception):
    """Raised when a user is not allowed to access or mutate a resource."""

    def __init__(self, message: str = ACCESS_DENIED_MESSAGE) -> None:
        super().__init__(message)


class ActionType(str, Enum):
    """State-changing actions that require authorization and confirmation."""

    CREATE_ESCALATION = "create_escalation"
    UPDATE_TICKET = "update_ticket"
    CREATE_FOLLOWUP = "create_followup"


ACTION_PERMISSIONS: dict[ActionType, Permission] = {
    ActionType.CREATE_ESCALATION: Permission.CREATE_ESCALATION,
    ActionType.UPDATE_TICKET: Permission.UPDATE_TICKET,
    ActionType.CREATE_FOLLOWUP: Permission.CREATE_FOLLOWUP,
}
"""Permission required for each supported state-changing action."""


Record = Mapping[str, Any]


def authorize_account_access(user_context: UserContext, account_id: str) -> bool:
    """Authorize access to an account ID before account details are returned."""

    if user_context.role is Role.CUSTOMER:
        _require_permission(user_context, Permission.READ_OWN_ACCOUNT)
    else:
        _require_permission(user_context, Permission.READ_ACCOUNT)

    _require_account_scope(user_context, account_id)
    return True


def authorize_order_access(user_context: UserContext, order_record: Record) -> bool:
    """Authorize access to an order record before it is returned."""

    if user_context.role is Role.CUSTOMER:
        _require_permission(user_context, Permission.READ_OWN_ORDERS)
    else:
        _require_permission(user_context, Permission.READ_ORDER)

    _require_record_scope(user_context, order_record)
    return True


def authorize_ticket_access(user_context: UserContext, ticket_record: Record) -> bool:
    """Authorize access to a ticket record before it is returned."""

    if user_context.role is Role.CUSTOMER:
        _require_permission(user_context, Permission.READ_OWN_TICKETS)
    else:
        _require_permission(user_context, Permission.READ_TICKET)

    _require_record_scope(user_context, ticket_record)
    return True


def authorize_action(
    user_context: UserContext,
    action_type: ActionType | str,
    target_record: Record | None,
) -> bool:
    """Authorize a state-changing action against an optional target record.

    This function checks only authorization. The separate confirmation workflow
    must still run before any state-changing action executes.
    """

    normalized_action = _normalize_action_type(action_type)
    _require_permission(user_context, ACTION_PERMISSIONS[normalized_action])

    if target_record is not None:
        _require_record_scope(user_context, target_record)

    return True


def _require_permission(user_context: UserContext, permission: Permission) -> None:
    role_allows_permission = has_permission(user_context.role, permission)
    context_has_permission = permission in user_context.permissions
    if not role_allows_permission or not context_has_permission:
        raise AccessDeniedError()


def _require_record_scope(user_context: UserContext, record: Record) -> None:
    account_id = _extract_account_id(record)
    if account_id is None:
        raise AccessDeniedError()

    _require_account_scope(user_context, account_id)


def _require_account_scope(user_context: UserContext, account_id: str) -> None:
    if user_context.role is Role.CUSTOMER:
        if user_context.account_id is None or account_id != user_context.account_id:
            raise AccessDeniedError()
        if user_context.authorized_account_ids != frozenset({user_context.account_id}):
            raise AccessDeniedError()
        return

    if account_id not in user_context.authorized_account_ids:
        raise AccessDeniedError()


def _extract_account_id(record: Record) -> str | None:
    value = record.get("account_id")
    if value is None:
        return None

    account_id = str(value).strip()
    return account_id or None


def _normalize_action_type(action_type: ActionType | str) -> ActionType:
    try:
        return action_type if isinstance(action_type, ActionType) else ActionType(action_type)
    except ValueError as exc:
        raise AccessDeniedError() from exc


__all__ = [
    "ACCESS_DENIED_MESSAGE",
    "ACTION_PERMISSIONS",
    "AccessDeniedError",
    "ActionType",
    "authorize_account_access",
    "authorize_action",
    "authorize_order_access",
    "authorize_ticket_access",
]
