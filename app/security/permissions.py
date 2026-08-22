"""Role-to-permission mappings for ParcelPilot.

This module defines coarse application permissions only. Record-level access,
authentication, confirmation workflows, and data-layer enforcement live
elsewhere.
"""

from enum import Enum

from app.security.roles import Role


class Permission(str, Enum):
    """Discrete capabilities that can be granted to application roles."""

    READ_OWN_ACCOUNT = "read_own_account"
    READ_OWN_ORDERS = "read_own_orders"
    READ_OWN_TICKETS = "read_own_tickets"
    READ_CUSTOMER_AGREEMENT = "read_customer_agreement"

    READ_ACCOUNT = "read_account"
    READ_ORDER = "read_order"
    READ_TICKET = "read_ticket"
    READ_OPERATIONAL_DATA = "read_operational_data"

    CREATE_ESCALATION = "create_escalation"
    UPDATE_TICKET = "update_ticket"
    CREATE_FOLLOWUP = "create_followup"

    VIEW_PROACTIVE_ALERTS = "view_proactive_alerts"


CUSTOMER_PERMISSIONS: frozenset[Permission] = frozenset(
    {
        Permission.READ_OWN_ACCOUNT,
        Permission.READ_OWN_ORDERS,
        Permission.READ_OWN_TICKETS,
        Permission.READ_CUSTOMER_AGREEMENT,
        Permission.CREATE_ESCALATION,
    }
)

SUPPORT_AGENT_PERMISSIONS: frozenset[Permission] = frozenset(
    {
        Permission.READ_ACCOUNT,
        Permission.READ_ORDER,
        Permission.READ_TICKET,
        Permission.READ_CUSTOMER_AGREEMENT,
        Permission.CREATE_ESCALATION,
        Permission.UPDATE_TICKET,
        Permission.CREATE_FOLLOWUP,
        Permission.VIEW_PROACTIVE_ALERTS,
    }
)

OPERATIONS_AGENT_PERMISSIONS: frozenset[Permission] = frozenset(
    {
        Permission.READ_ACCOUNT,
        Permission.READ_ORDER,
        Permission.READ_TICKET,
        Permission.READ_CUSTOMER_AGREEMENT,
        Permission.READ_OPERATIONAL_DATA,
        Permission.CREATE_ESCALATION,
        Permission.UPDATE_TICKET,
        Permission.CREATE_FOLLOWUP,
        Permission.VIEW_PROACTIVE_ALERTS,
    }
)

ADMIN_PERMISSIONS: frozenset[Permission] = frozenset(Permission)

ROLE_PERMISSIONS: dict[Role, frozenset[Permission]] = {
    Role.CUSTOMER: CUSTOMER_PERMISSIONS,
    Role.SUPPORT_AGENT: SUPPORT_AGENT_PERMISSIONS,
    Role.OPERATIONS_AGENT: OPERATIONS_AGENT_PERMISSIONS,
    Role.ADMIN: ADMIN_PERMISSIONS,
}
"""Deterministic role-to-permission policy table."""


def has_permission(role: Role, permission: Permission) -> bool:
    """Return whether a role has a coarse application permission."""

    return permission in ROLE_PERMISSIONS.get(role, frozenset())


__all__ = [
    "ADMIN_PERMISSIONS",
    "CUSTOMER_PERMISSIONS",
    "OPERATIONS_AGENT_PERMISSIONS",
    "Permission",
    "ROLE_PERMISSIONS",
    "SUPPORT_AGENT_PERMISSIONS",
    "has_permission",
]
