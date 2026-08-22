"""Mocked authentication helpers for the assessment demo.

The application does not implement passwords or external identity providers.
This module builds trusted ``UserContext`` objects from a fixed demo registry
and derives permissions from the role-to-permission policy table.
"""

from dataclasses import dataclass, field
from typing import Iterable

from app.security.permissions import Permission, ROLE_PERMISSIONS
from app.security.roles import INTERNAL_ROLES, Role


DEMO_ACCOUNT_IDS: frozenset[str] = frozenset(
    {
        "ACCT-001",
        "ACCT-002",
        "ACCT-003",
        "ACCT-004",
    }
)
"""Accounts explicitly available to internal demo users."""


@dataclass(frozen=True, slots=True)
class UserContext:
    """Trusted identity and coarse permission context for a request."""

    user_id: str
    display_name: str
    role: Role
    account_id: str | None = None
    authorized_account_ids: frozenset[str] = field(default_factory=frozenset)
    permissions: frozenset[Permission] = field(default_factory=frozenset)


@dataclass(frozen=True, slots=True)
class DemoUser:
    """Safe demo user definition used to build request contexts."""

    user_id: str
    display_name: str
    role: Role
    account_id: str | None = None
    authorized_account_ids: frozenset[str] = field(default_factory=frozenset)


def build_user_context(
    *,
    user_id: str,
    display_name: str,
    role: Role,
    account_id: str | None = None,
    authorized_account_ids: Iterable[str] = (),
) -> UserContext:
    """Build a trusted user context with permissions derived from role.

    Permissions are never accepted from caller input. Customer contexts must be
    constrained to exactly their own account.
    """

    normalized_account_ids = frozenset(authorized_account_ids)

    if role is Role.CUSTOMER:
        if account_id is None:
            raise ValueError("Customer user contexts require account_id.")
        normalized_account_ids = frozenset({account_id})
    elif role in INTERNAL_ROLES and not normalized_account_ids:
        raise ValueError("Internal user contexts require authorized_account_ids.")

    permissions = ROLE_PERMISSIONS[role]

    return UserContext(
        user_id=user_id,
        display_name=display_name,
        role=role,
        account_id=account_id,
        authorized_account_ids=normalized_account_ids,
        permissions=permissions,
    )


_DEMO_USERS: dict[str, DemoUser] = {
    "customer_northstar": DemoUser(
        user_id="customer_northstar",
        display_name="Northstar Customer",
        role=Role.CUSTOMER,
        account_id="ACCT-001",
        authorized_account_ids=frozenset({"ACCT-001"}),
    ),
    "customer_lumenworks": DemoUser(
        user_id="customer_lumenworks",
        display_name="LumenWorks Customer",
        role=Role.CUSTOMER,
        account_id="ACCT-002",
        authorized_account_ids=frozenset({"ACCT-002"}),
    ),
    "support_agent": DemoUser(
        user_id="support_agent",
        display_name="ParcelPilot Support",
        role=Role.SUPPORT_AGENT,
        authorized_account_ids=DEMO_ACCOUNT_IDS,
    ),
    "operations_agent": DemoUser(
        user_id="operations_agent",
        display_name="ParcelPilot Operations",
        role=Role.OPERATIONS_AGENT,
        authorized_account_ids=DEMO_ACCOUNT_IDS,
    ),
}


def get_demo_users() -> tuple[DemoUser, ...]:
    """Return the available mocked users for demo login selection."""

    return tuple(_DEMO_USERS.values())


def authenticate_demo_user(user_id: str) -> UserContext:
    """Return a trusted context for a known demo user ID."""

    demo_user = _DEMO_USERS.get(user_id)
    if demo_user is None:
        raise ValueError(f"Unknown demo user_id: {user_id}")

    return build_user_context(
        user_id=demo_user.user_id,
        display_name=demo_user.display_name,
        role=demo_user.role,
        account_id=demo_user.account_id,
        authorized_account_ids=demo_user.authorized_account_ids,
    )


__all__ = [
    "DEMO_ACCOUNT_IDS",
    "DemoUser",
    "UserContext",
    "authenticate_demo_user",
    "build_user_context",
    "get_demo_users",
]
