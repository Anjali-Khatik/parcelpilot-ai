"""Application role definitions.

This module intentionally contains only role names and simple role groupings.
Authentication and authorization logic belong in separate security modules.
"""

from enum import Enum


class Role(str, Enum):
    """Supported user roles for ParcelPilot AI Support Copilot."""

    CUSTOMER = "customer"
    SUPPORT_AGENT = "support_agent"
    OPERATIONS_AGENT = "operations_agent"
    ADMIN = "admin"


INTERNAL_ROLES: frozenset[Role] = frozenset(
    {
        Role.SUPPORT_AGENT,
        Role.OPERATIONS_AGENT,
        Role.ADMIN,
    }
)
"""Roles that represent ParcelPilot employees or administrators."""

ALL_ROLES: frozenset[Role] = frozenset(Role)
"""All roles supported by the application."""


__all__ = ["ALL_ROLES", "INTERNAL_ROLES", "Role"]
