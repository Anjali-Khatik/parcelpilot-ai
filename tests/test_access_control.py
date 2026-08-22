from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from app.data.access_control import (
    ACCESS_DENIED_MESSAGE,
    AccessDeniedError,
    ActionType,
    authorize_account_access,
    authorize_action,
    authorize_order_access,
    authorize_ticket_access,
)
from app.security.authentication import (
    UserContext,
    authenticate_demo_user,
    build_user_context,
)
from app.security.permissions import Permission, ROLE_PERMISSIONS
from app.security.roles import Role
from app.tools.data_query import (
    DataQueryStatus,
    list_account_orders,
    lookup_order,
    search_orders_by_status,
)


OWN_ACCOUNT_ID = "ACCT-001"
OTHER_ACCOUNT_ID = "ACCT-002"
OWN_ORDER_ID = "ORD-OWN-001"
OTHER_ORDER_ID = "ORD-OTHER-001"
OWN_TICKET_ID = "TKT-OWN-001"
OTHER_TICKET_ID = "TKT-OTHER-001"


@pytest.fixture
def customer_context() -> UserContext:
    return authenticate_demo_user("customer_northstar")


@pytest.fixture
def support_context() -> UserContext:
    return authenticate_demo_user("support_agent")


def test_customer_can_access_own_account_order_and_ticket(
    customer_context: UserContext,
) -> None:
    assert authorize_account_access(customer_context, OWN_ACCOUNT_ID) is True
    assert authorize_order_access(customer_context, _order(OWN_ORDER_ID, OWN_ACCOUNT_ID)) is True
    assert authorize_ticket_access(customer_context, _ticket(OWN_TICKET_ID, OWN_ACCOUNT_ID)) is True


def test_customer_cannot_access_another_account_order_or_ticket(
    customer_context: UserContext,
) -> None:
    with pytest.raises(AccessDeniedError):
        authorize_account_access(customer_context, OTHER_ACCOUNT_ID)

    with pytest.raises(AccessDeniedError):
        authorize_order_access(customer_context, _order(OTHER_ORDER_ID, OTHER_ACCOUNT_ID))

    with pytest.raises(AccessDeniedError):
        authorize_ticket_access(customer_context, _ticket(OTHER_TICKET_ID, OTHER_ACCOUNT_ID))


def test_internal_authorized_access_succeeds(support_context: UserContext) -> None:
    assert authorize_account_access(support_context, OWN_ACCOUNT_ID) is True
    assert authorize_order_access(support_context, _order(OWN_ORDER_ID, OWN_ACCOUNT_ID)) is True
    assert authorize_ticket_access(support_context, _ticket(OWN_TICKET_ID, OWN_ACCOUNT_ID)) is True
    assert (
        authorize_action(
            support_context,
            ActionType.CREATE_ESCALATION,
            {"account_id": OWN_ACCOUNT_ID},
        )
        is True
    )


def test_internal_missing_permission_fails(support_context: UserContext) -> None:
    missing_read_permission = replace(
        support_context,
        permissions=frozenset(
            permission
            for permission in support_context.permissions
            if permission is not Permission.READ_ACCOUNT
        ),
    )
    missing_action_permission = replace(
        support_context,
        permissions=frozenset(
            permission
            for permission in support_context.permissions
            if permission is not Permission.UPDATE_TICKET
        ),
    )

    with pytest.raises(AccessDeniedError):
        authorize_account_access(missing_read_permission, OWN_ACCOUNT_ID)

    with pytest.raises(AccessDeniedError):
        authorize_action(
            missing_action_permission,
            ActionType.UPDATE_TICKET,
            {"account_id": OWN_ACCOUNT_ID},
        )


def test_internal_account_scope_restrictions_are_enforced() -> None:
    scoped_support = build_user_context(
        user_id="scoped_support",
        display_name="Scoped Support",
        role=Role.SUPPORT_AGENT,
        authorized_account_ids=(OWN_ACCOUNT_ID,),
    )

    assert authorize_account_access(scoped_support, OWN_ACCOUNT_ID) is True
    with pytest.raises(AccessDeniedError):
        authorize_account_access(scoped_support, OTHER_ACCOUNT_ID)
    with pytest.raises(AccessDeniedError):
        authorize_order_access(scoped_support, _order(OTHER_ORDER_ID, OTHER_ACCOUNT_ID))
    with pytest.raises(AccessDeniedError):
        authorize_action(
            scoped_support,
            ActionType.CREATE_FOLLOWUP,
            {"account_id": OTHER_ACCOUNT_ID},
        )


def test_access_denied_message_does_not_leak_protected_ownership_details(
    customer_context: UserContext,
) -> None:
    protected_record = _order(
        OTHER_ORDER_ID,
        OTHER_ACCOUNT_ID,
        account_name="LumenWorks",
        sensitive_note="VIP renewal risk",
    )

    with pytest.raises(AccessDeniedError) as exc_info:
        authorize_order_access(customer_context, protected_record)

    message = str(exc_info.value)
    assert message == ACCESS_DENIED_MESSAGE
    assert OTHER_ACCOUNT_ID not in message
    assert OTHER_ORDER_ID not in message
    assert "LumenWorks" not in message
    assert "VIP renewal risk" not in message


def test_tool_denial_does_not_leak_cross_account_record_details(
    customer_context: UserContext,
) -> None:
    database = _FakeDatabase(
        accounts={OTHER_ACCOUNT_ID: {"account_id": OTHER_ACCOUNT_ID, "account_name": "LumenWorks"}},
        orders={
            OTHER_ORDER_ID: _order(
                OTHER_ORDER_ID,
                OTHER_ACCOUNT_ID,
                account_name="LumenWorks",
                internal_note="do not leak",
            )
        },
    )

    result = lookup_order(database, customer_context, OTHER_ORDER_ID)  # type: ignore[arg-type]

    assert result.status is DataQueryStatus.ACCESS_DENIED
    assert result.message == ACCESS_DENIED_MESSAGE
    assert result.records == ()
    assert OTHER_ACCOUNT_ID not in str(result)
    assert "LumenWorks" not in str(result)
    assert "do not leak" not in str(result)


def test_forged_llm_arguments_cannot_override_customer_user_context(
    customer_context: UserContext,
) -> None:
    database = _FakeDatabase(
        accounts={
            OWN_ACCOUNT_ID: {"account_id": OWN_ACCOUNT_ID, "account_name": "Northstar"},
            OTHER_ACCOUNT_ID: {"account_id": OTHER_ACCOUNT_ID, "account_name": "LumenWorks"},
        },
        orders={
            OWN_ORDER_ID: _order(OWN_ORDER_ID, OWN_ACCOUNT_ID),
            OTHER_ORDER_ID: _order(OTHER_ORDER_ID, OTHER_ACCOUNT_ID),
        },
    )

    forged_list = list_account_orders(  # type: ignore[arg-type]
        database,
        customer_context,
        account_id=OTHER_ACCOUNT_ID,
    )
    forged_search = search_orders_by_status(  # type: ignore[arg-type]
        database,
        customer_context,
        status="open",
        account_id=OTHER_ACCOUNT_ID,
    )
    own_search = search_orders_by_status(  # type: ignore[arg-type]
        database,
        customer_context,
        status="open",
    )

    assert forged_list.status is DataQueryStatus.ACCESS_DENIED
    assert forged_list.records == ()
    assert forged_search.status is DataQueryStatus.ACCESS_DENIED
    assert forged_search.records == ()
    assert own_search.status is DataQueryStatus.OK
    assert [record.record_id for record in own_search.records] == [OWN_ORDER_ID]


def test_customer_context_cannot_be_widened_with_forged_authorized_accounts() -> None:
    context = build_user_context(
        user_id="customer_attempt",
        display_name="Customer Attempt",
        role=Role.CUSTOMER,
        account_id=OWN_ACCOUNT_ID,
        authorized_account_ids=(OWN_ACCOUNT_ID, OTHER_ACCOUNT_ID),
    )

    assert context.authorized_account_ids == frozenset({OWN_ACCOUNT_ID})
    with pytest.raises(AccessDeniedError):
        authorize_account_access(context, OTHER_ACCOUNT_ID)


def test_role_values_are_validated() -> None:
    assert Role("customer") is Role.CUSTOMER
    assert Role("support_agent") is Role.SUPPORT_AGENT

    with pytest.raises(ValueError):
        Role("superuser")

    with pytest.raises(ValueError):
        build_user_context(
            user_id="bad_role",
            display_name="Bad Role",
            role=Role("not_a_real_role"),
            authorized_account_ids=(OWN_ACCOUNT_ID,),
        )


def test_user_context_permissions_are_derived_from_role_not_caller_text() -> None:
    context = build_user_context(
        user_id="support_with_claimed_admin_text",
        display_name="Support user claims admin in prompt text",
        role=Role.SUPPORT_AGENT,
        authorized_account_ids=(OWN_ACCOUNT_ID,),
    )

    assert context.permissions == ROLE_PERMISSIONS[Role.SUPPORT_AGENT]
    assert Permission.VIEW_PROACTIVE_ALERTS in context.permissions


class _FakeFrame:
    def __init__(self, records: list[dict[str, Any]]) -> None:
        self._records = records
        self.empty = not records

    def to_dict(self, orient: str) -> list[dict[str, Any]]:
        assert orient == "records"
        return self._records


class _FakeDatabase:
    def __init__(
        self,
        *,
        accounts: dict[str, dict[str, Any]] | None = None,
        orders: dict[str, dict[str, Any]] | None = None,
        tickets: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.accounts = accounts or {}
        self.orders = orders or {}
        self.tickets = tickets or {}

    def get_account(self, account_id: str) -> dict[str, Any] | None:
        return self.accounts.get(account_id)

    def get_order(self, order_id: str) -> dict[str, Any] | None:
        return self.orders.get(order_id)

    def get_ticket(self, ticket_id: str) -> dict[str, Any] | None:
        return self.tickets.get(ticket_id)

    def get_orders_for_account(
        self,
        account_id: str,
        *,
        status: str | tuple[str, ...] | None = None,
        limit: int = 25,
    ) -> _FakeFrame:
        return self.find_orders(account_id=account_id, status=status, limit=limit)

    def get_tickets_for_account(
        self,
        account_id: str,
        *,
        status: str | tuple[str, ...] | None = None,
        limit: int = 25,
    ) -> _FakeFrame:
        del account_id, status, limit
        return _FakeFrame([])

    def find_orders(
        self,
        *,
        account_id: str | None = None,
        status: str | tuple[str, ...] | None = None,
        limit: int = 25,
    ) -> _FakeFrame:
        records = [
            record
            for record in self.orders.values()
            if (account_id is None or record.get("account_id") == account_id)
            and _status_matches(record, status)
        ][:limit]
        return _FakeFrame(records)


def _order(order_id: str, account_id: str, **extra: Any) -> dict[str, Any]:
    return {
        "order_id": order_id,
        "account_id": account_id,
        "status": "open",
        "carrier": "ParcelPilot Test Carrier",
        **extra,
    }


def _ticket(ticket_id: str, account_id: str, **extra: Any) -> dict[str, Any]:
    return {
        "ticket_id": ticket_id,
        "account_id": account_id,
        "status": "open",
        "subject": "Synthetic support ticket",
        **extra,
    }


def _status_matches(
    record: dict[str, Any],
    status: str | tuple[str, ...] | None,
) -> bool:
    if status is None:
        return True
    if isinstance(status, str):
        return record.get("status") == status
    return record.get("status") in status
