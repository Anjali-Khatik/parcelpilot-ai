from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pytest

from app.data.access_control import AccessDeniedError
from app.security.authentication import UserContext, authenticate_demo_user
from app.tools.proactive_detection import (
    AlertSeverity,
    AlertType,
    DetectionConfig,
    ProactiveAlert,
    ProactiveDetectionStatus,
    detect_proactive_issues,
)


REFERENCE_TIME = datetime(2026, 8, 16, 12, 0, tzinfo=timezone.utc)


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
        tickets: list[dict[str, Any]] | None = None,
        orders: list[dict[str, Any]] | None = None,
        snapshot_time: datetime = REFERENCE_TIME,
    ) -> None:
        self.tickets = tickets or []
        self.orders = orders or []
        self.snapshot_time = snapshot_time

    def get_snapshot_time(self) -> datetime:
        return self.snapshot_time

    def get_tickets_for_account(self, account_id: str, *, limit: int = 500, **_kwargs: Any) -> _FakeFrame:
        return _FakeFrame(
            [ticket for ticket in self.tickets if ticket.get("account_id") == account_id][:limit]
        )

    def get_orders_for_account(self, account_id: str, *, limit: int = 500, **_kwargs: Any) -> _FakeFrame:
        return _FakeFrame(
            [order for order in self.orders if order.get("account_id") == account_id][:limit]
        )


@pytest.fixture
def operations_user() -> UserContext:
    return authenticate_demo_user("operations_agent")


@pytest.fixture
def customer_user() -> UserContext:
    return authenticate_demo_user("customer_northstar")


def test_high_severity_ticket_near_sla(operations_user: UserContext) -> None:
    database = _FakeDatabase(
        tickets=[
            _ticket(
                "TKT-HIGH-NEAR",
                "ACCT-001",
                created_at="2026-08-16T05:30:00+00:00",
                severity="P1",
                subject="Urgent pickup issue",
            )
        ]
    )

    result = detect_proactive_issues(database, operations_user)
    alert = _single_alert(result.alerts, AlertType.HIGH_SEVERITY_APPROACHING_SLA)

    assert alert.severity is AlertSeverity.HIGH
    assert alert.affected_ticket_ids == ("TKT-HIGH-NEAR",)
    assert alert.supporting_metrics["ticket_count"] == 1
    assert alert.supporting_metrics["minimum_remaining_hours"] == 1.5
    assert alert.supporting_metrics["high_severity_sla_hours_used"] == 8.0
    assert alert.detected_at_reference_time == REFERENCE_TIME
    _assert_alert_is_metric_backed(alert)


def test_sla_breach(operations_user: UserContext) -> None:
    database = _FakeDatabase(
        tickets=[
            _ticket(
                "TKT-BREACH",
                "ACCT-001",
                created_at="2026-08-15T10:00:00+00:00",
                subject="Tracking status update delayed",
            )
        ]
    )

    result = detect_proactive_issues(database, operations_user)
    alert = _single_alert(result.alerts, AlertType.SLA_BREACH)

    assert alert.severity is AlertSeverity.CRITICAL
    assert alert.affected_ticket_ids == ("TKT-BREACH",)
    assert alert.supporting_metrics["ticket_count"] == 1
    assert alert.supporting_metrics["maximum_overdue_hours"] == 2.0
    assert alert.supporting_metrics["default_sla_hours_used"] == 24.0
    _assert_alert_is_metric_backed(alert)


def test_recurring_issue_category(operations_user: UserContext) -> None:
    database = _FakeDatabase(
        tickets=[
            _ticket("TKT-PICKUP-1", "ACCT-001", subject="Missed pickup by driver"),
            _ticket("TKT-PICKUP-2", "ACCT-001", subject="Pickup driver did not arrive"),
        ]
    )

    result = detect_proactive_issues(database, operations_user)
    alert = _single_alert(result.alerts, AlertType.RECURRING_ISSUE_CATEGORY)

    assert alert.supporting_metrics["category"] == "pickup"
    assert alert.supporting_metrics["ticket_count"] == 2
    assert alert.supporting_metrics["threshold"] == 2
    assert alert.affected_accounts == ("ACCT-001",)
    _assert_alert_is_metric_backed(alert)


def test_multiple_customers_affected_by_similar_issue(operations_user: UserContext) -> None:
    database = _FakeDatabase(
        tickets=[
            _ticket("TKT-BULK-1", "ACCT-001", subject="Bulk upload CSV failed"),
            _ticket("TKT-BULK-2", "ACCT-002", subject="CSV bulk upload timeout"),
        ]
    )

    result = detect_proactive_issues(database, operations_user)
    alert = _single_alert(result.alerts, AlertType.MULTI_CUSTOMER_SIMILAR_ISSUE)

    assert alert.severity is AlertSeverity.HIGH
    assert alert.supporting_metrics["category"] == "bulk_upload"
    assert alert.supporting_metrics["affected_account_count"] == 2
    assert alert.affected_accounts == ("ACCT-001", "ACCT-002")
    assert set(alert.affected_ticket_ids) == {"TKT-BULK-1", "TKT-BULK-2"}
    _assert_alert_is_metric_backed(alert)


def test_complaint_increase_heuristic_with_observed_baseline(operations_user: UserContext) -> None:
    database = _FakeDatabase(
        tickets=[
            _ticket(
                "TKT-DELAY-OLD-1",
                "ACCT-001",
                created_at="2026-08-14T09:00:00+00:00",
                subject="Delivery delay",
            ),
            _ticket(
                "TKT-DELAY-OLD-2",
                "ACCT-001",
                created_at="2026-08-15T09:00:00+00:00",
                subject="Delivery delay",
            ),
            _ticket(
                "TKT-DELAY-NEW-1",
                "ACCT-001",
                created_at="2026-08-16T08:00:00+00:00",
                subject="Delivery delayed and late",
            ),
            _ticket(
                "TKT-DELAY-NEW-2",
                "ACCT-001",
                created_at="2026-08-16T10:00:00+00:00",
                subject="Late delivery delay",
            ),
        ]
    )

    result = detect_proactive_issues(database, operations_user)
    alert = _single_alert(result.alerts, AlertType.SUPPORT_ISSUE_SPIKE)

    assert alert.supporting_metrics["category"] == "delivery_delay"
    assert alert.supporting_metrics["latest_date"] == "2026-08-16"
    assert alert.supporting_metrics["latest_count"] == 2
    assert alert.supporting_metrics["baseline_count"] == 1.0
    assert alert.explanation_data["basis"] == "observed-date baseline"
    assert alert.explanation_data["observed_dates"] == (
        "2026-08-14",
        "2026-08-15",
        "2026-08-16",
    )
    _assert_alert_is_metric_backed(alert)


def test_insufficient_history_scenario_uses_transparent_small_sample_warning(
    operations_user: UserContext,
) -> None:
    database = _FakeDatabase(
        tickets=[
            _ticket("TKT-CANCEL-1", "ACCT-001", subject="Cancellation complaint"),
            _ticket("TKT-CANCEL-2", "ACCT-001", subject="Cancel request complaint"),
        ]
    )

    result = detect_proactive_issues(database, operations_user)
    alert = _single_alert(result.alerts, AlertType.SUPPORT_ISSUE_SPIKE)

    assert any("fewer than three observed ticket dates" in warning for warning in result.warnings)
    assert alert.supporting_metrics["category"] == "cancellation"
    assert alert.supporting_metrics["baseline_count"] is None
    assert alert.explanation_data["basis"] == "small-sample latest-day count heuristic"
    _assert_alert_is_metric_backed(alert)


def test_dataset_reference_time_used_for_detection(operations_user: UserContext) -> None:
    snapshot_time = datetime(2026, 8, 16, 15, 0, tzinfo=timezone.utc)
    database = _FakeDatabase(
        snapshot_time=snapshot_time,
        tickets=[
            _ticket(
                "TKT-REFERENCE",
                "ACCT-001",
                created_at="2026-08-16T08:30:00+00:00",
                severity="P1",
                subject="Urgent pickup issue",
            )
        ],
    )

    result = detect_proactive_issues(database, operations_user)
    alert = _single_alert(result.alerts, AlertType.HIGH_SEVERITY_APPROACHING_SLA)

    assert result.reference_time == snapshot_time
    assert alert.detected_at_reference_time == snapshot_time
    assert alert.supporting_metrics["minimum_remaining_hours"] == 1.5


def test_customer_role_denied_access(customer_user: UserContext) -> None:
    database = _FakeDatabase(tickets=[_ticket("TKT-001", "ACCT-001")])

    with pytest.raises(AccessDeniedError):
        detect_proactive_issues(database, customer_user)


def test_authorized_internal_user_allowed_access(operations_user: UserContext) -> None:
    database = _FakeDatabase(
        tickets=[_ticket("TKT-001", "ACCT-001")],
        orders=[
            _order(
                "ORD-001",
                "ACCT-001",
                pickup_window_end="2026-08-16T09:00:00+00:00",
                pickup_actual_at="2026-08-16T10:00:00+00:00",
            )
        ],
    )

    result = detect_proactive_issues(database, operations_user)

    assert result.status is ProactiveDetectionStatus.OK
    assert result.accounts_scanned == ("ACCT-001", "ACCT-002", "ACCT-003", "ACCT-004")
    assert result.tickets_scanned == 1
    assert result.orders_scanned == 1


def test_alerts_contain_metrics_not_unsupported_llm_claims(operations_user: UserContext) -> None:
    database = _FakeDatabase(
        tickets=[
            _ticket("TKT-PICKUP-1", "ACCT-001", subject="Missed pickup by driver"),
            _ticket("TKT-PICKUP-2", "ACCT-002", subject="Pickup driver did not arrive"),
        ],
        orders=[
            _order(
                "ORD-DELAY-1",
                "ACCT-001",
                pickup_window_end="2026-08-16T09:00:00+00:00",
                pickup_actual_at="2026-08-16T11:00:00+00:00",
            ),
            _order(
                "ORD-DELAY-2",
                "ACCT-002",
                pickup_window_end="2026-08-16T09:00:00+00:00",
                pickup_actual_at="2026-08-16T10:30:00+00:00",
            ),
        ],
    )

    result = detect_proactive_issues(database, operations_user)

    assert result.alerts
    for alert in result.alerts:
        _assert_alert_is_metric_backed(alert)


def _ticket(
    ticket_id: str,
    account_id: str,
    *,
    created_at: str = "2026-08-16T10:00:00+00:00",
    status: str = "open",
    subject: str = "Support issue",
    description: str = "Customer complaint",
    severity: str | None = None,
) -> dict[str, Any]:
    ticket = {
        "ticket_id": ticket_id,
        "account_id": account_id,
        "created_at": created_at,
        "status": status,
        "subject": subject,
        "description": description,
    }
    if severity is not None:
        ticket["severity"] = severity
    return ticket


def _order(
    order_id: str,
    account_id: str,
    *,
    status: str = "open",
    carrier: str = "TestCarrier",
    pickup_window_end: str | None = None,
    pickup_actual_at: str | None = None,
) -> dict[str, Any]:
    order = {
        "order_id": order_id,
        "account_id": account_id,
        "status": status,
        "carrier": carrier,
    }
    if pickup_window_end is not None:
        order["pickup_window_end"] = pickup_window_end
    if pickup_actual_at is not None:
        order["pickup_actual_at"] = pickup_actual_at
    return order


def _single_alert(alerts: tuple[ProactiveAlert, ...], alert_type: AlertType) -> ProactiveAlert:
    matches = [alert for alert in alerts if alert.alert_type is alert_type]
    assert len(matches) == 1, f"Expected one {alert_type.value} alert, got {len(matches)}"
    return matches[0]


def _assert_alert_is_metric_backed(alert: ProactiveAlert) -> None:
    assert alert.alert_id.startswith("PAL-")
    assert alert.supporting_metrics
    assert "rule" in alert.explanation_data
    serialized = f"{alert.supporting_metrics} {alert.explanation_data}".lower()
    assert "llm" not in serialized
    assert "model inferred" not in serialized
    assert "unsupported claim" not in serialized
