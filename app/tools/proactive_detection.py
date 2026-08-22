"""Deterministic proactive issue detection for internal ParcelPilot users."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from enum import Enum
from hashlib import sha1
from math import isnan
import re
from typing import Any

from app.data.access_control import AccessDeniedError
from app.data.database import MAX_QUERY_LIMIT, ParcelPilotDatabase
from app.security.authentication import UserContext
from app.security.permissions import Permission, has_permission
from app.security.roles import INTERNAL_ROLES


DEFAULT_MAX_RECORDS_PER_ACCOUNT = min(500, MAX_QUERY_LIMIT)
DEFAULT_SLA_HOURS = 24.0
DEFAULT_HIGH_SEVERITY_SLA_HOURS = 8.0
DEFAULT_APPROACHING_SLA_HOURS = 2.0
DEFAULT_RECURRING_THRESHOLD = 2
DEFAULT_MULTI_CUSTOMER_THRESHOLD = 2
DEFAULT_SPIKE_MULTIPLIER = 2.0
DEFAULT_SPIKE_MIN_COUNT = 2
MIN_DAYS_FOR_STATISTICAL_SPIKE = 3

HIGH_SEVERITY_VALUES: frozenset[str] = frozenset(
    {"critical", "high", "urgent", "sev1", "sev_1", "p0", "p1"}
)
HIGH_SEVERITY_TERMS: frozenset[str] = frozenset(
    {
        "blocked",
        "critical",
        "escalate",
        "outage",
        "p0",
        "p1",
        "sev1",
        "urgent",
    }
)
CLOSED_STATUS_VALUES: frozenset[str] = frozenset(
    {"closed", "resolved", "done", "completed", "cancelled", "canceled"}
)


class ProactiveDetectionStatus(str, Enum):
    """Outcome status for proactive detection."""

    OK = "ok"


class AlertType(str, Enum):
    """Supported proactive alert categories."""

    HIGH_SEVERITY_APPROACHING_SLA = "high_severity_approaching_sla"
    SLA_BREACH = "sla_breach"
    RECURRING_ISSUE_CATEGORY = "recurring_issue_category"
    SUPPORT_ISSUE_SPIKE = "support_issue_spike"
    MULTI_CUSTOMER_SIMILAR_ISSUE = "multi_customer_similar_issue"
    OPERATIONAL_PATTERN = "operational_pattern"


class AlertSeverity(str, Enum):
    """Severity levels for proactive alerts."""

    INFO = "info"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass(frozen=True, slots=True)
class DetectionConfig:
    """Thresholds for deterministic proactive detection."""

    default_sla_hours: float = DEFAULT_SLA_HOURS
    high_severity_sla_hours: float = DEFAULT_HIGH_SEVERITY_SLA_HOURS
    approaching_sla_hours: float = DEFAULT_APPROACHING_SLA_HOURS
    recurring_threshold: int = DEFAULT_RECURRING_THRESHOLD
    multi_customer_threshold: int = DEFAULT_MULTI_CUSTOMER_THRESHOLD
    spike_multiplier: float = DEFAULT_SPIKE_MULTIPLIER
    spike_min_count: int = DEFAULT_SPIKE_MIN_COUNT
    max_records_per_account: int = DEFAULT_MAX_RECORDS_PER_ACCOUNT


@dataclass(frozen=True, slots=True)
class ProactiveAlert:
    """Structured proactive alert for later LLM/UI summarization."""

    alert_id: str
    alert_type: AlertType
    severity: AlertSeverity
    affected_accounts: tuple[str, ...]
    affected_ticket_ids: tuple[str, ...]
    supporting_metrics: dict[str, Any]
    detected_at_reference_time: datetime
    explanation_data: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ProactiveDetectionResult:
    """Result of deterministic proactive detection."""

    status: ProactiveDetectionStatus
    alerts: tuple[ProactiveAlert, ...]
    reference_time: datetime
    warnings: tuple[str, ...] = ()
    accounts_scanned: tuple[str, ...] = ()
    tickets_scanned: int = 0
    orders_scanned: int = 0


def detect_proactive_issues(
    database: ParcelPilotDatabase,
    user_context: UserContext,
    *,
    config: DetectionConfig | None = None,
) -> ProactiveDetectionResult:
    """Detect proactive operational alerts for authorized internal users only."""

    _authorize_proactive_detection(user_context)
    normalized_config = config or DetectionConfig()
    reference_time = database.get_snapshot_time()
    account_ids = tuple(sorted(user_context.authorized_account_ids))
    tickets = _load_tickets(database, account_ids, limit=normalized_config.max_records_per_account)
    orders = _load_orders(database, account_ids, limit=normalized_config.max_records_per_account)
    warnings = _dataset_warnings(tickets)

    categorized_tickets = [_annotate_ticket(ticket, reference_time) for ticket in tickets]
    alerts: list[ProactiveAlert] = []
    alerts.extend(_detect_sla_alerts(categorized_tickets, reference_time, normalized_config))
    alerts.extend(_detect_recurring_categories(categorized_tickets, reference_time, normalized_config))
    alerts.extend(_detect_issue_spikes(categorized_tickets, reference_time, normalized_config, warnings))
    alerts.extend(_detect_multi_customer_issues(categorized_tickets, reference_time, normalized_config))
    alerts.extend(_detect_operational_patterns(orders, reference_time))

    return ProactiveDetectionResult(
        status=ProactiveDetectionStatus.OK,
        alerts=tuple(_sort_alerts(alerts)),
        reference_time=reference_time,
        warnings=tuple(dict.fromkeys(warnings)),
        accounts_scanned=account_ids,
        tickets_scanned=len(tickets),
        orders_scanned=len(orders),
    )


def _detect_sla_alerts(
    tickets: Sequence[Mapping[str, Any]],
    reference_time: datetime,
    config: DetectionConfig,
) -> tuple[ProactiveAlert, ...]:
    approaching: list[Mapping[str, Any]] = []
    breached: list[Mapping[str, Any]] = []

    for ticket in tickets:
        if not _is_open_status(ticket.get("status")) or _is_missing(ticket.get("created_at")):
            continue

        created_at = _parse_datetime(ticket["created_at"], reference_time=reference_time)
        is_high_severity = bool(ticket.get("_is_high_severity"))
        sla_hours = config.high_severity_sla_hours if is_high_severity else config.default_sla_hours
        deadline_at = created_at + timedelta(hours=sla_hours)
        remaining_hours = _hours_between(reference_time, deadline_at)

        annotated_ticket = {
            **ticket,
            "_sla_hours_used": sla_hours,
            "_sla_deadline_at": deadline_at,
            "_sla_remaining_hours": remaining_hours,
        }

        if remaining_hours < 0:
            breached.append(annotated_ticket)
        elif is_high_severity and remaining_hours <= config.approaching_sla_hours:
            approaching.append(annotated_ticket)

    alerts: list[ProactiveAlert] = []
    if approaching:
        alerts.append(
            _ticket_alert(
                AlertType.HIGH_SEVERITY_APPROACHING_SLA,
                AlertSeverity.HIGH,
                approaching,
                reference_time,
                metrics={
                    "ticket_count": len(approaching),
                    "approaching_sla_hours": config.approaching_sla_hours,
                    "high_severity_sla_hours_used": config.high_severity_sla_hours,
                    "minimum_remaining_hours": min(
                        ticket["_sla_remaining_hours"] for ticket in approaching
                    ),
                },
                explanation={
                    "rule": "Open high-severity tickets within the configured approaching-SLA window.",
                    "severity_basis": _severity_basis(approaching),
                    "sla_basis": "Configured deterministic threshold; policy entitlement is not decided here.",
                },
            )
        )

    if breached:
        alerts.append(
            _ticket_alert(
                AlertType.SLA_BREACH,
                AlertSeverity.CRITICAL,
                breached,
                reference_time,
                metrics={
                    "ticket_count": len(breached),
                    "default_sla_hours_used": config.default_sla_hours,
                    "high_severity_sla_hours_used": config.high_severity_sla_hours,
                    "maximum_overdue_hours": abs(
                        min(ticket["_sla_remaining_hours"] for ticket in breached)
                    ),
                },
                explanation={
                    "rule": "Open tickets whose configured SLA deadline is before the dataset snapshot time.",
                    "sla_basis": "Configured deterministic threshold; policy entitlement is not decided here.",
                },
            )
        )

    return tuple(alerts)


def _detect_recurring_categories(
    tickets: Sequence[Mapping[str, Any]],
    reference_time: datetime,
    config: DetectionConfig,
) -> tuple[ProactiveAlert, ...]:
    by_category = _group_tickets_by_category(tickets)
    alerts: list[ProactiveAlert] = []

    for category, category_tickets in sorted(by_category.items()):
        if category == "other" or len(category_tickets) < config.recurring_threshold:
            continue
        alerts.append(
            _ticket_alert(
                AlertType.RECURRING_ISSUE_CATEGORY,
                AlertSeverity.MEDIUM,
                category_tickets,
                reference_time,
                metrics={
                    "category": category,
                    "ticket_count": len(category_tickets),
                    "threshold": config.recurring_threshold,
                    "affected_account_count": len(_account_ids(category_tickets)),
                },
                explanation={
                    "rule": "Same deterministic issue category appears at or above threshold.",
                    "category_keywords": CATEGORY_KEYWORDS[category],
                },
            )
        )

    return tuple(alerts)


def _detect_issue_spikes(
    tickets: Sequence[Mapping[str, Any]],
    reference_time: datetime,
    config: DetectionConfig,
    warnings: list[str],
) -> tuple[ProactiveAlert, ...]:
    dated_tickets = [
        ticket for ticket in tickets if not _is_missing(ticket.get("created_at"))
    ]
    observed_dates = sorted(
        {
            _parse_datetime(ticket["created_at"], reference_time=reference_time).date()
            for ticket in dated_tickets
        }
    )
    if not observed_dates:
        warnings.append("Cannot evaluate support-issue spikes because tickets lack created_at values.")
        return ()

    if len(observed_dates) < MIN_DAYS_FOR_STATISTICAL_SPIKE:
        warnings.append(
            "Dataset has fewer than three observed ticket dates; spike alerts use a transparent small-sample heuristic."
        )

    latest_date = observed_dates[-1]
    by_category = _group_tickets_by_category(dated_tickets)
    alerts: list[ProactiveAlert] = []

    for category, category_tickets in sorted(by_category.items()):
        if category == "other":
            continue

        daily_counts = Counter(
            _parse_datetime(ticket["created_at"], reference_time=reference_time).date()
            for ticket in category_tickets
        )
        latest_count = daily_counts.get(latest_date, 0)
        previous_counts = [
            count for day, count in daily_counts.items() if day != latest_date
        ]

        if len(observed_dates) >= MIN_DAYS_FOR_STATISTICAL_SPIKE and previous_counts:
            baseline = sum(previous_counts) / len(previous_counts)
            triggered = (
                latest_count >= config.spike_min_count
                and baseline > 0
                and latest_count >= baseline * config.spike_multiplier
            )
            basis = "observed-date baseline"
        else:
            baseline = None
            triggered = latest_count >= config.spike_min_count
            basis = "small-sample latest-day count heuristic"

        if not triggered:
            continue

        latest_tickets = [
            ticket
            for ticket in category_tickets
            if _parse_datetime(ticket["created_at"], reference_time=reference_time).date()
            == latest_date
        ]
        alerts.append(
            _ticket_alert(
                AlertType.SUPPORT_ISSUE_SPIKE,
                AlertSeverity.MEDIUM,
                latest_tickets,
                reference_time,
                metrics={
                    "category": category,
                    "latest_date": latest_date.isoformat(),
                    "latest_count": latest_count,
                    "baseline_count": baseline,
                    "spike_multiplier": config.spike_multiplier,
                    "minimum_count": config.spike_min_count,
                },
                explanation={
                    "rule": "Latest observed ticket date is elevated for the category.",
                    "basis": basis,
                    "observed_dates": tuple(day.isoformat() for day in observed_dates),
                },
            )
        )

    return tuple(alerts)


def _detect_multi_customer_issues(
    tickets: Sequence[Mapping[str, Any]],
    reference_time: datetime,
    config: DetectionConfig,
) -> tuple[ProactiveAlert, ...]:
    by_category = _group_tickets_by_category(tickets)
    alerts: list[ProactiveAlert] = []

    for category, category_tickets in sorted(by_category.items()):
        accounts = _account_ids(category_tickets)
        if category == "other" or len(accounts) < config.multi_customer_threshold:
            continue
        alerts.append(
            _ticket_alert(
                AlertType.MULTI_CUSTOMER_SIMILAR_ISSUE,
                AlertSeverity.HIGH,
                category_tickets,
                reference_time,
                metrics={
                    "category": category,
                    "affected_account_count": len(accounts),
                    "ticket_count": len(category_tickets),
                    "threshold": config.multi_customer_threshold,
                },
                explanation={
                    "rule": "Same deterministic issue category affects multiple authorized accounts.",
                    "category_keywords": CATEGORY_KEYWORDS[category],
                },
            )
        )

    return tuple(alerts)


def _detect_operational_patterns(
    orders: Sequence[Mapping[str, Any]],
    reference_time: datetime,
) -> tuple[ProactiveAlert, ...]:
    delayed_pickups: list[Mapping[str, Any]] = []
    for order in orders:
        if _is_missing(order.get("pickup_window_end")) or _is_missing(order.get("pickup_actual_at")):
            continue
        pickup_window_end = _parse_datetime(order["pickup_window_end"], reference_time=reference_time)
        pickup_actual_at = _parse_datetime(order["pickup_actual_at"], reference_time=reference_time)
        if pickup_actual_at > pickup_window_end:
            delayed_pickups.append(
                {
                    **order,
                    "_pickup_delay_hours": _hours_between(pickup_window_end, pickup_actual_at),
                }
            )

    alerts: list[ProactiveAlert] = []
    if len(delayed_pickups) >= DEFAULT_RECURRING_THRESHOLD:
        carrier_counts = Counter(_text(order.get("carrier")) or "unknown" for order in delayed_pickups)
        alerts.append(
            ProactiveAlert(
                alert_id=_alert_id(
                    AlertType.OPERATIONAL_PATTERN,
                    "pickup_delay",
                    _order_ids(delayed_pickups),
                ),
                alert_type=AlertType.OPERATIONAL_PATTERN,
                severity=AlertSeverity.MEDIUM,
                affected_accounts=_account_ids(delayed_pickups),
                affected_ticket_ids=(),
                supporting_metrics={
                    "pattern": "pickup_delay",
                    "delayed_order_count": len(delayed_pickups),
                    "carrier_counts": dict(sorted(carrier_counts.items())),
                    "maximum_pickup_delay_hours": max(
                        order["_pickup_delay_hours"] for order in delayed_pickups
                    ),
                },
                detected_at_reference_time=reference_time,
                explanation_data={
                    "rule": "Multiple orders have pickup_actual_at after pickup_window_end.",
                    "affected_order_ids": _order_ids(delayed_pickups),
                },
            )
        )

    cancelled_orders = [
        order
        for order in orders
        if "cancel" in _text(order.get("status")) or not _is_missing(order.get("cancellation_requested_at"))
    ]
    if len(cancelled_orders) >= DEFAULT_RECURRING_THRESHOLD:
        alerts.append(
            ProactiveAlert(
                alert_id=_alert_id(
                    AlertType.OPERATIONAL_PATTERN,
                    "cancellation_cluster",
                    _order_ids(cancelled_orders),
                ),
                alert_type=AlertType.OPERATIONAL_PATTERN,
                severity=AlertSeverity.INFO,
                affected_accounts=_account_ids(cancelled_orders),
                affected_ticket_ids=(),
                supporting_metrics={
                    "pattern": "cancellation_cluster",
                    "order_count": len(cancelled_orders),
                    "affected_account_count": len(_account_ids(cancelled_orders)),
                },
                detected_at_reference_time=reference_time,
                explanation_data={
                    "rule": "Multiple orders show cancellation status or cancellation_requested_at.",
                    "affected_order_ids": _order_ids(cancelled_orders),
                },
            )
        )

    return tuple(alerts)


CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "pickup": ("pickup", "pick-up", "missed pickup", "driver"),
    "cancellation": ("cancel", "cancellation"),
    "service_credit": ("credit", "refund", "fee", "charge"),
    "bulk_upload": ("bulk upload", "csv", "spreadsheet", "upload"),
    "delivery_delay": ("delay", "late", "delayed", "delivery"),
    "integration": ("api", "webhook", "integration"),
    "tracking": ("tracking", "status update", "scan"),
}


def _annotate_ticket(ticket: Mapping[str, Any], reference_time: datetime) -> dict[str, Any]:
    category, matched_terms = _issue_category(ticket)
    return {
        **dict(ticket),
        "_category": category,
        "_category_terms": matched_terms,
        "_is_high_severity": _is_high_severity_ticket(ticket),
        "_age_hours": _ticket_age_hours(ticket, reference_time),
    }


def _issue_category(record: Mapping[str, Any]) -> tuple[str, tuple[str, ...]]:
    text = " ".join(
        _text(record.get(field))
        for field in ("subject", "description", "historical_resolution", "notes", "status")
    )
    matched_categories: list[tuple[str, tuple[str, ...]]] = []
    for category, keywords in CATEGORY_KEYWORDS.items():
        matched = tuple(keyword for keyword in keywords if keyword in text)
        if matched:
            matched_categories.append((category, matched))

    if not matched_categories:
        return "other", ()

    matched_categories.sort(key=lambda item: len(item[1]), reverse=True)
    return matched_categories[0]


def _is_high_severity_ticket(ticket: Mapping[str, Any]) -> bool:
    severity = _text(ticket.get("severity")).replace("-", "_")
    if severity in HIGH_SEVERITY_VALUES:
        return True

    text = " ".join(_text(ticket.get(field)) for field in ("subject", "description"))
    tokens = frozenset(re.findall(r"[a-z0-9_]+", text.replace("-", "_")))
    return bool(tokens.intersection(HIGH_SEVERITY_TERMS))


def _ticket_age_hours(ticket: Mapping[str, Any], reference_time: datetime) -> float | None:
    if _is_missing(ticket.get("created_at")):
        return None
    created_at = _parse_datetime(ticket["created_at"], reference_time=reference_time)
    return _hours_between(created_at, reference_time)


def _group_tickets_by_category(
    tickets: Sequence[Mapping[str, Any]],
) -> dict[str, list[Mapping[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for ticket in tickets:
        grouped[str(ticket.get("_category", "other"))].append(ticket)
    return grouped


def _ticket_alert(
    alert_type: AlertType,
    severity: AlertSeverity,
    tickets: Sequence[Mapping[str, Any]],
    reference_time: datetime,
    *,
    metrics: Mapping[str, Any],
    explanation: Mapping[str, Any],
) -> ProactiveAlert:
    return ProactiveAlert(
        alert_id=_alert_id(alert_type, metrics.get("category", ""), _ticket_ids(tickets)),
        alert_type=alert_type,
        severity=severity,
        affected_accounts=_account_ids(tickets),
        affected_ticket_ids=_ticket_ids(tickets),
        supporting_metrics=_clean_mapping(metrics),
        detected_at_reference_time=reference_time,
        explanation_data=_clean_mapping(explanation),
    )


def _authorize_proactive_detection(user_context: UserContext) -> None:
    allowed_by_role = user_context.role in INTERNAL_ROLES
    allowed_by_permissions = (
        has_permission(user_context.role, Permission.VIEW_PROACTIVE_ALERTS)
        and Permission.VIEW_PROACTIVE_ALERTS in user_context.permissions
    )
    if not allowed_by_role or not allowed_by_permissions:
        raise AccessDeniedError()


def _load_tickets(
    database: ParcelPilotDatabase,
    account_ids: Sequence[str],
    *,
    limit: int,
) -> tuple[dict[str, Any], ...]:
    records: list[dict[str, Any]] = []
    for account_id in account_ids:
        records.extend(_records_from_frame(database.get_tickets_for_account(account_id, limit=limit)))
    return tuple(records)


def _load_orders(
    database: ParcelPilotDatabase,
    account_ids: Sequence[str],
    *,
    limit: int,
) -> tuple[dict[str, Any], ...]:
    records: list[dict[str, Any]] = []
    for account_id in account_ids:
        records.extend(_records_from_frame(database.get_orders_for_account(account_id, limit=limit)))
    return tuple(records)


def _dataset_warnings(tickets: Sequence[Mapping[str, Any]]) -> list[str]:
    warnings: list[str] = []
    if not tickets:
        warnings.append("No tickets were available in the authorized account scope.")
        return warnings

    if not any("severity" in ticket and not _is_missing(ticket.get("severity")) for ticket in tickets):
        warnings.append(
            "Ticket severity field is absent or empty; high-severity detection uses explicit urgency keywords."
        )
    if not any(
        "sla_deadline_at" in ticket and not _is_missing(ticket.get("sla_deadline_at"))
        for ticket in tickets
    ):
        warnings.append(
            "Structured ticket SLA deadlines are absent; SLA alerts use configured deterministic thresholds from created_at."
        )
    return warnings


def _severity_basis(tickets: Sequence[Mapping[str, Any]]) -> str:
    if any("severity" in ticket and not _is_missing(ticket.get("severity")) for ticket in tickets):
        return "severity field or urgency keywords"
    return "urgency keywords because severity field is unavailable"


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


def _parse_datetime(value: Any, *, reference_time: datetime) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, date):
        parsed = datetime.combine(value, datetime.min.time())
    elif hasattr(value, "to_pydatetime"):
        parsed = value.to_pydatetime()
    else:
        parsed = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))

    if parsed.tzinfo is None and reference_time.tzinfo is not None:
        parsed = parsed.replace(tzinfo=reference_time.tzinfo)
    return parsed


def _hours_between(start: datetime, end: datetime) -> float:
    if start.tzinfo is None and end.tzinfo is not None:
        start = start.replace(tzinfo=end.tzinfo)
    if end.tzinfo is None and start.tzinfo is not None:
        end = end.replace(tzinfo=start.tzinfo)
    return (end - start).total_seconds() / 3600


def _is_open_status(status: Any) -> bool:
    normalized = _text(status)
    return normalized not in CLOSED_STATUS_VALUES


def _text(value: Any) -> str:
    if _is_missing(value):
        return ""
    return str(value).strip().lower()


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, float):
        return isnan(value)
    return False


def _ticket_ids(tickets: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    return tuple(sorted(_non_empty_values(tickets, "ticket_id")))


def _order_ids(orders: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    return tuple(sorted(_non_empty_values(orders, "order_id")))


def _account_ids(records: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    return tuple(sorted(_non_empty_values(records, "account_id")))


def _non_empty_values(records: Sequence[Mapping[str, Any]], field: str) -> set[str]:
    values: set[str] = set()
    for record in records:
        value = record.get(field)
        if not _is_missing(value):
            values.add(str(value).strip())
    return values


def _alert_id(alert_type: AlertType, discriminator: Any, ids: Sequence[str]) -> str:
    raw = "|".join([alert_type.value, str(discriminator), *ids])
    digest = sha1(raw.encode("utf-8")).hexdigest()[:12].upper()
    return f"PAL-{digest}"


def _sort_alerts(alerts: Sequence[ProactiveAlert]) -> tuple[ProactiveAlert, ...]:
    severity_rank = {
        AlertSeverity.CRITICAL: 0,
        AlertSeverity.HIGH: 1,
        AlertSeverity.MEDIUM: 2,
        AlertSeverity.INFO: 3,
    }
    return tuple(
        sorted(
            alerts,
            key=lambda alert: (
                severity_rank[alert.severity],
                alert.alert_type.value,
                alert.alert_id,
            ),
        )
    )


def _clean_mapping(values: Mapping[str, Any]) -> dict[str, Any]:
    return {str(key): _clean_value(value) for key, value in values.items()}


def _clean_value(value: Any) -> Any:
    if isinstance(value, datetime | date):
        return value.isoformat()
    if isinstance(value, Mapping):
        return _clean_mapping(value)
    if isinstance(value, tuple | list | set):
        return tuple(_clean_value(item) for item in value)
    return value


__all__ = [
    "AlertSeverity",
    "AlertType",
    "DEFAULT_APPROACHING_SLA_HOURS",
    "DEFAULT_HIGH_SEVERITY_SLA_HOURS",
    "DEFAULT_MAX_RECORDS_PER_ACCOUNT",
    "DEFAULT_MULTI_CUSTOMER_THRESHOLD",
    "DEFAULT_RECURRING_THRESHOLD",
    "DEFAULT_SLA_HOURS",
    "DEFAULT_SPIKE_MIN_COUNT",
    "DEFAULT_SPIKE_MULTIPLIER",
    "DetectionConfig",
    "MIN_DAYS_FOR_STATISTICAL_SPIKE",
    "ProactiveAlert",
    "ProactiveDetectionResult",
    "ProactiveDetectionStatus",
    "detect_proactive_issues",
]
