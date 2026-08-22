"""Deterministic operational calculations for ParcelPilot tools.

These helpers perform arithmetic and time calculations that should not be
delegated to an LLM. They intentionally avoid policy interpretation: for
example, they can calculate a possible service-credit amount from explicit
inputs, but they do not decide whether a customer is entitled to that credit.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from math import isnan
from typing import Any

from app.data.database import ParcelPilotDatabase


DEFAULT_MONEY_QUANT = Decimal("0.01")
SECONDS_PER_HOUR = 3600
SECONDS_PER_DAY = 86400


class CalculationError(Exception):
    """Raised when a calculation receives invalid caller input."""


@dataclass(frozen=True, slots=True)
class DurationResult:
    """Normalized duration values for UI and downstream routing."""

    seconds: float
    minutes: float
    hours: float
    days: float
    is_negative: bool = False


@dataclass(frozen=True, slots=True)
class CalculationResult:
    """Typed result returned by deterministic calculation helpers."""

    calculation: str
    result: Any
    inputs_used: dict[str, Any] = field(default_factory=dict)
    reference_time: datetime | None = None
    warnings: tuple[str, ...] = ()
    missing_data: tuple[str, ...] = ()

    @property
    def has_missing_data(self) -> bool:
        """Whether required fields were unavailable for the calculation."""

        return bool(self.missing_data)


def calculate_pickup_delay(
    order_record: Mapping[str, Any],
) -> CalculationResult:
    """Calculate pickup delay against ``pickup_window_end``.

    A negative pickup difference is reported as zero delay with a warning,
    because early/on-time pickup is not a delay.
    """

    missing = _missing_fields(order_record, ("pickup_window_end", "pickup_actual_at"))
    if missing:
        return _result(
            "pickup_delay_duration",
            None,
            inputs=_select_inputs(order_record, ("order_id", "pickup_window_end", "pickup_actual_at")),
            missing=missing,
        )

    window_end = _parse_datetime(order_record["pickup_window_end"], "pickup_window_end")
    actual_at = _parse_datetime(order_record["pickup_actual_at"], "pickup_actual_at")
    raw_duration = actual_at - window_end
    warnings: list[str] = []

    if raw_duration.total_seconds() < 0:
        warnings.append("pickup_actual_at is before pickup_window_end; delay reported as zero.")
        raw_duration = timedelta(0)

    return _result(
        "pickup_delay_duration",
        _duration(raw_duration),
        inputs={
            **_select_inputs(order_record, ("order_id",)),
            "pickup_window_end": window_end,
            "pickup_actual_at": actual_at,
        },
        warnings=warnings,
    )


def calculate_delivery_delay(
    delivery_record: Mapping[str, Any],
    *,
    expected_field: str = "delivery_window_end",
    actual_field: str = "delivered_at",
) -> CalculationResult:
    """Calculate delivery delay from caller-specified expected/actual fields."""

    missing = _missing_fields(delivery_record, (expected_field, actual_field))
    if missing:
        return _result(
            "delivery_delay_duration",
            None,
            inputs=_select_inputs(delivery_record, ("order_id", expected_field, actual_field)),
            missing=missing,
            warnings=("Delivery fields are calculated only when present in supplied data.",),
        )

    expected_at = _parse_datetime(delivery_record[expected_field], expected_field)
    actual_at = _parse_datetime(delivery_record[actual_field], actual_field)
    raw_duration = actual_at - expected_at
    warnings: list[str] = []

    if raw_duration.total_seconds() < 0:
        warnings.append(f"{actual_field} is before {expected_field}; delay reported as zero.")
        raw_duration = timedelta(0)

    return _result(
        "delivery_delay_duration",
        _duration(raw_duration),
        inputs={
            **_select_inputs(delivery_record, ("order_id",)),
            expected_field: expected_at,
            actual_field: actual_at,
        },
        warnings=warnings,
    )


def calculate_time_window_duration(
    start_at: Any,
    end_at: Any,
    *,
    calculation_name: str = "time_window_duration",
) -> CalculationResult:
    """Calculate the duration between two explicit timestamps."""

    start = _parse_datetime(start_at, "start_at")
    end = _parse_datetime(end_at, "end_at")
    warnings: list[str] = []
    duration = end - start

    if duration.total_seconds() < 0:
        warnings.append("end_at is before start_at; duration is negative.")

    return _result(
        calculation_name,
        _duration(duration),
        inputs={"start_at": start, "end_at": end},
        warnings=warnings,
    )


def calculate_elapsed_since(
    started_at: Any,
    *,
    database: ParcelPilotDatabase | None = None,
    reference_time: Any | None = None,
    calculation_name: str = "elapsed_since",
) -> CalculationResult:
    """Calculate elapsed time from a timestamp to the dataset reference time."""

    resolved_reference_time, warnings, missing_reference = _resolve_reference_time(
        database=database,
        reference_time=reference_time,
    )
    if resolved_reference_time is None:
        return _result(
            calculation_name,
            None,
            inputs={"started_at": started_at},
            warnings=warnings,
            missing=missing_reference,
        )

    started = _parse_datetime(started_at, "started_at")
    duration = resolved_reference_time - started
    if duration.total_seconds() < 0:
        warnings.append("started_at is after reference_time; elapsed duration is negative.")

    return _result(
        calculation_name,
        _duration(duration),
        inputs={"started_at": started},
        reference_time=resolved_reference_time,
        warnings=warnings,
    )


def calculate_sla_status(
    ticket_record: Mapping[str, Any],
    *,
    sla_hours: int | float | Decimal | None = None,
    sla_deadline_at: Any | None = None,
    database: ParcelPilotDatabase | None = None,
    reference_time: Any | None = None,
) -> CalculationResult:
    """Calculate SLA elapsed/remaining time without deciding SLA policy.

    Callers must provide either an explicit ``sla_deadline_at`` or ``sla_hours``.
    The helper uses ``ticket_record['created_at']`` as the start when deriving a
    deadline from ``sla_hours``.
    """

    resolved_reference_time, warnings, missing_reference = _resolve_reference_time(
        database=database,
        reference_time=reference_time,
    )
    missing = list(missing_reference)
    if resolved_reference_time is None:
        return _result(
            "sla_status",
            None,
            inputs=_select_inputs(ticket_record, ("ticket_id", "created_at")),
            warnings=warnings,
            missing=missing,
        )

    deadline_at: datetime | None = None
    created_at: datetime | None = None
    normalized_sla_hours: Decimal | None = None

    if sla_deadline_at is not None:
        deadline_at = _parse_datetime(sla_deadline_at, "sla_deadline_at")
        if not _is_missing(ticket_record.get("created_at")):
            created_at = _parse_datetime(ticket_record["created_at"], "created_at")
    elif sla_hours is not None:
        if _is_missing(ticket_record.get("created_at")):
            missing.append("created_at")
        else:
            created_at = _parse_datetime(ticket_record["created_at"], "created_at")
            normalized_sla_hours = _to_decimal(sla_hours, "sla_hours")
            deadline_at = created_at + timedelta(hours=float(normalized_sla_hours))
    else:
        missing.append("sla_deadline_at_or_sla_hours")

    if missing or deadline_at is None:
        return _result(
            "sla_status",
            None,
            inputs={
                **_select_inputs(ticket_record, ("ticket_id", "created_at", "status")),
                "sla_hours": normalized_sla_hours,
                "sla_deadline_at": sla_deadline_at,
            },
            reference_time=resolved_reference_time,
            warnings=warnings,
            missing=missing,
        )

    remaining = deadline_at - resolved_reference_time
    elapsed = None if created_at is None else resolved_reference_time - created_at
    result = {
        "deadline_at": deadline_at,
        "deadline_passed": remaining.total_seconds() < 0,
        "remaining": _duration(remaining),
        "elapsed": _duration(elapsed) if elapsed is not None else None,
    }

    return _result(
        "sla_status",
        result,
        inputs={
            **_select_inputs(ticket_record, ("ticket_id", "created_at", "status")),
            "sla_hours": normalized_sla_hours,
            "sla_deadline_at": deadline_at,
        },
        reference_time=resolved_reference_time,
        warnings=warnings,
    )


def calculate_service_credit_amount(
    base_amount: int | float | Decimal | str,
    *,
    percentage: int | float | Decimal | str | None = None,
    fixed_amount: int | float | Decimal | str | None = None,
    cap_amount: int | float | Decimal | str | None = None,
    currency: str = "INR",
) -> CalculationResult:
    """Calculate a numeric service-credit amount from explicit rule inputs."""

    if percentage is None and fixed_amount is None:
        return _result(
            "service_credit_amount",
            None,
            inputs={
                "base_amount": base_amount,
                "percentage": percentage,
                "fixed_amount": fixed_amount,
                "cap_amount": cap_amount,
                "currency": currency,
            },
            missing=("percentage_or_fixed_amount",),
            warnings=("This calculation does not determine credit eligibility.",),
        )

    normalized_base = _to_decimal(base_amount, "base_amount")
    calculated = Decimal("0")
    inputs: dict[str, Any] = {
        "base_amount": normalized_base,
        "currency": currency,
    }

    if percentage is not None:
        normalized_percentage = _to_decimal(percentage, "percentage")
        calculated += normalized_base * normalized_percentage / Decimal("100")
        inputs["percentage"] = normalized_percentage

    if fixed_amount is not None:
        normalized_fixed_amount = _to_decimal(fixed_amount, "fixed_amount")
        calculated += normalized_fixed_amount
        inputs["fixed_amount"] = normalized_fixed_amount

    if cap_amount is not None:
        normalized_cap_amount = _to_decimal(cap_amount, "cap_amount")
        calculated = min(calculated, normalized_cap_amount)
        inputs["cap_amount"] = normalized_cap_amount

    result = {
        "amount": calculated.quantize(DEFAULT_MONEY_QUANT, rounding=ROUND_HALF_UP),
        "currency": currency,
    }
    return _result(
        "service_credit_amount",
        result,
        inputs=inputs,
        warnings=("This calculation does not determine credit eligibility.",),
    )


def calculate_percentage(
    numerator: int | float | Decimal | str,
    denominator: int | float | Decimal | str,
    *,
    precision: int = 2,
) -> CalculationResult:
    """Calculate a safe percentage with divide-by-zero handling."""

    normalized_denominator = _to_decimal(denominator, "denominator")
    inputs = {
        "numerator": _to_decimal(numerator, "numerator"),
        "denominator": normalized_denominator,
        "precision": precision,
    }

    if normalized_denominator == 0:
        return _result(
            "percentage",
            None,
            inputs=inputs,
            missing=("nonzero_denominator",),
            warnings=("Cannot calculate percentage with denominator zero.",),
        )

    quant = Decimal("1").scaleb(-precision)
    percentage = (inputs["numerator"] / normalized_denominator * Decimal("100")).quantize(
        quant,
        rounding=ROUND_HALF_UP,
    )
    return _result("percentage", percentage, inputs=inputs)


def calculate_count(
    items: Collection[Any] | Sequence[Any],
    *,
    calculation_name: str = "count",
) -> CalculationResult:
    """Count a supplied collection deterministically."""

    count = len(items)
    return _result(calculation_name, count, inputs={"counted_type": type(items).__name__})


def _resolve_reference_time(
    *,
    database: ParcelPilotDatabase | None,
    reference_time: Any | None,
) -> tuple[datetime | None, list[str], tuple[str, ...]]:
    warnings: list[str] = []

    if reference_time is not None:
        return _parse_datetime(reference_time, "reference_time"), warnings, ()

    if database is not None:
        return database.get_snapshot_time(), warnings, ()

    warnings.append("No reference_time or database snapshot time was provided.")
    return None, warnings, ("reference_time",)


def _duration(delta: timedelta) -> DurationResult:
    seconds = delta.total_seconds()
    return DurationResult(
        seconds=seconds,
        minutes=seconds / 60,
        hours=seconds / SECONDS_PER_HOUR,
        days=seconds / SECONDS_PER_DAY,
        is_negative=seconds < 0,
    )


def _result(
    calculation: str,
    result: Any,
    *,
    inputs: Mapping[str, Any],
    reference_time: datetime | None = None,
    warnings: Sequence[str] = (),
    missing: Sequence[str] = (),
) -> CalculationResult:
    return CalculationResult(
        calculation=calculation,
        result=_clean_value(result),
        inputs_used={key: _clean_value(value) for key, value in inputs.items()},
        reference_time=reference_time,
        warnings=tuple(warnings),
        missing_data=tuple(missing),
    )


def _select_inputs(record: Mapping[str, Any], fields: Sequence[str]) -> dict[str, Any]:
    return {field: record.get(field) for field in fields if field in record}


def _missing_fields(record: Mapping[str, Any], fields: Sequence[str]) -> tuple[str, ...]:
    return tuple(field for field in fields if field not in record or _is_missing(record[field]))


def _parse_datetime(value: Any, field_name: str) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime.combine(value, datetime.min.time())
    if isinstance(value, str):
        normalized = value.strip()
        if not normalized:
            raise CalculationError(f"{field_name} must not be empty.")
        try:
            return datetime.fromisoformat(normalized.replace("Z", "+00:00"))
        except ValueError as exc:
            raise CalculationError(f"{field_name} must be an ISO datetime string.") from exc
    if hasattr(value, "to_pydatetime"):
        return value.to_pydatetime()
    raise CalculationError(f"{field_name} must be a datetime-compatible value.")


def _to_decimal(value: int | float | Decimal | str, field_name: str) -> Decimal:
    if isinstance(value, bool):
        raise CalculationError(f"{field_name} must be numeric, not boolean.")
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise CalculationError(f"{field_name} must be numeric.") from exc


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, float):
        return isnan(value)
    return False


def _clean_value(value: Any) -> Any:
    if isinstance(value, DurationResult):
        return {
            "seconds": value.seconds,
            "minutes": value.minutes,
            "hours": value.hours,
            "days": value.days,
            "is_negative": value.is_negative,
        }
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(key): _clean_value(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return tuple(_clean_value(item) for item in value)
    return value


__all__ = [
    "CalculationError",
    "CalculationResult",
    "DEFAULT_MONEY_QUANT",
    "DurationResult",
    "SECONDS_PER_DAY",
    "SECONDS_PER_HOUR",
    "calculate_count",
    "calculate_delivery_delay",
    "calculate_elapsed_since",
    "calculate_percentage",
    "calculate_pickup_delay",
    "calculate_service_credit_amount",
    "calculate_sla_status",
    "calculate_time_window_duration",
]
