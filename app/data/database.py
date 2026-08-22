"""Safe DuckDB access layer for ParcelPilot structured data."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Sequence

from app.data.loader import DEFAULT_WORKBOOK_PATH, ParcelPilotDataset, load_parcelpilot_dataset

if TYPE_CHECKING:
    import pandas as pd


DEFAULT_QUERY_LIMIT = 100
MAX_QUERY_LIMIT = 500
CORE_TABLES: frozenset[str] = frozenset({"accounts", "orders", "tickets"})
PRIMARY_KEYS: dict[str, str] = {
    "accounts": "account_id",
    "orders": "order_id",
    "tickets": "ticket_id",
}
ORDER_DATE_COLUMNS: frozenset[str] = frozenset(
    {
        "booked_at",
        "pickup_window_start",
        "pickup_window_end",
        "pickup_actual_at",
        "cancellation_requested_at",
    }
)
TICKET_DATE_COLUMNS: frozenset[str] = frozenset(
    {
        "created_at",
        "last_customer_message_at",
    }
)


class ParcelPilotDatabaseError(Exception):
    """Base class for structured-data access errors."""


class DatabaseDependencyError(ParcelPilotDatabaseError):
    """Raised when DuckDB or pandas dependencies are unavailable."""


class DatabaseInitializationError(ParcelPilotDatabaseError):
    """Raised when the dataset cannot be loaded into DuckDB."""


class InvalidFilterError(ParcelPilotDatabaseError):
    """Raised when a requested safe filter is not supported by the dataset."""


DateLike = datetime | date | str


@dataclass(frozen=True, slots=True)
class DateRange:
    """Inclusive lower and upper bounds for a timestamp/date column."""

    start: DateLike | None = None
    end: DateLike | None = None


class ParcelPilotDatabase:
    """Domain-specific DuckDB interface for ParcelPilot structured data.

    The class intentionally exposes only deterministic data-access methods.
    It does not accept arbitrary SQL from callers.
    """

    def __init__(
        self,
        dataset: ParcelPilotDataset,
        *,
        database_path: str | Path = ":memory:",
    ) -> None:
        self._duckdb = _import_duckdb()
        self._pd = _import_pandas()
        self._snapshot_time = dataset.snapshot_time
        self._connection = self._connect(database_path)
        self._columns: dict[str, frozenset[str]] = {}
        self._load_dataset(dataset)

    @classmethod
    def from_dataset(
        cls,
        dataset: ParcelPilotDataset,
        *,
        database_path: str | Path = ":memory:",
    ) -> ParcelPilotDatabase:
        """Create a database from an already loaded dataset."""

        return cls(dataset, database_path=database_path)

    @classmethod
    def from_workbook(
        cls,
        workbook_path: str | Path = DEFAULT_WORKBOOK_PATH,
        *,
        database_path: str | Path = ":memory:",
    ) -> ParcelPilotDatabase:
        """Load the assessment workbook and initialize DuckDB."""

        return cls(load_parcelpilot_dataset(workbook_path), database_path=database_path)

    def close(self) -> None:
        """Close the underlying DuckDB connection."""

        self._connection.close()

    def __enter__(self) -> ParcelPilotDatabase:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()

    def get_snapshot_time(self) -> datetime:
        """Return the dataset snapshot/reference time."""

        return self._snapshot_time

    def get_account(self, account_id: str) -> dict[str, Any] | None:
        """Return one account by account ID, or ``None`` if absent."""

        return self._get_by_id("accounts", "account_id", account_id)

    def get_order(self, order_id: str) -> dict[str, Any] | None:
        """Return one order by order ID, or ``None`` if absent."""

        return self._get_by_id("orders", "order_id", order_id)

    def get_ticket(self, ticket_id: str) -> dict[str, Any] | None:
        """Return one ticket by ticket ID, or ``None`` if absent."""

        return self._get_by_id("tickets", "ticket_id", ticket_id)

    def get_orders_for_account(
        self,
        account_id: str,
        *,
        status: str | Iterable[str] | None = None,
        limit: int = DEFAULT_QUERY_LIMIT,
    ) -> pd.DataFrame:
        """Return orders for an account with an optional status filter."""

        return self.find_orders(account_id=account_id, status=status, limit=limit)

    def get_tickets_for_account(
        self,
        account_id: str,
        *,
        status: str | Iterable[str] | None = None,
        limit: int = DEFAULT_QUERY_LIMIT,
    ) -> pd.DataFrame:
        """Return tickets for an account with an optional status filter."""

        return self.find_tickets(account_id=account_id, status=status, limit=limit)

    def find_orders(
        self,
        *,
        account_id: str | None = None,
        status: str | Iterable[str] | None = None,
        carrier: str | Iterable[str] | None = None,
        carrier_fault: bool | None = None,
        customer_fault: bool | None = None,
        booked: DateRange | None = None,
        pickup_window_start: DateRange | None = None,
        pickup_window_end: DateRange | None = None,
        pickup_actual: DateRange | None = None,
        cancellation_requested: DateRange | None = None,
        limit: int = DEFAULT_QUERY_LIMIT,
    ) -> pd.DataFrame:
        """Find orders using safe, parameterized filters."""

        clauses: list[str] = []
        params: list[Any] = []

        self._add_equal_filter(clauses, params, "orders", "account_id", account_id)
        self._add_in_filter(clauses, params, "orders", "status", status)
        self._add_in_filter(clauses, params, "orders", "carrier", carrier)
        self._add_equal_filter(
            clauses,
            params,
            "orders",
            "carrier_fault",
            _bool_to_int(carrier_fault),
        )
        self._add_equal_filter(
            clauses,
            params,
            "orders",
            "customer_fault",
            _bool_to_int(customer_fault),
        )
        self._add_date_range_filter(clauses, params, "orders", "booked_at", booked)
        self._add_date_range_filter(
            clauses,
            params,
            "orders",
            "pickup_window_start",
            pickup_window_start,
        )
        self._add_date_range_filter(
            clauses,
            params,
            "orders",
            "pickup_window_end",
            pickup_window_end,
        )
        self._add_date_range_filter(
            clauses,
            params,
            "orders",
            "pickup_actual_at",
            pickup_actual,
        )
        self._add_date_range_filter(
            clauses,
            params,
            "orders",
            "cancellation_requested_at",
            cancellation_requested,
        )

        return self._select_dataframe(
            "orders",
            clauses,
            params,
            order_by=["booked_at", "order_id"],
            limit=limit,
        )

    def find_tickets(
        self,
        *,
        account_id: str | None = None,
        status: str | Iterable[str] | None = None,
        severity: str | Iterable[str] | None = None,
        channel: str | Iterable[str] | None = None,
        assigned_to: str | Iterable[str] | None = None,
        created: DateRange | None = None,
        last_customer_message: DateRange | None = None,
        limit: int = DEFAULT_QUERY_LIMIT,
    ) -> pd.DataFrame:
        """Find tickets using safe, parameterized filters."""

        clauses: list[str] = []
        params: list[Any] = []

        self._add_equal_filter(clauses, params, "tickets", "account_id", account_id)
        self._add_in_filter(clauses, params, "tickets", "status", status)
        self._add_in_filter(clauses, params, "tickets", "severity", severity)
        self._add_in_filter(clauses, params, "tickets", "channel", channel)
        self._add_in_filter(clauses, params, "tickets", "assigned_to", assigned_to)
        self._add_date_range_filter(clauses, params, "tickets", "created_at", created)
        self._add_date_range_filter(
            clauses,
            params,
            "tickets",
            "last_customer_message_at",
            last_customer_message,
        )

        return self._select_dataframe(
            "tickets",
            clauses,
            params,
            order_by=["created_at", "ticket_id"],
            limit=limit,
        )

    def _connect(self, database_path: str | Path) -> Any:
        try:
            return self._duckdb.connect(str(database_path))
        except Exception as exc:
            raise DatabaseInitializationError(
                f"Unable to open DuckDB database: {database_path}"
            ) from exc

    def _load_dataset(self, dataset: ParcelPilotDataset) -> None:
        tables = {
            "accounts": dataset.accounts.copy(),
            "orders": dataset.orders.copy(),
            "tickets": dataset.tickets.copy(),
        }

        for table_name, dataframe in tables.items():
            self._validate_table(table_name, dataframe)
            self._create_table(table_name, dataframe)
            self._columns[table_name] = frozenset(dataframe.columns)

        self._connection.execute(
            "CREATE OR REPLACE TABLE dataset_metadata AS "
            "SELECT ? AS key, ? AS value",
            ["snapshot_time", self._snapshot_time.isoformat()],
        )

    def _validate_table(self, table_name: str, dataframe: pd.DataFrame) -> None:
        if dataframe.empty:
            raise DatabaseInitializationError(f"Cannot load empty table: {table_name}")

        primary_key = PRIMARY_KEYS[table_name]
        required_columns = {"account_id", primary_key}
        if table_name == "accounts":
            required_columns = {primary_key}

        missing_columns = required_columns.difference(dataframe.columns)
        if missing_columns:
            raise DatabaseInitializationError(
                f"Table {table_name!r} is missing column(s): "
                + ", ".join(sorted(missing_columns))
            )

    def _create_table(self, table_name: str, dataframe: pd.DataFrame) -> None:
        registered_name = f"_{table_name}_df"
        try:
            self._connection.register(registered_name, dataframe)
            self._connection.execute(
                f"CREATE OR REPLACE TABLE {_quote_identifier(table_name)} AS "
                f"SELECT * FROM {_quote_identifier(registered_name)}"
            )
        except Exception as exc:
            raise DatabaseInitializationError(
                f"Unable to load table into DuckDB: {table_name}"
            ) from exc
        finally:
            try:
                self._connection.unregister(registered_name)
            except Exception:
                pass

    def _get_by_id(
        self,
        table_name: str,
        id_column: str,
        record_id: str,
    ) -> dict[str, Any] | None:
        self._require_column(table_name, id_column)
        sql = (
            f"SELECT * FROM {_quote_identifier(table_name)} "
            f"WHERE {_quote_identifier(id_column)} = ? LIMIT 1"
        )
        frame = self._connection.execute(sql, [record_id]).fetchdf()
        return _first_record(frame)

    def _select_dataframe(
        self,
        table_name: str,
        clauses: Sequence[str],
        params: Sequence[Any],
        *,
        order_by: Sequence[str],
        limit: int,
    ) -> pd.DataFrame:
        self._require_table(table_name)
        normalized_limit = _validate_limit(limit)

        sql_parts = [f"SELECT * FROM {_quote_identifier(table_name)}"]
        if clauses:
            sql_parts.append("WHERE " + " AND ".join(clauses))

        ordered_columns = [
            column_name for column_name in order_by if column_name in self._columns[table_name]
        ]
        if ordered_columns:
            order_sql = ", ".join(_quote_identifier(column_name) for column_name in ordered_columns)
            sql_parts.append(f"ORDER BY {order_sql}")

        sql_parts.append(f"LIMIT {normalized_limit}")
        return self._connection.execute(" ".join(sql_parts), list(params)).fetchdf()

    def _add_equal_filter(
        self,
        clauses: list[str],
        params: list[Any],
        table_name: str,
        column_name: str,
        value: Any | None,
    ) -> None:
        if value is None:
            return

        self._require_column(table_name, column_name)
        clauses.append(f"{_quote_identifier(column_name)} = ?")
        params.append(value)

    def _add_in_filter(
        self,
        clauses: list[str],
        params: list[Any],
        table_name: str,
        column_name: str,
        values: str | Iterable[str] | None,
    ) -> None:
        normalized_values = _normalize_filter_values(values)
        if not normalized_values:
            return

        self._require_column(table_name, column_name)
        placeholders = ", ".join("?" for _ in normalized_values)
        clauses.append(f"{_quote_identifier(column_name)} IN ({placeholders})")
        params.extend(normalized_values)

    def _add_date_range_filter(
        self,
        clauses: list[str],
        params: list[Any],
        table_name: str,
        column_name: str,
        date_range: DateRange | None,
    ) -> None:
        if date_range is None:
            return

        self._require_date_column(table_name, column_name)
        quoted_column = _quote_identifier(column_name)

        if date_range.start is not None:
            clauses.append(f"{quoted_column} >= ?")
            params.append(date_range.start)
        if date_range.end is not None:
            clauses.append(f"{quoted_column} <= ?")
            params.append(date_range.end)

    def _require_table(self, table_name: str) -> None:
        if table_name not in CORE_TABLES:
            raise InvalidFilterError(f"Unsupported table: {table_name}")

    def _require_column(self, table_name: str, column_name: str) -> None:
        self._require_table(table_name)
        if column_name not in self._columns[table_name]:
            raise InvalidFilterError(
                f"Column {table_name}.{column_name} is not available in this dataset."
            )

    def _require_date_column(self, table_name: str, column_name: str) -> None:
        allowed_columns = ORDER_DATE_COLUMNS if table_name == "orders" else TICKET_DATE_COLUMNS
        if column_name not in allowed_columns:
            raise InvalidFilterError(
                f"Column {table_name}.{column_name} is not an allowed date filter."
            )
        self._require_column(table_name, column_name)


def _import_duckdb() -> Any:
    try:
        import duckdb
    except ImportError as exc:
        raise DatabaseDependencyError("duckdb is required for structured data access.") from exc

    return duckdb


def _import_pandas() -> Any:
    try:
        import pandas as pandas
    except ImportError as exc:
        raise DatabaseDependencyError("pandas is required for structured data access.") from exc

    return pandas


def _normalize_filter_values(values: str | Iterable[str] | None) -> tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, str):
        return (values,)
    return tuple(value for value in values if value is not None)


def _bool_to_int(value: bool | None) -> int | None:
    if value is None:
        return None
    return int(value)


def _validate_limit(limit: int) -> int:
    if not isinstance(limit, int):
        raise InvalidFilterError("Query limit must be an integer.")
    if limit < 1:
        raise InvalidFilterError("Query limit must be at least 1.")
    if limit > MAX_QUERY_LIMIT:
        raise InvalidFilterError(f"Query limit cannot exceed {MAX_QUERY_LIMIT}.")
    return limit


def _first_record(dataframe: pd.DataFrame) -> dict[str, Any] | None:
    if dataframe.empty:
        return None

    row = dataframe.iloc[0].to_dict()
    return {key: _clean_value(value) for key, value in row.items()}


def _clean_value(value: Any) -> Any:
    try:
        import pandas as pandas

        if pandas.isna(value):
            return None
        if isinstance(value, pandas.Timestamp):
            return value.to_pydatetime()
    except (ImportError, TypeError, ValueError):
        pass

    return value


def _quote_identifier(identifier: str) -> str:
    if not identifier.replace("_", "").isalnum():
        raise InvalidFilterError(f"Unsafe SQL identifier: {identifier}")
    return f'"{identifier}"'


__all__ = [
    "CORE_TABLES",
    "DEFAULT_QUERY_LIMIT",
    "DateRange",
    "DatabaseDependencyError",
    "DatabaseInitializationError",
    "InvalidFilterError",
    "MAX_QUERY_LIMIT",
    "ParcelPilotDatabase",
    "ParcelPilotDatabaseError",
]
