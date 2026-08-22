"""Command-line utility to initialize the ParcelPilot DuckDB database.

Usage:
    python scripts/initialize_database.py
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.data.database import ParcelPilotDatabase, ParcelPilotDatabaseError  # noqa: E402
from app.data.loader import (  # noqa: E402
    DEFAULT_WORKBOOK_PATH,
    ParcelPilotDataError,
    ParcelPilotDataset,
    load_parcelpilot_dataset,
)


EXCEL_PATH_ENV = "PARCELPILOT_EXCEL_PATH"
DUCKDB_PATH_ENV = "DUCKDB_PATH"
DEFAULT_DUCKDB_PATH = Path("data/parcelpilot.duckdb")


class DatabaseInitializationCliError(Exception):
    """Raised when the database initialization command cannot proceed."""


def main() -> int:
    """Run the structured-data initialization workflow."""

    _load_dotenv_if_available()
    args = _parse_args()
    errors: list[str] = []

    try:
        summary = initialize_database(
            workbook_path=args.workbook_path,
            database_path=args.database_path,
        )
    except (ParcelPilotDataError, ParcelPilotDatabaseError, DatabaseInitializationCliError) as exc:
        errors.append(str(exc))
        _print_summary(
            {
                "workbook_path": str(args.workbook_path),
                "database_path": str(args.database_path),
                "row_counts": {},
                "schemas": {},
                "errors": errors,
            }
        )
        return 1
    except Exception as exc:
        errors.append(f"Unexpected database initialization failure: {exc}")
        _print_summary(
            {
                "workbook_path": str(args.workbook_path),
                "database_path": str(args.database_path),
                "row_counts": {},
                "schemas": {},
                "errors": errors,
            }
        )
        return 1

    summary["errors"] = errors
    _print_summary(summary)
    return 0


def initialize_database(
    *,
    workbook_path: str | Path | None = None,
    database_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load the Excel workbook and persist core structured tables to DuckDB."""

    resolved_workbook_path = _resolve_workbook_path(workbook_path)
    resolved_database_path = _resolve_database_path(database_path)
    _ensure_database_parent(resolved_database_path)

    dataset = load_parcelpilot_dataset(resolved_workbook_path)
    database = ParcelPilotDatabase.from_dataset(
        dataset,
        database_path=resolved_database_path,
    )

    try:
        snapshot_time = database.get_snapshot_time()
    finally:
        database.close()

    return {
        "workbook_path": str(resolved_workbook_path),
        "database_path": str(resolved_database_path),
        "snapshot_time": snapshot_time.isoformat(),
        "row_counts": _row_counts(dataset),
        "schemas": _schema_summary(dataset),
        "original_sheet_names": dict(dataset.original_sheet_names),
        "rerun_behavior": "Core DuckDB tables are recreated/replaced, not appended.",
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Initialize the local ParcelPilot DuckDB structured-data store.",
    )
    parser.add_argument(
        "--workbook-path",
        default=os.getenv(EXCEL_PATH_ENV, str(DEFAULT_WORKBOOK_PATH)),
        help=(
            "Path to ParcelPilot_Assessment_Data.xlsx. "
            f"Defaults to ${EXCEL_PATH_ENV} or {DEFAULT_WORKBOOK_PATH}."
        ),
    )
    parser.add_argument(
        "--database-path",
        default=os.getenv(DUCKDB_PATH_ENV, str(DEFAULT_DUCKDB_PATH)),
        help=(
            "DuckDB database file to initialize. "
            f"Defaults to ${DUCKDB_PATH_ENV} or {DEFAULT_DUCKDB_PATH}."
        ),
    )
    return parser.parse_args()


def _resolve_workbook_path(workbook_path: str | Path | None) -> Path:
    configured_path = workbook_path or os.getenv(EXCEL_PATH_ENV, "") or DEFAULT_WORKBOOK_PATH
    return Path(configured_path)


def _resolve_database_path(database_path: str | Path | None) -> Path | str:
    configured_path = database_path or os.getenv(DUCKDB_PATH_ENV, "") or DEFAULT_DUCKDB_PATH
    if str(configured_path) == ":memory:":
        return ":memory:"
    return Path(configured_path)


def _ensure_database_parent(database_path: str | Path) -> None:
    if str(database_path) == ":memory:":
        return

    parent = Path(database_path).expanduser().parent
    if str(parent) in {"", "."}:
        return

    try:
        parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise DatabaseInitializationCliError(
            f"Unable to create DuckDB parent directory: {parent}"
        ) from exc


def _row_counts(dataset: ParcelPilotDataset) -> dict[str, int]:
    return {
        "accounts": len(dataset.accounts),
        "orders": len(dataset.orders),
        "tickets": len(dataset.tickets),
    }


def _schema_summary(dataset: ParcelPilotDataset) -> dict[str, list[str]]:
    return {
        "accounts": list(dataset.accounts.columns),
        "orders": list(dataset.orders.columns),
        "tickets": list(dataset.tickets.columns),
    }


def _print_summary(summary: dict[str, Any]) -> None:
    print("ParcelPilot database initialization summary")
    print("-------------------------------------------")
    print(f"Workbook path:       {summary.get('workbook_path', 'unknown')}")
    print(f"DuckDB path:         {summary.get('database_path', 'unknown')}")
    if "snapshot_time" in summary:
        print(f"Snapshot time:       {summary['snapshot_time']}")

    print("Row counts:")
    row_counts = summary.get("row_counts", {})
    if row_counts:
        for table_name, count in row_counts.items():
            print(f"  - {table_name}: {count}")
    else:
        print("  - none")

    print("Schema summary:")
    schemas = summary.get("schemas", {})
    if schemas:
        for table_name, columns in schemas.items():
            joined_columns = ", ".join(columns)
            print(f"  - {table_name}: {joined_columns}")
    else:
        print("  - none")

    original_sheet_names = summary.get("original_sheet_names", {})
    if original_sheet_names:
        print("Workbook sheets:")
        for normalized_name, original_name in original_sheet_names.items():
            print(f"  - {normalized_name}: {original_name}")

    if "rerun_behavior" in summary:
        print(f"Rerun behavior:      {summary['rerun_behavior']}")

    print("Errors:")
    errors = summary.get("errors", [])
    if errors:
        for error in errors:
            print(f"  - {error}")
    else:
        print("  - none")

    if not errors:
        print("Next step: use this DuckDB path as DUCKDB_PATH for the app and tools.")


def _load_dotenv_if_available() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return

    load_dotenv()


if __name__ == "__main__":
    raise SystemExit(main())
