"""Safe Excel loader for the ParcelPilot assessment dataset."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Mapping
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

if TYPE_CHECKING:
    import pandas as pd


DEFAULT_WORKBOOK_PATH = Path("data/ParcelPilot_Assessment_Data.xlsx")
REQUIRED_SHEETS: frozenset[str] = frozenset({"readme", "accounts", "orders", "tickets"})
CORE_TABLE_SHEETS: frozenset[str] = frozenset({"accounts", "orders", "tickets"})
REQUIRED_COLUMNS: Mapping[str, frozenset[str]] = {
    "accounts": frozenset({"account_id"}),
    "orders": frozenset({"order_id", "account_id"}),
    "tickets": frozenset({"ticket_id", "account_id"}),
}


class ParcelPilotDataError(Exception):
    """Base class for assessment dataset loading errors."""


class WorkbookMissingError(ParcelPilotDataError):
    """Raised when the expected workbook file is not present."""


class WorkbookDependencyError(ParcelPilotDataError):
    """Raised when required Excel loading dependencies are unavailable."""


class MissingRequiredSheetError(ParcelPilotDataError):
    """Raised when one or more required workbook sheets are missing."""


class MalformedWorkbookError(ParcelPilotDataError):
    """Raised when the workbook exists but cannot be interpreted safely."""


class MissingSnapshotTimeError(ParcelPilotDataError):
    """Raised when the README sheet does not contain a snapshot time."""


@dataclass(frozen=True, slots=True)
class ParcelPilotDataset:
    """Loaded and lightly validated ParcelPilot structured dataset."""

    accounts: pd.DataFrame
    orders: pd.DataFrame
    tickets: pd.DataFrame
    readme: pd.DataFrame
    snapshot_time: datetime
    original_sheet_names: Mapping[str, str]
    additional_sheets: Mapping[str, pd.DataFrame] = field(default_factory=dict)

    @property
    def sheets(self) -> Mapping[str, pd.DataFrame]:
        """Return normalized sheet names mapped to their loaded dataframes."""

        loaded_sheets: dict[str, pd.DataFrame] = {
            "readme": self.readme,
            "accounts": self.accounts,
            "orders": self.orders,
            "tickets": self.tickets,
        }
        loaded_sheets.update(self.additional_sheets)
        return loaded_sheets


def load_parcelpilot_dataset(
    workbook_path: str | Path = DEFAULT_WORKBOOK_PATH,
    *,
    require_snapshot_time: bool = True,
) -> ParcelPilotDataset:
    """Load, normalize, and validate the ParcelPilot assessment workbook."""

    path = Path(workbook_path)
    if not path.exists():
        raise WorkbookMissingError(f"Workbook not found: {path}")
    if not path.is_file():
        raise WorkbookMissingError(f"Workbook path is not a file: {path}")

    pandas = _import_pandas()
    raw_sheets = _read_workbook(path, pandas)
    if not raw_sheets:
        raise MalformedWorkbookError(f"Workbook contains no sheets: {path}")

    normalized_sheets: dict[str, pd.DataFrame] = {}
    original_sheet_names: dict[str, str] = {}

    for original_name, raw_frame in raw_sheets.items():
        normalized_name = normalize_name(original_name)
        if normalized_name in normalized_sheets:
            previous_name = original_sheet_names[normalized_name]
            raise MalformedWorkbookError(
                "Sheet names normalize to the same value: "
                f"{previous_name!r} and {original_name!r}"
            )

        if normalized_name == "readme":
            dataframe = _normalize_readme(raw_frame)
        else:
            dataframe = _normalize_table_sheet(raw_frame, sheet_name=original_name)
            dataframe = _parse_datetime_columns(dataframe, pandas, sheet_name=original_name)

        normalized_sheets[normalized_name] = dataframe
        original_sheet_names[normalized_name] = original_name

    _validate_required_sheets(normalized_sheets)

    snapshot_time = _extract_snapshot_time(normalized_sheets["readme"], pandas)
    if snapshot_time is None and require_snapshot_time:
        raise MissingSnapshotTimeError("README sheet is missing dataset snapshot time.")

    if snapshot_time is None:
        snapshot_time = datetime.min

    _validate_dataset_integrity(normalized_sheets)

    additional_sheets = {
        name: dataframe
        for name, dataframe in normalized_sheets.items()
        if name not in REQUIRED_SHEETS
    }

    return ParcelPilotDataset(
        accounts=normalized_sheets["accounts"],
        orders=normalized_sheets["orders"],
        tickets=normalized_sheets["tickets"],
        readme=normalized_sheets["readme"],
        snapshot_time=snapshot_time,
        original_sheet_names=original_sheet_names,
        additional_sheets=additional_sheets,
    )


def normalize_name(value: object) -> str:
    """Normalize sheet and column names to snake_case identifiers."""

    normalized = re.sub(r"[^0-9a-zA-Z]+", "_", str(value).strip().lower())
    normalized = re.sub(r"_+", "_", normalized).strip("_")
    return normalized


def _import_pandas() -> Any:
    try:
        import pandas as pandas
    except ImportError as exc:
        raise WorkbookDependencyError(
            "pandas is required to load ParcelPilot_Assessment_Data.xlsx."
        ) from exc

    return pandas


def _read_workbook(path: Path, pandas: Any) -> Mapping[str, pd.DataFrame]:
    try:
        return pandas.read_excel(path, sheet_name=None, header=None, engine="openpyxl")
    except ImportError as exc:
        raise WorkbookDependencyError(
            "openpyxl is required to load ParcelPilot_Assessment_Data.xlsx."
        ) from exc
    except FileNotFoundError as exc:
        raise WorkbookMissingError(f"Workbook not found: {path}") from exc
    except Exception as exc:
        raise MalformedWorkbookError(f"Unable to read workbook {path}: {exc}") from exc


def _normalize_readme(raw_frame: pd.DataFrame) -> pd.DataFrame:
    frame = raw_frame.dropna(how="all").dropna(axis="columns", how="all").copy()
    frame.columns = [f"column_{index + 1}" for index in range(len(frame.columns))]
    return frame.reset_index(drop=True)


def _normalize_table_sheet(raw_frame: pd.DataFrame, *, sheet_name: str) -> pd.DataFrame:
    frame = raw_frame.dropna(how="all").dropna(axis="columns", how="all")
    if frame.empty:
        raise MalformedWorkbookError(f"Sheet {sheet_name!r} is empty.")

    header_index = _find_header_row_index(frame)
    header_values = frame.loc[header_index].tolist()
    columns = _normalize_columns(header_values, sheet_name=sheet_name)

    table = frame.loc[header_index + 1 :].copy()
    table.columns = columns
    table = table.dropna(how="all").reset_index(drop=True)
    return table


def _find_header_row_index(frame: pd.DataFrame) -> int:
    row_scores = frame.notna().sum(axis="columns")
    if row_scores.empty or int(row_scores.max()) == 0:
        raise MalformedWorkbookError("Unable to identify a header row.")
    return int(row_scores.idxmax())


def _normalize_columns(values: list[object], *, sheet_name: str) -> list[str]:
    columns: list[str] = []
    seen: set[str] = set()

    for index, value in enumerate(values, start=1):
        if _is_missing(value):
            column_name = f"column_{index}"
        else:
            column_name = normalize_name(value)
            if not column_name:
                column_name = f"column_{index}"

        if column_name in seen:
            raise MalformedWorkbookError(
                f"Sheet {sheet_name!r} has duplicate column after normalization: {column_name!r}"
            )
        seen.add(column_name)
        columns.append(column_name)

    return columns


def _parse_datetime_columns(
    dataframe: pd.DataFrame,
    pandas: Any,
    *,
    sheet_name: str,
) -> pd.DataFrame:
    parsed_frame = dataframe.copy()

    for column_name in parsed_frame.columns:
        if not _looks_like_datetime_column(column_name):
            continue

        series = parsed_frame[column_name]
        non_empty = series.notna() & series.astype("string").str.strip().ne("")
        if not bool(non_empty.any()):
            continue

        parsed = pandas.to_datetime(series, errors="coerce")
        failed = non_empty & parsed.isna()
        if bool(failed.any()):
            raise MalformedWorkbookError(
                f"Column {sheet_name}.{column_name} contains unparseable datetime values."
            )

        parsed_frame[column_name] = parsed

    return parsed_frame


def _looks_like_datetime_column(column_name: str) -> bool:
    return (
        column_name.endswith("_at")
        or column_name.endswith("_date")
        or column_name.endswith("_time")
        or column_name.endswith("_start")
        or column_name.endswith("_end")
        or "date" in column_name
        or "time" in column_name
    )


def _extract_snapshot_time(readme: pd.DataFrame, pandas: Any) -> datetime | None:
    for _, row in readme.iterrows():
        values = list(row.dropna())
        labels = [str(value).strip().lower() for value in values]
        if not any("snapshot" in label for label in labels):
            continue

        for value in values[1:]:
            parsed = _parse_snapshot_value(value, pandas)
            if parsed is not None:
                return parsed

    return None


def _parse_snapshot_value(value: object, pandas: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if _is_missing(value):
        return None

    text = str(value).strip()
    zoned_match = re.fullmatch(
        r"(?P<timestamp>\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2})?)\s+"
        r"(?P<timezone>[A-Za-z_]+/[A-Za-z_]+)",
        text,
    )
    if zoned_match:
        timestamp_text = zoned_match.group("timestamp").replace(" ", "T")
        timezone_name = zoned_match.group("timezone")
        try:
            return datetime.fromisoformat(timestamp_text).replace(
                tzinfo=ZoneInfo(timezone_name)
            )
        except (ValueError, ZoneInfoNotFoundError):
            return None

    parsed = pandas.to_datetime(text, errors="coerce")
    if _is_missing(parsed):
        return None
    return parsed.to_pydatetime()


def _validate_required_sheets(normalized_sheets: Mapping[str, pd.DataFrame]) -> None:
    missing_sheets = sorted(REQUIRED_SHEETS.difference(normalized_sheets))
    if missing_sheets:
        raise MissingRequiredSheetError(
            "Workbook is missing required sheet(s): " + ", ".join(missing_sheets)
        )


def _validate_dataset_integrity(normalized_sheets: Mapping[str, pd.DataFrame]) -> None:
    for sheet_name in CORE_TABLE_SHEETS:
        dataframe = normalized_sheets[sheet_name]
        if dataframe.empty:
            raise MalformedWorkbookError(f"Required sheet {sheet_name!r} has no rows.")

        missing_columns = REQUIRED_COLUMNS[sheet_name].difference(dataframe.columns)
        if missing_columns:
            raise MalformedWorkbookError(
                f"Required sheet {sheet_name!r} is missing column(s): "
                + ", ".join(sorted(missing_columns))
            )

    _validate_identifier_column(normalized_sheets["accounts"], "accounts", "account_id")
    _validate_identifier_column(normalized_sheets["orders"], "orders", "order_id")
    _validate_identifier_column(normalized_sheets["tickets"], "tickets", "ticket_id")
    _validate_account_references(normalized_sheets)


def _validate_identifier_column(
    dataframe: pd.DataFrame,
    sheet_name: str,
    column_name: str,
) -> None:
    values = dataframe[column_name]
    if bool(values.isna().any()):
        raise MalformedWorkbookError(f"Column {sheet_name}.{column_name} contains blanks.")
    if bool(values.duplicated().any()):
        raise MalformedWorkbookError(
            f"Column {sheet_name}.{column_name} contains duplicate values."
        )


def _validate_account_references(normalized_sheets: Mapping[str, pd.DataFrame]) -> None:
    account_ids = set(normalized_sheets["accounts"]["account_id"].dropna())
    for sheet_name in ("orders", "tickets"):
        referenced_ids = set(normalized_sheets[sheet_name]["account_id"].dropna())
        unknown_ids = sorted(referenced_ids.difference(account_ids))
        if unknown_ids:
            raise MalformedWorkbookError(
                f"Sheet {sheet_name!r} references unknown account_id value(s): "
                + ", ".join(str(value) for value in unknown_ids)
            )


def _is_missing(value: object) -> bool:
    try:
        return bool(value is None or value != value)
    except TypeError:
        return value is None


__all__ = [
    "CORE_TABLE_SHEETS",
    "DEFAULT_WORKBOOK_PATH",
    "MalformedWorkbookError",
    "MissingRequiredSheetError",
    "MissingSnapshotTimeError",
    "ParcelPilotDataError",
    "ParcelPilotDataset",
    "REQUIRED_COLUMNS",
    "REQUIRED_SHEETS",
    "WorkbookDependencyError",
    "WorkbookMissingError",
    "load_parcelpilot_dataset",
    "normalize_name",
]
