"""
services/tabular_parser.py

Parse CSV and Excel (.xlsx) files into structured sheets and schema summaries
without modifying cell values.

Rules:
  - Supports .csv and .xlsx only (.xls is rejected).
  - Enforces upload size, row count, sheet count, and zip uncompressed size
    limits from django.conf.settings.
  - Preserves cell values verbatim: leading zeros in IDs (e.g. "00123") stay
    strings, negative numbers stay numbers, and formula-like text is untouched.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

SUPPORTED_TABULAR_EXTENSIONS = (".csv", ".xlsx")
CANDIDATE_DELIMITERS = (",", ";", "\t", "|")
SAMPLE_VALUE_LIMIT = 5

_LEADING_ZERO_INT_RE = re.compile(r"^-?0\d+$")
_INT_RE = re.compile(r"^-?\d+$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_NON_IDENT_RE = re.compile(r"[^a-z0-9_]+")
_DEFUSED_XML = False


class TabularParseError(ValueError):
    """Raised when a CSV/XLSX file is unsupported, invalid, empty, or over limits."""


@dataclass
class ParsedSheet:
    sheet_name: str
    table_name: str
    df: pd.DataFrame
    row_count: int
    columns: list[dict[str, Any]]
    schema: dict[str, Any]


@dataclass
class ParsedWorkbook:
    file_type: str
    sheets: list[ParsedSheet]
    total_rows: int


def _get_limit(name: str, default: int | float) -> int | float:
    try:
        from django.conf import settings
        return getattr(settings, name, default)
    except Exception:
        return default


def _ensure_defused_xml() -> None:
    global _DEFUSED_XML
    if not _DEFUSED_XML:
        import defusedxml
        defusedxml.defuse_stdlib()
        _DEFUSED_XML = True


def sanitize_identifier(name: str, fallback: str = "col") -> str:
    """Convert an arbitrary header or sheet name into a safe SQL identifier."""
    cleaned = _NON_IDENT_RE.sub("_", str(name or "").strip().lower()).strip("_")
    if not cleaned:
        cleaned = fallback
    if cleaned[0].isdigit():
        cleaned = f"c_{cleaned}"
    return cleaned


def deduplicate_headers(raw_headers: list[Any]) -> tuple[list[str], list[str]]:
    """
    Produce unique display names and unique SQL-safe identifiers for headers.
    Blank headers become col_<position>. Duplicate names get _2, _3, ...
    """
    display_names: list[str] = []
    sql_names: list[str] = []
    seen_display: dict[str, int] = {}
    seen_sql: dict[str, int] = {}

    for idx, raw in enumerate(raw_headers, start=1):
        base_display = str(raw).strip() if raw is not None and str(raw).strip() != "" else f"col_{idx}"
        count_d = seen_display.get(base_display.lower(), 0) + 1
        seen_display[base_display.lower()] = count_d
        display = base_display if count_d == 1 else f"{base_display}_{count_d}"
        display_names.append(display)

        base_sql = sanitize_identifier(display, fallback=f"col_{idx}")
        count_s = seen_sql.get(base_sql, 0) + 1
        seen_sql[base_sql] = count_s
        sql_name = base_sql if count_s == 1 else f"{base_sql}_{count_s}"
        sql_names.append(sql_name)

    return display_names, sql_names


def _is_empty_cell(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and pd.isna(val):
        return True
    if isinstance(val, str) and val.strip() == "":
        return True
    return False


def _drop_empty_rows_and_cols(grid: list[list[Any]]) -> list[list[Any]]:
    if not grid:
        return []
    width = max(len(r) for r in grid)
    padded = [list(r) + [None] * (width - len(r)) for r in grid]
    non_empty_rows = [r for r in padded if any(not _is_empty_cell(v) for v in r)]
    if not non_empty_rows:
        return []
    keep_cols = [c for c in range(width) if any(not _is_empty_cell(r[c]) for r in non_empty_rows)]
    return [[r[c] for c in keep_cols] for r in non_empty_rows]


def _infer_csv_column(values: list[str]) -> list[Any]:
    """
    Convert a CSV column to int/float ONLY if all non-empty values are numeric
    and none have leading zeros (preserving IDs like "00123").
    Empty strings become None. Non-empty strings are left untouched.
    """
    non_empty = [v for v in values if v != ""]
    if not non_empty:
        return [None for _ in values]

    # Leading-zero IDs (e.g. "00123", "-00123") must stay strings.
    if any(_LEADING_ZERO_INT_RE.match(v.strip()) for v in non_empty):
        return [None if v == "" else v for v in values]

    # Try integer column first.
    if all(_INT_RE.match(v.strip()) for v in non_empty):
        return [None if v == "" else int(v.strip()) for v in values]

    # Try float column (supports negative numbers and decimals).
    parsed_floats: list[Any] = []
    all_float = True
    for v in values:
        if v == "":
            parsed_floats.append(None)
            continue
        try:
            f = float(v.strip())
            if f != f:  # NaN
                all_float = False
                break
            parsed_floats.append(f)
        except ValueError:
            all_float = False
            break
    if all_float:
        return parsed_floats

    return [None if v == "" else v for v in values]


def _is_iso_date(value: str) -> bool:
    if not _ISO_DATE_RE.match(value):
        return False
    try:
        dt.date.fromisoformat(value)
        return True
    except ValueError:
        return False


def _normalize_excel_cell(val: Any) -> Any:
    """
    Leave strings/numbers/booleans untouched.
    Format Excel date/datetime objects as unambiguous ISO strings (YYYY-MM-DD
    when time is midnight, otherwise YYYY-MM-DDTHH:MM:SS).
    """
    if isinstance(val, dt.datetime):
        if val.hour == 0 and val.minute == 0 and val.second == 0 and val.microsecond == 0:
            return val.date().isoformat()
        return val.isoformat(timespec="seconds")
    if isinstance(val, dt.date):
        return val.isoformat()
    return val


def _infer_dtype_label(values: list[Any]) -> str:
    non_null = [v for v in values if not _is_empty_cell(v)]
    if not non_null:
        return "text"
    if all(isinstance(v, bool) for v in non_null):
        return "boolean"
    if all(isinstance(v, int) and not isinstance(v, bool) for v in non_null):
        return "integer"
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in non_null):
        return "float"
    if all(isinstance(v, str) and _is_iso_date(v.strip()) for v in non_null):
        return "date"
    if all(isinstance(v, (dt.date, dt.datetime)) for v in non_null):
        return "date"
    return "text"


def _json_safe(val: Any) -> Any:
    if isinstance(val, (dt.datetime, dt.date)):
        return val.isoformat()
    if isinstance(val, float) and pd.isna(val):
        return None
    return val


def _build_sheet(
    sheet_name: str,
    display_headers: list[str],
    sql_headers: list[str],
    data_rows: list[list[Any]],
    doc_id: int | None = None,
) -> ParsedSheet:
    table_base = sanitize_identifier(sheet_name, fallback="sheet")
    table_name = f"d{doc_id}_{table_base}" if doc_id is not None else table_base

    # Build column-oriented dict with object dtype to avoid pandas coercing
    # leading-zero strings or turning ints into floats.
    col_data: dict[str, pd.Series] = {}
    columns_meta: list[dict[str, Any]] = []

    for col_idx, (disp, sql_name) in enumerate(zip(display_headers, sql_headers)):
        col_vals = [r[col_idx] if col_idx < len(r) else None for r in data_rows]
        col_data[disp] = pd.Series(col_vals, dtype=object)

        dtype_label = _infer_dtype_label(col_vals)
        samples: list[Any] = []
        for v in col_vals:
            if not _is_empty_cell(v):
                safe = _json_safe(v)
                if safe not in samples:
                    samples.append(safe)
                if len(samples) >= SAMPLE_VALUE_LIMIT:
                    break

        columns_meta.append({
            "name": disp,
            "sql_name": sql_name,
            "dtype": dtype_label,
            "sample_values": samples,
        })

    df = pd.DataFrame(col_data)
    schema = {
        "sheet_name": sheet_name,
        "table_name": table_name,
        "row_count": len(data_rows),
        "columns": columns_meta,
    }
    return ParsedSheet(
        sheet_name=sheet_name,
        table_name=table_name,
        df=df,
        row_count=len(data_rows),
        columns=columns_meta,
        schema=schema,
    )


def _decode_csv_bytes(raw: bytes) -> str:
    if not raw or not raw.strip():
        raise TabularParseError("The CSV file is empty.")
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise TabularParseError("Could not decode CSV file with supported encodings.")


def _sniff_delimiter(text: str) -> str:
    sample_lines = [line for line in text.splitlines() if line.strip()][:20]
    sample = "\n".join(sample_lines)
    if not sample:
        return ","
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters="".join(CANDIDATE_DELIMITERS))
        if dialect.delimiter in CANDIDATE_DELIMITERS:
            return dialect.delimiter
    except csv.Error:
        pass
    # Fallback: pick the delimiter with the highest consistent count per line.
    best = ","
    best_score = 0
    for delim in CANDIDATE_DELIMITERS:
        counts = [line.count(delim) for line in sample_lines]
        if counts and min(counts) > 0 and sum(counts) > best_score:
            best_score = sum(counts)
            best = delim
    return best


def _parse_csv(path: Path, doc_id: int | None, max_rows: int) -> ParsedWorkbook:
    raw = path.read_bytes()
    text = _decode_csv_bytes(raw)
    delimiter = _sniff_delimiter(text)

    try:
        rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    except csv.Error as exc:
        raise TabularParseError(f"Corrupted CSV file: {exc}") from exc

    cleaned = _drop_empty_rows_and_cols(rows)
    if not cleaned:
        raise TabularParseError("The CSV file contains no data.")

    header_row = cleaned[0]
    data_rows = cleaned[1:]
    if len(data_rows) > max_rows:
        raise TabularParseError(f"CSV file has {len(data_rows)} rows, exceeding the limit of {max_rows}.")

    display_headers, sql_headers = deduplicate_headers(header_row)

    # Infer each column's type without mutating non-numeric/leading-zero strings.
    width = len(display_headers)
    if data_rows:
        inferred_cols = [
            _infer_csv_column([r[c] if c < len(r) and r[c] is not None else "" for r in data_rows])
            for c in range(width)
        ]
        typed_rows = [list(row) for row in zip(*inferred_cols)]
    else:
        typed_rows = []

    sheet = _build_sheet(path.stem, display_headers, sql_headers, typed_rows, doc_id=doc_id)
    return ParsedWorkbook(file_type="csv", sheets=[sheet], total_rows=sheet.row_count)


def _check_xlsx_zip_safety(path: Path, max_zip_mb: float) -> None:
    try:
        with path.open("rb") as fh:
            magic = fh.read(4)
    except OSError as exc:
        raise TabularParseError(f"Cannot read file: {exc}") from exc

    if magic != b"PK\x03\x04":
        raise TabularParseError("Corrupted or invalid .xlsx file (missing ZIP header).")

    max_bytes = int(max_zip_mb * 1024 * 1024)
    try:
        with zipfile.ZipFile(path, "r") as zf:
            total_uncompressed = sum(info.file_size for info in zf.infolist())
            if total_uncompressed > max_bytes:
                mb = total_uncompressed / (1024 * 1024)
                raise TabularParseError(
                    f"Uncompressed Excel content ({mb:.1f} MB) exceeds the {max_zip_mb} MB safety limit."
                )
    except zipfile.BadZipFile as exc:
        raise TabularParseError(f"Corrupted .xlsx file: {exc}") from exc


def _extract_xlsx_sheet(ws, sheet_name: str, doc_id: int | None, max_rows: int) -> ParsedSheet | None:
    max_r = ws.max_row or 0
    max_c = ws.max_column or 0
    if max_r == 0 or max_c == 0:
        return None

    # Materialize grid (1-indexed Excel coordinates -> 0-indexed list).
    grid: list[list[Any]] = [
        [_normalize_excel_cell(ws.cell(row=r, column=c).value) for c in range(1, max_c + 1)]
        for r in range(1, max_r + 1)
    ]

    # Identify first non-empty row as header candidate.
    header_row_idx: int | None = None
    for idx, row in enumerate(grid):
        if any(not _is_empty_cell(v) for v in row):
            header_row_idx = idx
            break
    if header_row_idx is None:
        return None

    # Expand merged cells touching the header row (and any sub-header row).
    has_horizontal_header_merge = False
    merged_header_cols: set[int] = set()
    for rng in ws.merged_cells.ranges:
        min_r0, max_r0 = rng.min_row - 1, rng.max_row - 1
        min_c0, max_c0 = rng.min_col - 1, rng.max_col - 1
        if min_r0 <= header_row_idx <= max_r0:
            val = grid[min_r0][min_c0]
            for rr in range(min_r0, min(max_r0 + 1, len(grid))):
                for cc in range(min_c0, min(max_c0 + 1, max_c)):
                    grid[rr][cc] = val
            if max_c0 > min_c0:
                has_horizontal_header_merge = True
                merged_header_cols.update(range(min_c0, max_c0 + 1))

    # Build combined header if there is a horizontal merged header followed by sub-headers.
    data_start_idx = header_row_idx + 1
    header_row = list(grid[header_row_idx])
    if has_horizontal_header_merge and data_start_idx < len(grid):
        next_row = grid[data_start_idx]
        # Treat next row as sub-headers when at least one merged column has a text label below it.
        if any(
            c in merged_header_cols and isinstance(next_row[c], str) and next_row[c].strip()
            for c in range(len(next_row))
        ):
            combined = []
            for c in range(len(header_row)):
                top = header_row[c]
                sub = next_row[c]
                if not _is_empty_cell(top) and not _is_empty_cell(sub) and str(top).strip() != str(sub).strip():
                    combined.append(f"{str(top).strip()} / {str(sub).strip()}")
                elif not _is_empty_cell(sub):
                    combined.append(sub)
                else:
                    combined.append(top)
            header_row = combined
            data_start_idx += 1

    cleaned = _drop_empty_rows_and_cols([header_row] + grid[data_start_idx:])
    if not cleaned:
        return None

    final_headers = cleaned[0]
    data_rows = cleaned[1:]
    if len(data_rows) > max_rows:
        raise TabularParseError(
            f"Sheet '{sheet_name}' has {len(data_rows)} rows, exceeding the limit of {max_rows}."
        )

    display_headers, sql_headers = deduplicate_headers(final_headers)
    return _build_sheet(sheet_name, display_headers, sql_headers, data_rows, doc_id=doc_id)


def _parse_xlsx(
    path: Path,
    doc_id: int | None,
    max_rows: int,
    max_sheets: int,
    max_zip_mb: float,
) -> ParsedWorkbook:
    _check_xlsx_zip_safety(path, max_zip_mb)
    _ensure_defused_xml()

    import openpyxl

    try:
        wb = openpyxl.load_workbook(path, data_only=True, read_only=False)
    except Exception as exc:
        raise TabularParseError(f"Corrupted .xlsx file: {exc}") from exc

    try:
        if len(wb.sheetnames) > max_sheets:
            raise TabularParseError(
                f"Excel file has {len(wb.sheetnames)} sheets, exceeding the limit of {max_sheets}."
            )

        sheets: list[ParsedSheet] = []
        total_rows = 0
        for name in wb.sheetnames:
            sheet = _extract_xlsx_sheet(wb[name], name, doc_id=doc_id, max_rows=max_rows)
            if sheet is None:
                continue
            total_rows += sheet.row_count
            if total_rows > max_rows:
                raise TabularParseError(
                    f"Excel file has {total_rows} total rows, exceeding the limit of {max_rows}."
                )
            sheets.append(sheet)
    finally:
        wb.close()

    if not sheets:
        raise TabularParseError("The Excel file contains no non-empty sheets.")

    return ParsedWorkbook(file_type="xlsx", sheets=sheets, total_rows=total_rows)


def parse_tabular_file(
    file_path: str | Path,
    doc_id: int | None = None,
    *,
    max_upload_mb: float | None = None,
    max_rows: int | None = None,
    max_sheets: int | None = None,
    max_zip_mb: float | None = None,
) -> ParsedWorkbook:
    """
    Parse a .csv or .xlsx file into a ParsedWorkbook.

    Raises TabularParseError on unsupported extensions, empty/corrupt files,
    or files exceeding configured limits.
    """
    path = Path(file_path)
    if not path.is_file():
        raise TabularParseError(f"File not found: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_TABULAR_EXTENSIONS:
        raise TabularParseError(
            f"Unsupported tabular file type '{ext}'. Supported types: {', '.join(SUPPORTED_TABULAR_EXTENSIONS)}."
        )

    upload_limit_mb = _get_limit("MAX_UPLOAD_MB", 10) if max_upload_mb is None else max_upload_mb
    row_limit = int(_get_limit("MAX_TABLE_ROWS", 50000)) if max_rows is None else max_rows
    sheet_limit = int(_get_limit("MAX_TABLE_SHEETS", 20)) if max_sheets is None else max_sheets
    zip_limit_mb = _get_limit("MAX_ZIP_UNCOMPRESSED_MB", 50) if max_zip_mb is None else max_zip_mb

    size_bytes = path.stat().st_size
    if size_bytes == 0:
        raise TabularParseError("The uploaded file is empty.")
    if size_bytes > upload_limit_mb * 1024 * 1024:
        mb = size_bytes / (1024 * 1024)
        raise TabularParseError(f"File size ({mb:.2f} MB) exceeds the {upload_limit_mb} MB upload limit.")

    if ext == ".csv":
        return _parse_csv(path, doc_id=doc_id, max_rows=row_limit)
    return _parse_xlsx(path, doc_id=doc_id, max_rows=row_limit, max_sheets=sheet_limit, max_zip_mb=zip_limit_mb)
