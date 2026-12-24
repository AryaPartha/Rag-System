"""
services/table_store.py

Persist parsed CSV/XLSX sheets into one SQLite file per document and execute
read-only, authorizer-guarded, timeout-bounded, row-capped SQL queries.

Security model:
  1. SQL is checked to be a single SELECT or WITH statement (no stacked queries).
  2. Connection opens with URI mode=ro and PRAGMA query_only = ON.
  3. sqlite3.set_authorizer denies everything by default, allowing only
     SELECT, READ, RECURSIVE, and a short allowlist of safe SQL functions
     (blocking INSERT/UPDATE/DELETE/DROP/ATTACH/PRAGMA/load_extension/
     zeroblob/randomblob and any other unlisted function).
  4. sqlite3.set_progress_handler enforces a wall-clock timeout.
  5. Result sets are capped at SQL_MAX_ROWS and flag truncated=True when more
     rows exist.
"""

from __future__ import annotations

import os
import re
import sqlite3
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from services.tabular_parser import ParsedSheet, ParsedWorkbook, sanitize_identifier

ALLOWED_FUNCTIONS: frozenset[str] = frozenset({
    # Aggregates
    "count", "sum", "avg", "min", "max", "total", "group_concat",
    # Math / null / conditional
    "abs", "round", "coalesce", "ifnull", "nullif", "iif",
    # String / type
    "length", "lower", "upper", "trim", "ltrim", "rtrim",
    "substr", "substring", "instr", "replace", "typeof", "like", "glob",
    # Date / time
    "date", "time", "datetime", "strftime", "julianday",
})

_DTYPE_TO_SQLITE = {
    "integer": "INTEGER",
    "float": "REAL",
    "boolean": "INTEGER",
    "date": "TEXT",
    "text": "TEXT",
}

_FIRST_KEYWORD_RE = re.compile(r"^\s*(SELECT|WITH)\b", re.IGNORECASE)
DEFAULT_MAX_LENGTH_BYTES = 1 * 1024 * 1024   # 1 MB max string/blob size
DEFAULT_MAX_SQL_LENGTH = 16 * 1024           # 16 KB max SQL statement length


class TableQueryError(ValueError):
    """Raised when a SQL query is rejected, unsafe, times out, or fails."""


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    truncated: bool
    sql: str


def _get_setting(name: str, default: Any) -> Any:
    try:
        from django.conf import settings
        return getattr(settings, name, default)
    except Exception:
        return default


def get_table_db_path(doc_id: int) -> Path:
    tables_dir = Path(_get_setting("TABLES_DIR", Path("media") / "tables"))
    return tables_dir / f"doc_{doc_id}.sqlite"


def quote_ident(name: str) -> str:
    """Safely double-quote a SQLite identifier (escaping embedded quotes)."""
    return '"' + str(name).replace('"', '""') + '"'


def _normalize_value_for_sqlite(val: Any, dtype_label: str) -> Any:
    if val is None:
        return None
    if isinstance(val, bool):
        return int(val)
    if dtype_label == "text":
        return str(val)
    if dtype_label == "date":
        return str(val)
    return val


def save_workbook_to_sqlite(
    workbook: ParsedWorkbook,
    doc_id: int,
    db_path: str | Path | None = None,
) -> Path:
    """
    Write all sheets of a ParsedWorkbook into a single SQLite file.
    Writes to a temp file first and atomically replaces the target path.
    """
    target = Path(db_path) if db_path is not None else get_table_db_path(doc_id)
    target.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(prefix=f"doc_{doc_id}_", suffix=".sqlite.tmp", dir=str(target.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        conn = sqlite3.connect(str(tmp_path))
        try:
            for sheet in workbook.sheets:
                _write_sheet(conn, sheet)
            conn.commit()
        finally:
            conn.close()
        os.replace(str(tmp_path), str(target))
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return target


def _write_sheet(conn: sqlite3.Connection, sheet: ParsedSheet) -> None:
    # Always sanitize and quote table & column names from uploaded files.
    table_sql = quote_ident(sanitize_identifier(sheet.table_name, fallback="sheet"))
    col_defs: list[str] = []
    safe_col_names: list[str] = []
    col_dtypes: list[str] = []
    seen: dict[str, int] = {}

    for idx, col in enumerate(sheet.columns, start=1):
        base = sanitize_identifier(col.get("sql_name") or col.get("name") or "", fallback=f"col_{idx}")
        count = seen.get(base, 0) + 1
        seen[base] = count
        safe_name = base if count == 1 else f"{base}_{count}"
        dtype_label = col.get("dtype", "text")
        sqlite_type = _DTYPE_TO_SQLITE.get(dtype_label, "TEXT")

        safe_col_names.append(safe_name)
        col_dtypes.append(dtype_label)
        col_defs.append(f"{quote_ident(safe_name)} {sqlite_type}")

    conn.execute(f"DROP TABLE IF EXISTS {table_sql}")
    conn.execute(f"CREATE TABLE {table_sql} ({', '.join(col_defs)})")

    if sheet.row_count == 0:
        return

    quoted_cols = ", ".join(quote_ident(c) for c in safe_col_names)
    placeholders = ", ".join("?" for _ in safe_col_names)
    insert_sql = f"INSERT INTO {table_sql} ({quoted_cols}) VALUES ({placeholders})"

    df_cols = [col["name"] for col in sheet.columns]
    rows_to_insert: list[tuple[Any, ...]] = []
    for raw_row in zip(*(sheet.df[name].tolist() for name in df_cols)):
        rows_to_insert.append(
            tuple(_normalize_value_for_sqlite(val, dtype) for val, dtype in zip(raw_row, col_dtypes))
        )

    conn.executemany(insert_sql, rows_to_insert)


def delete_table_db(doc_id: int, db_path: str | Path | None = None) -> bool:
    """Remove a document's SQLite file if it exists. Returns True if deleted."""
    target = Path(db_path) if db_path is not None else get_table_db_path(doc_id)
    if target.exists():
        target.unlink()
        return True
    return False


def _strip_comments_and_check_single_statement(sql: str) -> str:
    """
    Validate that `sql` contains exactly one statement (optional single trailing ';').
    Handles single-quoted strings, double-quoted identifiers, -- line comments,
    and /* block comments */.
    """
    if not isinstance(sql, str) or not sql.strip():
        raise TableQueryError("Query must be a non-empty SQL string.")

    out: list[str] = []
    i = 0
    n = len(sql)
    in_single = False
    in_double = False
    seen_semicolon = False

    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""

        if in_single:
            out.append(ch)
            if ch == "'":
                if nxt == "'":
                    out.append(nxt)
                    i += 2
                    continue
                in_single = False
            i += 1
            continue

        if in_double:
            out.append(ch)
            if ch == '"':
                if nxt == '"':
                    out.append(nxt)
                    i += 2
                    continue
                in_double = False
            i += 1
            continue

        # Comments outside quotes
        if ch == "-" and nxt == "-":
            while i < n and sql[i] != "\n":
                i += 1
            out.append(" ")
            continue
        if ch == "/" and nxt == "*":
            end = sql.find("*/", i + 2)
            if end == -1:
                raise TableQueryError("Unterminated block comment in SQL query.")
            i = end + 2
            out.append(" ")
            continue

        if ch == "'":
            if seen_semicolon:
                raise TableQueryError("Only a single SQL statement is allowed.")
            in_single = True
            out.append(ch)
            i += 1
            continue

        if ch == '"':
            if seen_semicolon:
                raise TableQueryError("Only a single SQL statement is allowed.")
            in_double = True
            out.append(ch)
            i += 1
            continue

        if ch == ";":
            if seen_semicolon:
                raise TableQueryError("Only a single SQL statement is allowed.")
            seen_semicolon = True
            i += 1
            continue

        if seen_semicolon and not ch.isspace():
            raise TableQueryError("Only a single SQL statement is allowed.")

        out.append(ch)
        i += 1

    if in_single or in_double:
        raise TableQueryError("Unterminated quote in SQL query.")

    cleaned = "".join(out).strip()
    if not cleaned:
        raise TableQueryError("Query must be a non-empty SQL string.")
    if not _FIRST_KEYWORD_RE.match(cleaned):
        raise TableQueryError("Only read-only SELECT or WITH queries are allowed.")
    return cleaned


def _make_authorizer():
    allowed_actions = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ}
    if hasattr(sqlite3, "SQLITE_RECURSIVE"):
        allowed_actions.add(sqlite3.SQLITE_RECURSIVE)

    def authorizer(action: int, arg1: Any, arg2: Any, dbname: Any, source: Any) -> int:
        if action in allowed_actions:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION and isinstance(arg2, str):
            if arg2.lower() in ALLOWED_FUNCTIONS:
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_DENY

    return authorizer


def execute_readonly_sql(
    db_path: str | Path,
    sql: str,
    *,
    timeout_sec: float | None = None,
    max_rows: int | None = None,
    max_length_bytes: int | None = None,
    max_sql_length: int | None = None,
) -> QueryResult:
    """
    Execute a single read-only SELECT/WITH query against a document SQLite DB.
    Enforces mode=ro, PRAGMA query_only=ON, strict authorizer, timeout,
    string/blob length cap, SQL length cap, and row cap.
    """
    path = Path(db_path)
    if not path.is_file():
        raise TableQueryError(f"Table database not found: {path}")

    sql_limit = int(_get_setting("SQL_MAX_SQL_LENGTH", DEFAULT_MAX_SQL_LENGTH)) if max_sql_length is None else int(max_sql_length)
    len_limit = int(_get_setting("SQL_MAX_LENGTH_BYTES", DEFAULT_MAX_LENGTH_BYTES)) if max_length_bytes is None else int(max_length_bytes)

    if isinstance(sql, str) and len(sql.encode("utf-8")) > sql_limit:
        raise TableQueryError(f"SQL query exceeds the maximum length of {sql_limit} bytes.")

    cleaned_sql = _strip_comments_and_check_single_statement(sql)
    timeout = float(_get_setting("SQL_TIMEOUT_SEC", 2.0)) if timeout_sec is None else float(timeout_sec)
    row_cap = int(_get_setting("SQL_MAX_ROWS", 200)) if max_rows is None else int(max_rows)

    uri = f"{path.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=timeout)
    try:
        if hasattr(conn, "setlimit"):
            if hasattr(sqlite3, "SQLITE_LIMIT_LENGTH"):
                conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, len_limit)
            if hasattr(sqlite3, "SQLITE_LIMIT_SQL_LENGTH"):
                conn.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, sql_limit)

        conn.execute("PRAGMA query_only = ON;")
        conn.set_authorizer(_make_authorizer())

        deadline = time.monotonic() + timeout

        def progress_handler() -> int:
            return 1 if time.monotonic() >= deadline else 0

        conn.set_progress_handler(progress_handler, 1000)

        cursor = conn.execute(cleaned_sql)
        columns = [desc[0] for desc in (cursor.description or [])]
        fetched = cursor.fetchmany(row_cap + 1)
        truncated = len(fetched) > row_cap
        rows = [list(r) for r in fetched[:row_cap]]

        return QueryResult(
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
            sql=cleaned_sql,
        )
    except sqlite3.DatabaseError as exc:
        msg = str(exc)
        low = msg.lower()
        if "interrupted" in low:
            raise TableQueryError(f"Query timed out after {timeout:.1f}s.") from exc
        if "not authorized" in low:
            raise TableQueryError(f"Query blocked by read-only policy: {msg}") from exc
        if "too big" in low or "too long" in low:
            raise TableQueryError(f"Query exceeded size limit: {msg}") from exc
        raise TableQueryError(f"SQL error: {msg}") from exc
    finally:
        conn.close()
