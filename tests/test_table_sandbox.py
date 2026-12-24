import openpyxl
import pytest

from services.table_store import (
    TableQueryError,
    delete_table_db,
    execute_readonly_sql,
    save_workbook_to_sqlite,
)
from services.tabular_parser import parse_tabular_file


@pytest.fixture
def sample_db(tmp_path):
    xlsx = tmp_path / "sales.xlsx"
    wb = openpyxl.Workbook()

    orders = wb.active
    orders.title = "Orders"
    orders.append(["order_id", "customer_id", "region", "order_date", "amount"])
    orders.append(["0001", "0042", "West", "2026-01-15", 100.5])
    orders.append(["0002", "0042", "West", "2026-02-20", -20.5])
    orders.append(["0003", "0099", "East", "2026-03-10", 250.0])
    orders.append(["0004", "0099", "East", "2026-03-25", 50.0])

    customers = wb.create_sheet("Customers")
    customers.append(["customer_id", "name"])
    customers.append(["0042", "Acme Corp"])
    customers.append(["0099", "Beta LLC"])

    wb.save(xlsx)
    wb.close()

    parsed = parse_tabular_file(xlsx, doc_id=1)
    db_path = tmp_path / "doc_1.sqlite"
    save_workbook_to_sqlite(parsed, doc_id=1, db_path=db_path)
    return db_path


def test_preserves_leading_zeros_numbers_and_iso_dates(sample_db):
    res = execute_readonly_sql(
        sample_db,
        "SELECT order_id, customer_id, order_date, amount FROM d1_orders WHERE customer_id = '0042' ORDER BY order_id",
    )
    assert res.columns == ["order_id", "customer_id", "order_date", "amount"]
    assert res.rows == [
        ["0001", "0042", "2026-01-15", 100.5],
        ["0002", "0042", "2026-02-20", -20.5],
    ]
    assert res.truncated is False


def test_group_by_order_by_date_filter_and_join(sample_db):
    agg = execute_readonly_sql(
        sample_db,
        "SELECT region, SUM(amount) AS total FROM d1_orders GROUP BY region ORDER BY total DESC",
    )
    assert agg.rows == [["East", 300.0], ["West", 80.0]]

    date_res = execute_readonly_sql(
        sample_db,
        "SELECT order_id FROM d1_orders WHERE order_date >= '2026-03-01' ORDER BY order_id",
    )
    assert date_res.rows == [["0003"], ["0004"]]

    join_res = execute_readonly_sql(
        sample_db,
        """
        SELECT c.name, SUM(o.amount) AS revenue
        FROM d1_orders o
        JOIN d1_customers c ON o.customer_id = c.customer_id
        GROUP BY c.name
        ORDER BY revenue DESC
        """,
    )
    assert join_res.rows == [["Beta LLC", 300.0], ["Acme Corp", 80.0]]


def test_row_cap_flags_truncated_results(tmp_path):
    csv_path = tmp_path / "many.csv"
    csv_path.write_text("id,val\n" + "\n".join(f"{i},{i * 2}" for i in range(10)), encoding="utf-8")
    parsed = parse_tabular_file(csv_path, doc_id=2)
    db_path = save_workbook_to_sqlite(parsed, doc_id=2, db_path=tmp_path / "doc_2.sqlite")

    res = execute_readonly_sql(db_path, "SELECT id, val FROM d2_many ORDER BY id", max_rows=3)
    assert res.row_count == 3
    assert res.truncated is True
    assert res.rows == [[0, 0], [1, 2], [2, 4]]


@pytest.mark.parametrize("bad_sql", [
    "INSERT INTO d1_orders VALUES ('x', 'y', 'z', '2026-01-01', 1)",
    "UPDATE d1_orders SET amount = 0",
    "DELETE FROM d1_orders",
    "DROP TABLE d1_orders",
    "ATTACH DATABASE ':memory:' AS extra",
    "PRAGMA table_info(d1_orders)",
    "SELECT load_extension('evil.so')",
    "SELECT * FROM d1_orders; DROP TABLE d1_orders;",
    "SELECT zeroblob(1000000000)",
    "SELECT randomblob(1000000000)",
])
def test_blocks_unsafe_and_disallowed_sql(sample_db, bad_sql):
    with pytest.raises(TableQueryError):
        execute_readonly_sql(sample_db, bad_sql)


def test_blocks_endless_recursive_query_via_timeout(sample_db):
    endless = """
    WITH RECURSIVE cnt(x) AS (
        SELECT 1
        UNION ALL
        SELECT x + 1 FROM cnt
    )
    SELECT x FROM cnt
    """
    with pytest.raises(TableQueryError, match="timed out"):
        execute_readonly_sql(sample_db, endless, timeout_sec=0.3, max_rows=1000000)


def test_hostile_column_names_are_sanitized_and_quoted(tmp_path):
    csv_path = tmp_path / "hostile.csv"
    csv_path.write_text(
        '"id; DROP TABLE x; --","amount""total","select"\n'
        "007,42,ok\n",
        encoding="utf-8",
    )
    parsed = parse_tabular_file(csv_path, doc_id=5)
    db_path = save_workbook_to_sqlite(parsed, doc_id=5, db_path=tmp_path / "doc_5.sqlite")

    sql_names = [c["sql_name"] for c in parsed.sheets[0].columns]
    cols = ", ".join(f'"{name}"' for name in sql_names)
    res = execute_readonly_sql(db_path, f"SELECT {cols} FROM d5_hostile")
    assert res.rows == [["007", 42, "ok"]]


def test_delete_table_db_removes_file(tmp_path):
    db_path = tmp_path / "doc_9.sqlite"
    db_path.write_bytes(b"sqlite")
    assert delete_table_db(9, db_path=db_path) is True
    assert not db_path.exists()
    assert delete_table_db(9, db_path=db_path) is False


@pytest.mark.parametrize("bad_sql", [
    "SELECT printf('%99999999s', 'x')",
    "SELECT format('%99999999s', 'x')",
])
def test_blocks_giant_printf_and_format(sample_db, bad_sql):
    with pytest.raises(TableQueryError):
        execute_readonly_sql(sample_db, bad_sql)


def test_blocks_nested_replace_growth_via_length_limit(sample_db):
    # Each replace doubles the string: 'a' -> 'aa' -> ... -> 2^25 bytes (> 1 MB)
    expr = "'a'"
    for _ in range(25):
        expr = f"replace({expr}, 'a', 'aa')"
    with pytest.raises(TableQueryError, match="size limit|too big|blocked"):
        execute_readonly_sql(sample_db, f"SELECT {expr}")


def test_blocks_large_group_concat_via_length_limit(sample_db):
    # Build a large string via recursive CTE + group_concat exceeding 1 MB.
    sql = """
    WITH RECURSIVE r(i, s) AS (
        SELECT 1, '01234567890123456789012345678901234567890123456789'
        UNION ALL
        SELECT i + 1, s FROM r WHERE i < 30000
    )
    SELECT group_concat(s, ',') FROM r
    """
    with pytest.raises(TableQueryError, match="size limit|too big|timed out"):
        execute_readonly_sql(sample_db, sql, timeout_sec=5.0)


def test_blocks_overly_long_sql_statement(sample_db):
    huge_sql = "SELECT 1 WHERE 1=1 " + ("AND 1=1 " * 3000)
    with pytest.raises(TableQueryError, match="maximum length"):
        execute_readonly_sql(sample_db, huge_sql)
