import asyncio
import json
from pathlib import Path

import pytest

from mcp_server import tools
from services.table_store import save_workbook_to_sqlite
from services.tabular_parser import parse_tabular_file

CORPUS_DIR = Path(__file__).resolve().parent.parent / "evaluation" / "corpus"
GOLDEN_PATH = Path(__file__).resolve().parent.parent / "evaluation" / "tabular_golden.json"
GOLDEN = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("MCP_API_KEY", "secret")


@pytest.fixture
def indexed_dbs(tmp_path):
    dbs = {}
    for case in GOLDEN["cases"]:
        doc_id = case["doc_id"]
        if doc_id in dbs:
            continue
        parsed = parse_tabular_file(CORPUS_DIR / case["file"], doc_id=doc_id)
        db_path = save_workbook_to_sqlite(parsed, doc_id=doc_id, db_path=tmp_path / f"doc_{doc_id}.sqlite")
        dbs[doc_id] = str(db_path)
    return dbs


@pytest.mark.parametrize("case", GOLDEN["cases"], ids=lambda c: c["id"])
def test_tabular_golden_cases_exact_results(indexed_dbs, case):
    res = tools.query_table(
        case["doc_id"],
        case["sql"],
        api_key="secret",
        db_resolver=lambda did: indexed_dbs.get(did),
    )
    assert res["ok"] is True
    assert res["columns"] == case["expected_columns"]
    assert res["rows"] == case["expected_rows"]
    assert res["truncated"] is False


def test_list_tables_returns_schemas_without_file_paths():
    sample = [{
        "doc_id": 101,
        "title": "demo_orders",
        "file_type": "csv",
        "row_count": 6,
        "table_db_path": "C:/secret/path/doc_101.sqlite",
        "schema_summary": {"sheets": []},
    }]
    res = tools.list_tables(api_key="secret", table_provider=lambda: sample)
    assert res["ok"] is True
    assert res["count"] == 1
    assert "table_db_path" not in json.dumps(res)


@pytest.mark.parametrize("bad_key", [None, "", "wrong"])
def test_tabular_mcp_tools_reject_bad_api_key(bad_key):
    assert tools.list_tables(api_key=bad_key)["error"]["code"] == "unauthorized"
    assert tools.query_table(1, "SELECT 1", api_key=bad_key)["error"]["code"] == "unauthorized"


def test_query_table_unknown_doc_id_and_invalid_doc_id(indexed_dbs):
    missing = tools.query_table(999, "SELECT 1", api_key="secret", db_resolver=lambda did: indexed_dbs.get(did))
    assert missing["ok"] is False and missing["error"]["code"] == "not_found"

    invalid = tools.query_table(True, "SELECT 1", api_key="secret", db_resolver=lambda did: indexed_dbs.get(did))
    assert invalid["ok"] is False and invalid["error"]["code"] == "invalid_argument"


@pytest.mark.parametrize("bad_sql", [
    "DROP TABLE d101_demo_orders",
    "INSERT INTO d101_demo_orders VALUES ('x','y','2026-01-01','E','P',1,1)",
    "DELETE FROM d101_demo_orders",
    "ATTACH DATABASE ':memory:' AS other",
    "PRAGMA table_info(d101_demo_orders)",
])
def test_query_table_blocks_write_attempts(indexed_dbs, bad_sql):
    res = tools.query_table(101, bad_sql, api_key="secret", db_resolver=lambda did: indexed_dbs.get(did))
    assert res["ok"] is False
    assert res["error"]["code"] == "invalid_query"


def test_query_table_flags_truncation(indexed_dbs):
    res = tools.query_table(
        101,
        "SELECT order_id FROM d101_demo_orders ORDER BY order_id",
        api_key="secret",
        db_resolver=lambda did: indexed_dbs.get(did),
        max_rows=2,
    )
    assert res["ok"] is True
    assert res["row_count"] == 2
    assert res["truncated"] is True


def test_mcp_server_registers_list_tables_and_query_table():
    from mcp_server import server

    listed = asyncio.run(server.mcp.list_tools())
    names = [t.name for t in getattr(listed, "tools", listed)]
    assert "search_documents" in names
    assert "list_tables" in names
    assert "query_table" in names
