import json

import pytest
from django.urls import reverse

from evaluation.fake_embedder import HashEmbedder
from ragapp.models import ChatMessage, ChatSession, Document
from services import rag_pipeline as rp
from services.table_store import save_workbook_to_sqlite
from services.tabular_parser import parse_tabular_file


@pytest.fixture
def pdf_and_csv_docs(tmp_path, settings, monkeypatch):
    monkeypatch.setattr("django.test.client.store_rendered_templates", lambda *a, **kw: None)
    settings.CHROMA_DIR = str(tmp_path / "chroma")
    settings.TABLES_DIR = tmp_path / "tables"
    rp._collection = None
    rp._chroma_client = None
    rp._embedder = HashEmbedder()

    # PDF doc indexed in Chroma
    pdf_doc = Document.objects.create(
        id=201,
        title="company_policy",
        file="documents/company_policy.pdf",
        file_type=Document.FILE_TYPE_PDF,
        status=Document.STATUS_READY,
        chunk_count=1,
    )
    rp.ingest_text(pdf_doc.id, pdf_doc.title, "Employees receive 20 days of annual paid leave.")

    # CSV doc indexed in SQLite + Chroma
    csv_path = tmp_path / "orders.csv"
    csv_path.write_text("order_id,region,total\n00101,South,1500\n00102,East,250\n", encoding="utf-8")
    parsed = parse_tabular_file(csv_path, doc_id=202)
    db_path = save_workbook_to_sqlite(parsed, doc_id=202, db_path=tmp_path / "tables" / "doc_202.sqlite")
    csv_doc = Document.objects.create(
        id=202,
        title="orders",
        file="documents/orders.csv",
        file_type=Document.FILE_TYPE_CSV,
        status=Document.STATUS_READY,
        row_count=parsed.total_rows,
        chunk_count=2,
        schema_summary={"sheets": [s.schema for s in parsed.sheets]},
        table_db_path=str(db_path),
    )
    rp.ingest_records(csv_doc.id, csv_doc.title, [
        {"text": "Sheet: orders | row: 1 | order_id: 00101 | region: South | total: 1500", "metadata": {"doc_type": "table", "sheet": "orders", "row_number": 1}},
        {"text": "Sheet: orders | row: 2 | order_id: 00102 | region: East | total: 250", "metadata": {"doc_type": "table", "sheet": "orders", "row_number": 2}},
    ])
    return pdf_doc, csv_doc


@pytest.mark.django_db
def test_chat_dropdown_lists_all_documents_and_ready_files(client, pdf_and_csv_docs):
    pdf_doc, csv_doc = pdf_and_csv_docs
    Document.objects.create(
        title="pending_file",
        file="documents/pending.csv",
        file_type=Document.FILE_TYPE_CSV,
        status=Document.STATUS_PENDING,
    )
    html = client.get(reverse("chat")).content.decode("utf-8")
    assert "All documents" in html
    assert f'value="{pdf_doc.id}"' in html
    assert f'value="{csv_doc.id}"' in html
    assert "pending_file" not in html


@pytest.mark.django_db
@pytest.mark.parametrize("bad_doc_id", ["abc", -1, 9999, True])
def test_ask_validates_doc_id_on_server(client, pdf_and_csv_docs, bad_doc_id):
    resp = client.post(
        reverse("ask"),
        data=json.dumps({"question": "Hello", "doc_id": bad_doc_id}),
        content_type="application/json",
    )
    assert resp.status_code == 400


@pytest.mark.django_db
def test_selecting_pdf_restricts_full_text_and_skips_sql(client, pdf_and_csv_docs, monkeypatch):
    pdf_doc, _ = pdf_and_csv_docs
    captured = {}

    def fake_llm(prompt):
        captured["prompt"] = prompt
        return "20 days of annual paid leave."

    monkeypatch.setattr(rp, "call_llm", fake_llm)
    resp = client.post(
        reverse("ask"),
        data=json.dumps({"question": "How many leave days?", "doc_id": pdf_doc.id}),
        content_type="application/json",
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["route"] == "lookup"
    assert data["method_label"] == "Search"
    assert data["files"] == ["company_policy"]
    assert "20 days" in captured["prompt"]
    # CSV rows must NOT leak into the PDF-restricted full-text prompt.
    assert "00101" not in captured["prompt"]

    # Saved in history and rendered on reload.
    saved = ChatMessage.objects.filter(role=ChatMessage.ROLE_ASSISTANT).latest("id")
    assert saved.metadata["method_label"] == "Search"
    assert saved.metadata["files"] == ["company_policy"]
    page = client.get(reverse("chat")).content.decode("utf-8")
    assert "Search · company_policy" in page


@pytest.mark.django_db
def test_selecting_csv_routes_sql_and_persists_label(client, pdf_and_csv_docs, monkeypatch):
    _, csv_doc = pdf_and_csv_docs
    replies = iter([
        json.dumps({"route": "sql", "doc_id": csv_doc.id}),
        '{"sql": "SELECT SUM(total) AS total_sales FROM d202_orders"}',
        "Total sales are **1750**.",
    ])
    monkeypatch.setattr(rp, "call_llm", lambda prompt: next(replies))

    resp = client.post(
        reverse("ask"),
        data=json.dumps({"question": "What are total sales?", "doc_id": csv_doc.id}),
        content_type="application/json",
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["route"] == "sql"
    assert data["method_label"] == "SQL"
    assert data["files"] == ["orders"]
    assert "SUM(total)" in data["query_used"]

    page = client.get(reverse("chat")).content.decode("utf-8")
    assert "SQL · orders" in page
    assert "SUM(total)" in page


@pytest.mark.django_db
def test_all_documents_asks_which_file_when_ambiguous(tmp_path, settings):
    settings.TABLES_DIR = tmp_path / "tables"
    for did, title in ((301, "q1_sales"), (302, "q2_sales")):
        p = tmp_path / f"{title}.csv"
        p.write_text("id,total\n1,10\n", encoding="utf-8")
        parsed = parse_tabular_file(p, doc_id=did)
        db_path = save_workbook_to_sqlite(parsed, doc_id=did, db_path=tmp_path / "tables" / f"doc_{did}.sqlite")
        Document.objects.create(
            id=did,
            title=title,
            file=f"documents/{title}.csv",
            file_type=Document.FILE_TYPE_CSV,
            status=Document.STATUS_READY,
            row_count=1,
            schema_summary={"sheets": [s.schema for s in parsed.sheets]},
            table_db_path=str(db_path),
        )

    res = rp.answer_question(
        "What are total sales?",
        llm_fn=lambda p: '{"route": "clarify", "doc_id": null}',
        doc_id=None,
    )
    assert res["route"] == "clarify"
    assert "q1_sales" in res["answer"]
    assert "q2_sales" in res["answer"]
