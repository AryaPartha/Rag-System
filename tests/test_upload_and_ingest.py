import datetime as dt
import io
from pathlib import Path

import openpyxl
import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from django.urls import reverse
from django.utils import timezone

from evaluation.fake_embedder import HashEmbedder
from ragapp.models import Document
from ragapp.views import _ingest_document_async
from services import rag_pipeline as rp


@pytest.fixture
def isolated_env(tmp_path, settings, monkeypatch):
    media_root = tmp_path / "media"
    chroma_dir = tmp_path / "chroma"
    tables_dir = media_root / "tables"
    media_root.mkdir(parents=True, exist_ok=True)
    chroma_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    settings.MEDIA_ROOT = media_root
    settings.CHROMA_DIR = str(chroma_dir)
    settings.TABLES_DIR = tables_dir
    settings.MAX_UPLOAD_MB = 10
    settings.MAX_EMBED_ROWS = 5000

    rp._collection = None
    rp._chroma_client = None
    rp._embedder = HashEmbedder()

    # Run background ingestion synchronously inside tests.
    class SyncThread:
        def __init__(self, target, args=(), daemon=True):
            self.target = target
            self.args = args

        def start(self):
            self.target(*self.args)

    monkeypatch.setattr("ragapp.views.threading.Thread", SyncThread)
    # Work around Django 4.2 Context.__copy__ bug under Python 3.14 in test client signal hook.
    monkeypatch.setattr("django.test.client.store_rendered_templates", lambda *a, **kw: None)
    return {"media_root": media_root, "chroma_dir": chroma_dir, "tables_dir": tables_dir}


def _make_xlsx_bytes(sheets: dict[str, list[list]]) -> bytes:
    wb = openpyxl.Workbook()
    first = True
    for name, rows in sheets.items():
        ws = wb.active if first else wb.create_sheet(name)
        ws.title = name
        first = False
        for r in rows:
            ws.append(r)
    buf = io.BytesIO()
    wb.save(buf)
    wb.close()
    return buf.getvalue()


@pytest.mark.django_db
def test_upload_csv_ingests_sqlite_and_batched_chroma(client, isolated_env, settings):
    settings.MAX_EMBED_ROWS = 2
    csv_bytes = (
        "customer_id,region,amount\n"
        "0042,West,100\n"
        "0043,East,200\n"
        "0044,North,300\n"
    ).encode("utf-8")
    f = SimpleUploadedFile("orders.csv", csv_bytes, content_type="text/csv")

    resp = client.post(reverse("upload"), {"file": f})
    assert resp.status_code == 302

    doc = Document.objects.get(title="orders")
    assert doc.file_type == Document.FILE_TYPE_CSV
    assert doc.status == Document.STATUS_READY
    assert doc.row_count == 3
    assert doc.chunk_count == 2
    assert doc.schema_summary["embedding_truncated"] is True
    assert doc.schema_summary["embedded_rows"] == 2
    assert Path(doc.table_db_path).is_file()

    # Check Chroma metadata has sheet & row_number.
    col = rp._get_collection()
    stored = col.get(where={"doc_id": doc.id})
    assert len(stored["ids"]) == 2
    assert all(m["doc_type"] == "table" for m in stored["metadatas"])
    assert sorted(m["row_number"] for m in stored["metadatas"]) == [1, 2]

    # UI tells the user when rows were not embedded.
    page = client.get(reverse("index")).content.decode("utf-8")
    assert "2/3 embedded" in page


@pytest.mark.django_db
def test_upload_xlsx_ingests_multiple_sheets(client, isolated_env):
    data = _make_xlsx_bytes({
        "Orders": [["order_id", "total"], ["0001", 50], ["0002", -10]],
        "Products": [["sku", "name"], ["A-100", "Widget"]],
    })
    f = SimpleUploadedFile(
        "report.xlsx",
        data,
        content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    resp = client.post(reverse("upload"), {"file": f})
    assert resp.status_code == 302

    doc = Document.objects.get(title="report")
    assert doc.file_type == Document.FILE_TYPE_XLSX
    assert doc.status == Document.STATUS_READY
    assert doc.row_count == 3
    assert doc.chunk_count == 3
    assert len(doc.schema_summary["sheets"]) == 2
    assert Path(doc.table_db_path).is_file()


@pytest.mark.django_db
def test_upload_pdf_behavior_unchanged(client, isolated_env, monkeypatch):
    monkeypatch.setattr(rp, "extract_text_from_pdf", lambda path: "This is a PDF document about retrieval systems.")
    f = SimpleUploadedFile("manual.pdf", b"%PDF-1.4 dummy pdf content", content_type="application/pdf")

    resp = client.post(reverse("upload"), {"file": f})
    assert resp.status_code == 302

    doc = Document.objects.get(title="manual")
    assert doc.file_type == Document.FILE_TYPE_PDF
    assert doc.status == Document.STATUS_READY
    assert doc.chunk_count >= 1
    assert doc.table_db_path == ""


@pytest.mark.django_db
def test_server_rejects_xls_bad_magic_and_oversized(client, isolated_env, settings):
    xls = SimpleUploadedFile("old.xls", b"dummy", content_type="application/vnd.ms-excel")
    res = client.post(reverse("upload"), {"file": xls})
    assert res.status_code == 200
    assert "Only PDF, CSV, and XLSX" in res.content.decode("utf-8")
    assert Document.objects.count() == 0

    bad_pdf = SimpleUploadedFile("fake.pdf", b"not actually a pdf", content_type="application/pdf")
    res = client.post(reverse("upload"), {"file": bad_pdf})
    assert "Invalid PDF" in res.content.decode("utf-8")
    assert Document.objects.count() == 0

    bad_xlsx = SimpleUploadedFile("fake.xlsx", b"not a zip", content_type="application/octet-stream")
    res = client.post(reverse("upload"), {"file": bad_xlsx})
    assert "Invalid XLSX" in res.content.decode("utf-8")
    assert Document.objects.count() == 0

    settings.MAX_UPLOAD_MB = 0.0001
    big_csv = SimpleUploadedFile("big.csv", b"a,b\n" + b"1,2\n" * 200, content_type="text/csv")
    res = client.post(reverse("upload"), {"file": big_csv})
    assert "upload limit" in res.content.decode("utf-8")
    assert Document.objects.count() == 0


@pytest.mark.django_db
def test_partial_ingestion_failure_cleans_up_vectors_and_sqlite(isolated_env, monkeypatch):
    csv_path = isolated_env["media_root"] / "documents" / "fail.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.write_text("id,name\n1,Alice\n2,Bob\n", encoding="utf-8")

    doc = Document.objects.create(
        title="fail",
        file="documents/fail.csv",
        file_type=Document.FILE_TYPE_CSV,
        status=Document.STATUS_PENDING,
    )

    # Simulate failure partway through embedding after writing SQLite + 1 vector.
    def failing_ingest_records(doc_id, title, records, batch_size=256):
        col = rp._get_collection()
        col.add(
            documents=["partial"],
            embeddings=rp._get_embedder().encode(["partial"], show_progress_bar=False).tolist(),
            ids=[f"doc{doc_id}_chunk0"],
            metadatas=[{"doc_id": doc_id, "title": title, "chunk_index": 0}],
        )
        raise RuntimeError("embedding boom")

    monkeypatch.setattr(rp, "ingest_records", failing_ingest_records)
    _ingest_document_async(doc.id)

    doc.refresh_from_db()
    assert doc.status == Document.STATUS_ERROR
    assert "embedding boom" in doc.error_message
    assert doc.table_db_path == ""
    assert not (isolated_env["tables_dir"] / f"doc_{doc.id}.sqlite").exists()
    assert rp._get_collection().get(where={"doc_id": doc.id})["ids"] == []


@pytest.mark.django_db
def test_delete_removes_file_vectors_and_sqlite(client, isolated_env):
    f = SimpleUploadedFile("todelete.csv", b"id,name\n1,One\n", content_type="text/csv")
    client.post(reverse("upload"), {"file": f})
    doc = Document.objects.get(title="todelete")
    file_path = Path(doc.file.path)
    db_path = Path(doc.table_db_path)
    assert file_path.is_file()
    assert db_path.is_file()
    assert len(rp._get_collection().get(where={"doc_id": doc.id})["ids"]) == 1

    resp = client.post(reverse("delete_document", args=[doc.id]))
    assert resp.status_code == 302
    assert not Document.objects.filter(id=doc.id).exists()
    assert not file_path.exists()
    assert not db_path.exists()
    assert rp._get_collection().get(where={"doc_id": doc.id})["ids"] == []


@pytest.mark.django_db
def test_stale_processing_job_marked_as_error(client, isolated_env, settings):
    settings.STALE_PROCESSING_MINUTES = 10
    doc = Document.objects.create(
        title="stuck",
        file="documents/stuck.csv",
        file_type=Document.FILE_TYPE_CSV,
        status=Document.STATUS_PROCESSING,
    )
    Document.objects.filter(id=doc.id).update(
        uploaded_at=timezone.now() - dt.timedelta(minutes=20)
    )

    resp = client.get(reverse("document_status", args=[doc.id])).json()
    assert resp["status"] == Document.STATUS_ERROR
    assert "timed out" in resp["error_message"].lower()


@pytest.mark.django_db
def test_ui_escapes_filenames_and_error_messages(client, isolated_env):
    Document.objects.create(
        title="<script>alert(1)</script>",
        file="documents/xss.csv",
        file_type=Document.FILE_TYPE_CSV,
        status=Document.STATUS_ERROR,
        error_message="<img src=x onerror=alert(2)>",
    )
    html = client.get(reverse("index")).content.decode("utf-8")
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "<img src=x onerror=alert(2)>" not in html
    assert "&lt;img src=x onerror=alert(2)&gt;" in html


def test_extract_pdf_handles_font_descriptor_without_bbox(tmp_path):
    """Regression test for pypdf KeyError('bbox') when /FontDescriptor lacks /FontBBox."""
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject, NumberObject

    writer = PdfWriter()
    page = writer.add_blank_page(width=200, height=200)

    font_descriptor = DictionaryObject({
        NameObject("/Type"): NameObject("/FontDescriptor"),
        NameObject("/FontName"): NameObject("/TestFont"),
        NameObject("/Flags"): NumberObject(32),
        # Intentionally omit /FontBBox to reproduce the pypdf 6.6.0 crash.
    })
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/TestFont"),
        NameObject("/FontDescriptor"): writer._add_object(font_descriptor),
    })
    resources = DictionaryObject({
        NameObject("/Font"): DictionaryObject({
            NameObject("/F1"): writer._add_object(font),
        })
    })
    page[NameObject("/Resources")] = resources

    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 10 100 Td (Hello world) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)

    pdf_path = tmp_path / "no_bbox.pdf"
    with pdf_path.open("wb") as fh:
        writer.write(fh)

    text = rp.extract_text_from_pdf(str(pdf_path))
    assert "Hello world" in text
