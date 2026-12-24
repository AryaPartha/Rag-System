import datetime as dt
import zipfile
from pathlib import Path

import openpyxl
import pytest

from services.tabular_parser import TabularParseError, parse_tabular_file


def _save_wb(path: Path, builder) -> Path:
    wb = openpyxl.Workbook()
    builder(wb)
    wb.save(path)
    wb.close()
    return path


def test_rejects_xls_and_other_extensions(tmp_path):
    xls = tmp_path / "legacy.xls"
    xls.write_bytes(b"fake")
    with pytest.raises(TabularParseError, match="Unsupported"):
        parse_tabular_file(xls)


def test_csv_preserves_leading_zeros_negative_numbers_and_formulas(tmp_path):
    p = tmp_path / "orders.csv"
    p.write_text(
        "customer_id,amount,note\n"
        "00123,-42.5,=SUM(A1:A2)\n"
        "00456,100.0,+1-555-0100\n",
        encoding="utf-8",
    )
    wb = parse_tabular_file(p, doc_id=7)
    assert wb.file_type == "csv"
    sheet = wb.sheets[0]
    assert sheet.table_name == "d7_orders"
    assert sheet.row_count == 2
    assert list(sheet.df["customer_id"]) == ["00123", "00456"]
    assert list(sheet.df["amount"]) == [-42.5, 100.0]
    assert list(sheet.df["note"]) == ["=SUM(A1:A2)", "+1-555-0100"]


def test_csv_semicolon_delimiter_and_cp1252_encoding(tmp_path):
    p = tmp_path / "eu.csv"
    content = "city;price;label\nMünchen;-10;café\nZürich;25;naïve\n"
    p.write_bytes(content.encode("cp1252"))

    wb = parse_tabular_file(p)
    sheet = wb.sheets[0]
    assert list(sheet.df["city"]) == ["München", "Zürich"]
    assert list(sheet.df["price"]) == [-10, 25]
    assert list(sheet.df["label"]) == ["café", "naïve"]


def test_csv_tab_delimiter_and_utf8_bom(tmp_path):
    p = tmp_path / "tsv.csv"
    content = "sku\tqty\tname\n00099\t-5\tWidget — Pro\n00100\t12\tGadget\n"
    p.write_bytes(content.encode("utf-8-sig"))

    wb = parse_tabular_file(p)
    sheet = wb.sheets[0]
    assert list(sheet.df.columns) == ["sku", "qty", "name"]
    assert list(sheet.df["sku"]) == ["00099", "00100"]
    assert list(sheet.df["qty"]) == [-5, 12]


def test_csv_blank_rows_cols_and_duplicate_headers(tmp_path):
    p = tmp_path / "messy.csv"
    p.write_text(
        "\n\n"
        "id,,amount,amount,\n"
        "01,,10,20,\n"
        ",,,,\n"
        "02,,-5,30,\n",
        encoding="utf-8",
    )
    wb = parse_tabular_file(p)
    sheet = wb.sheets[0]
    assert list(sheet.df.columns) == ["id", "amount", "amount_2"]
    assert [c["sql_name"] for c in sheet.columns] == ["id", "amount", "amount_2"]
    assert sheet.row_count == 2
    assert list(sheet.df["id"]) == ["01", "02"]
    assert list(sheet.df["amount"]) == [10, -5]
    assert list(sheet.df["amount_2"]) == [20, 30]


def test_xlsx_two_sheets_blank_rows_and_leading_zeros(tmp_path):
    p = tmp_path / "multi.xlsx"

    def build(wb):
        s1 = wb.active
        s1.title = "Orders"
        s1.append([None, None, None])
        s1.append(["order_id", "customer_id", "total"])
        s1.append(["0001", "0042", -19.99])
        s1.append([None, None, None])
        s1.append(["0002", "0043", 50])

        s2 = wb.create_sheet("Products")
        s2.append(["sku", "name"])
        s2.append(["A-100", "Alpha"])

    _save_wb(p, build)
    wb = parse_tabular_file(p, doc_id=3)
    assert wb.file_type == "xlsx"
    assert [s.sheet_name for s in wb.sheets] == ["Orders", "Products"]
    assert wb.total_rows == 3
    assert list(wb.sheets[0].df["customer_id"]) == ["0042", "0043"]
    assert list(wb.sheets[0].df["total"]) == [-19.99, 50]
    assert wb.sheets[0].schema["columns"][0]["sample_values"] == ["0001", "0002"]


def test_xlsx_merged_headers_and_duplicate_columns(tmp_path):
    p = tmp_path / "merged.xlsx"

    def build(wb):
        ws = wb.active
        ws.title = "Report"
        ws["A1"] = "Region"
        ws["B1"] = "Sales"
        ws.merge_cells("B1:C1")
        ws["D1"] = "Note"
        ws["E1"] = "Note"
        ws["B2"] = "Q1"
        ws["C2"] = "Q2"
        ws.append(["West", 100, -25, "ok", "extra"])

    _save_wb(p, build)
    wb = parse_tabular_file(p)
    sheet = wb.sheets[0]
    assert list(sheet.df.columns) == ["Region", "Sales / Q1", "Sales / Q2", "Note", "Note_2"]
    assert list(sheet.df["Sales / Q2"]) == [-25]
    assert sheet.row_count == 1


def test_empty_and_corrupted_files(tmp_path):
    empty = tmp_path / "empty.csv"
    empty.write_bytes(b"")
    with pytest.raises(TabularParseError, match="empty"):
        parse_tabular_file(empty)

    whitespace = tmp_path / "ws.csv"
    whitespace.write_text("   \n\n  ", encoding="utf-8")
    with pytest.raises(TabularParseError, match="empty"):
        parse_tabular_file(whitespace)

    corrupt = tmp_path / "corrupt.xlsx"
    corrupt.write_bytes(b"not a zip file at all")
    with pytest.raises(TabularParseError, match="Corrupted"):
        parse_tabular_file(corrupt)


def test_enforces_upload_row_sheet_and_zip_limits(tmp_path):
    # Upload size limit
    big = tmp_path / "big.csv"
    big.write_text("a\n" + ("x" * 2048), encoding="utf-8")
    with pytest.raises(TabularParseError, match="upload limit"):
        parse_tabular_file(big, max_upload_mb=0.001)

    # Row limit
    many_rows = tmp_path / "rows.csv"
    many_rows.write_text("id\n" + "\n".join(str(i) for i in range(10)), encoding="utf-8")
    with pytest.raises(TabularParseError, match="exceeding the limit"):
        parse_tabular_file(many_rows, max_rows=5)

    # Sheet limit
    many_sheets = tmp_path / "sheets.xlsx"

    def build_sheets(wb):
        wb.active.title = "S1"
        wb.active.append(["a"])
        wb.active.append([1])
        for i in (2, 3):
            s = wb.create_sheet(f"S{i}")
            s.append(["a"])
            s.append([i])

    _save_wb(many_sheets, build_sheets)
    with pytest.raises(TabularParseError, match="sheets"):
        parse_tabular_file(many_sheets, max_sheets=2)

    # Zip uncompressed size limit
    bomb = tmp_path / "bomb.xlsx"
    with zipfile.ZipFile(bomb, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("xl/worksheets/sheet1.xml", "A" * (2 * 1024 * 1024))
    with pytest.raises(TabularParseError, match="safety limit"):
        parse_tabular_file(bomb, max_zip_mb=0.5)


def test_na_none_null_text_preserved_and_empty_is_none(tmp_path):
    csv_path = tmp_path / "literals.csv"
    csv_path.write_text(
        "id,label\n"
        "1,NA\n"
        "2,None\n"
        "3,NULL\n"
        "4,\n",
        encoding="utf-8",
    )
    csv_sheet = parse_tabular_file(csv_path).sheets[0]
    assert list(csv_sheet.df["label"]) == ["NA", "None", "NULL", None]

    xlsx_path = tmp_path / "literals.xlsx"

    def build(wb):
        ws = wb.active
        ws.append(["id", "label"])
        ws.append([1, "NA"])
        ws.append([2, "None"])
        ws.append([3, "NULL"])
        ws.append([4, None])

    _save_wb(xlsx_path, build)
    xlsx_sheet = parse_tabular_file(xlsx_path).sheets[0]
    assert list(xlsx_sheet.df["label"]) == ["NA", "None", "NULL", None]


def test_date_columns_csv_and_xlsx_iso_without_guessing_ambiguous(tmp_path):
    csv_path = tmp_path / "dates.csv"
    csv_path.write_text(
        "iso_date,ambiguous_date\n"
        "2026-03-04,03/04/2026\n"
        "2026-12-24,04/05/2026\n",
        encoding="utf-8",
    )
    csv_sheet = parse_tabular_file(csv_path).sheets[0]
    assert list(csv_sheet.df["iso_date"]) == ["2026-03-04", "2026-12-24"]
    assert csv_sheet.columns[0]["dtype"] == "date"
    # Ambiguous slash dates must NOT be guessed or reformatted.
    assert list(csv_sheet.df["ambiguous_date"]) == ["03/04/2026", "04/05/2026"]
    assert csv_sheet.columns[1]["dtype"] == "text"

    xlsx_path = tmp_path / "dates.xlsx"

    def build(wb):
        ws = wb.active
        ws.append(["excel_date", "excel_midnight", "ambiguous_text"])
        ws.append([dt.date(2026, 3, 4), dt.datetime(2026, 12, 24, 0, 0), "03/04/2026"])
        ws.append([dt.date(2026, 12, 24), dt.datetime(2026, 12, 24, 15, 30), "04/05/2026"])

    _save_wb(xlsx_path, build)
    xlsx_sheet = parse_tabular_file(xlsx_path).sheets[0]
    assert list(xlsx_sheet.df["excel_date"]) == ["2026-03-04", "2026-12-24"]
    assert xlsx_sheet.columns[0]["dtype"] == "date"
    assert list(xlsx_sheet.df["excel_midnight"]) == ["2026-12-24", "2026-12-24T15:30:00"]
    assert list(xlsx_sheet.df["ambiguous_text"]) == ["03/04/2026", "04/05/2026"]
    assert xlsx_sheet.columns[2]["dtype"] == "text"
