from __future__ import annotations

import io
import zipfile
from datetime import datetime
from typing import Any, Dict, Tuple
import xml.etree.ElementTree as ET

from Action_Detection_SOP.shifts import WIB
from Action_Detection_SOP.web_mvp.helmet_report import (
    build_helmet_workbook,
    excel_date_serial,
    hlm_alias,
)

_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_T = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t"


def _row(
    uid: str,
    *,
    shift_date: str,
    shift_id: str,
    start: str,
    end: str,
    status: str,
    note: str = "",
    session: str | None = None,
    camera: str = "Camera 16 RW3",
) -> Dict[str, Any]:
    return {
        "alert_uid": uid,
        "shift_date": shift_date,
        "shift_id": shift_id,
        "start_time_iso": start,
        "end_time_iso": end,
        "status": status,
        "review_note": note,
        "related_session_uid": session,
        "camera_id": camera,
    }


def _rows() -> list[Dict[str, Any]]:
    return [
        _row(
            "alert_no_helmet_000001_aa11bb22cc33",
            shift_date="2026-12-01",
            shift_id="S1",
            start="2026-12-01T11:46:46+07:00",
            end="2026-12-01T11:47:24+07:00",
            status="CONFIRMED",
            session="u1",
        ),
        _row(
            "alert_no_helmet_000002_bb22cc33dd44",
            shift_date="2026-12-01",
            shift_id="S1",
            start="2026-12-01T14:05:00+07:00",
            end="2026-12-01T14:06:03+07:00",
            status="DISMISSED",
            note="Operator memakai topi, bukan helm",
            session="u2",
        ),
        _row(
            "alert_no_helmet_000003_cc33dd44ee55",
            shift_date="2026-12-01",
            shift_id="S2",
            start="2026-12-01T16:02:00+07:00",
            end="2026-12-01T16:02:48+07:00",
            status="PENDING",
        ),
        _row(
            "HLM-901",
            shift_date="2026-12-02",
            shift_id="S3",
            start="2026-12-02T03:22:00+07:00",
            end="2026-12-02T03:23:23+07:00",
            status="CONFIRMED",
            note="=1+1",
            session="u1",
        ),
    ]


def _build(rows: list[Dict[str, Any]] | None = None, *, date_from="2026-12-01", date_to="2026-12-02"):
    return build_helmet_workbook(
        rows=_rows() if rows is None else rows,
        applied_date_from=date_from,
        applied_date_to=date_to,
        related_session_ids={"u1": "025186", "u2": "025333"},
        generated_at=datetime(2026, 12, 4, 11, 0, tzinfo=WIB),
    )


class _Book:
    def __init__(self, data: bytes) -> None:
        self.archive = zipfile.ZipFile(io.BytesIO(data))
        root = ET.fromstring(self.archive.read("xl/sharedStrings.xml"))
        self.shared = [
            "".join(t.text or "" for t in si.iter(_T))
            for si in root.findall("m:si", _NS)
        ]

    def sheet(self, index: int) -> Tuple[ET.Element, Dict[str, Tuple[Any, int, str | None]]]:
        root = ET.fromstring(self.archive.read(f"xl/worksheets/sheet{index}.xml"))
        cells: Dict[str, Tuple[Any, int, str | None]] = {}
        for cell in root.iter(f"{{{_NS['m']}}}c"):
            ref = cell.get("r")
            kind = cell.get("t")
            style = int(cell.get("s") or 0)
            value_node = cell.find("m:v", _NS)
            formula_node = cell.find("m:f", _NS)
            value: Any = None
            if value_node is not None and value_node.text is not None:
                text = value_node.text
                if kind == "s":
                    value = self.shared[int(text)]
                elif "." in text or "E" in text.upper():
                    value = float(text)
                else:
                    value = int(text)
            cells[ref] = (value, style, formula_node.text if formula_node is not None else None)
        return root, cells

    def names(self) -> list[str]:
        root = ET.fromstring(self.archive.read("xl/workbook.xml"))
        return [node.get("name") for node in root.iter(f"{{{_NS['m']}}}sheet")]


def test_workbook_sheets_titles_and_merges() -> None:
    book = _Book(_build().content)
    assert book.names() == ["Ringkasan Helm", "Detail Helm"]

    summary, cells = book.sheet(1)
    assert cells["B1"][0] == "Ringkasan Peringatan Tanpa Helm"
    assert cells["B2"][0] == (
        "Periode (tanggal shift): 01 Dec 2026 – 02 Dec 2026    |    Kamera: RW3"
    )
    assert cells["B3"][0] == "Dibuat: 04 Dec 2026 11:00"

    merges = {node.get("ref") for node in summary.iter(f"{{{_NS['m']}}}mergeCell")}
    assert merges == {
        "B5:B6",
        "C5:C6",
        "D5:D6",
        "E5:G5",
        "B7:B10",
        "B11:B14",
        "B15:C15",
    }
    assert summary.find("m:dimension", _NS).get("ref") == "B1:G15"


def test_summary_counts_formulas_and_serials() -> None:
    book = _Book(_build().content)
    _summary, cells = book.sheet(1)

    assert cells["B7"][0] == excel_date_serial(datetime(2026, 12, 1).date()) == 46357
    assert cells["B11"][0] == 46358
    assert cells["C7"][0] == 1 and cells["C8"][0] == 2 and cells["C9"][0] == 3

    assert cells["D7"] == (2, 4, "SUM(E7:G7)")
    assert cells["E7"] == (1, 4, None)
    assert cells["F7"] == (1, 4, None)
    assert cells["G7"] == (0, 4, None)
    assert cells["D8"] == (1, 4, "SUM(E8:G8)")
    assert cells["G8"] == (1, 4, None)

    assert cells["C10"][0] == "Subtotal"
    assert cells["D10"] == (3, 7, "SUM(D7:D9)")
    assert cells["E10"] == (1, 7, "SUM(E7:E9)")
    assert cells["F10"] == (1, 7, "SUM(F7:F9)")
    assert cells["G10"] == (1, 7, "SUM(G7:G9)")

    assert cells["B15"][0] == "TOTAL PERIODE"
    assert cells["D15"] == (4, 8, 'SUMIF(C7:C14,"Subtotal",D7:D14)')
    assert cells["E15"] == (2, 8, 'SUMIF(C7:C14,"Subtotal",E7:E14)')
    assert cells["F15"] == (1, 8, 'SUMIF(C7:C14,"Subtotal",F7:F14)')
    assert cells["G15"] == (1, 8, 'SUMIF(C7:C14,"Subtotal",G7:G14)')


def test_detail_rows_styles_and_values() -> None:
    book = _Book(_build().content)
    sheet, cells = book.sheet(2)

    headers = {
        "B5": "No",
        "C5": "ID Peringatan",
        "D5": "Shift date",
        "E5": "Shift",
        "F5": "Jam Mulai",
        "G5": "Jam Selesai",
        "H5": "Durasi (detik)",
        "I5": "Hasil Review",
        "J5": "Catatan",
        "K5": "Session Terkait",
    }
    for ref, label in headers.items():
        assert cells[ref][0] == label

    assert cells["B6"][0] == 1
    assert cells["C6"][0] == "HLM-AA11BB22"
    assert cells["D6"][0] == 46357
    assert cells["E6"][0] == 1
    assert cells["F6"][0] == 0.49081019
    assert cells["G6"][0] == 0.49125
    assert cells["H6"][0] == 38
    assert cells["I6"] == ("Pelanggaran", 10, None)
    assert cells["J6"][0] == ""
    assert cells["K6"][0] == "025186"

    assert cells["I7"] == ("Bukan Pelanggaran", 9, None)
    assert cells["I8"] == ("Belum Ditinjau", 11, None)
    assert cells["I9"] == ("Pelanggaran", 10, None)
    assert cells["C9"][0] == "HLM-901"
    assert cells["J9"][0] == "=1+1"
    assert cells["K8"][0] == "-"

    assert sheet.find("m:autoFilter", _NS).get("ref") == "B5:K9"
    assert sheet.find("m:dimension", _NS).get("ref") == "B1:K9"
    pane = sheet.find("m:sheetViews/m:sheetView/m:pane", _NS)
    assert pane.get("ySplit") == "5"


def test_filename_camera_and_zero_rows() -> None:
    wb = _build()
    assert wb.filename == "Laporan_Helm_RW3_2026-12-01_sd_2026-12-02.xlsx"

    empty = _build([], date_from=None, date_to=None)
    assert empty.filename == "Laporan_Helm_RW3_ALL_sd_ALL.xlsx"
    book = _Book(empty.content)
    _summary, cells = book.sheet(1)
    assert cells["B7"][0] == "TOTAL PERIODE"
    assert cells["D7"] == (0, 8, None)
    _detail, detail_cells = book.sheet(2)
    assert "B6" not in detail_cells
    assert book.sheet(2)[0].find("m:autoFilter", _NS).get("ref") == "B5:K5"


def test_strict_layout_drops_rows_without_shift() -> None:
    rows = _rows()
    broken = _row(
        "alert_no_helmet_000009_dd44ee55ff66",
        shift_date="2026-12-02",
        shift_id="",
        start="2026-12-02T10:00:00+07:00",
        end="2026-12-02T10:01:00+07:00",
        status="CONFIRMED",
    )
    book = _Book(_build(rows + [broken]).content)
    _summary, cells = book.sheet(1)
    assert cells["D15"][0] == 4
    _detail, detail_cells = book.sheet(2)
    assert "B10" not in detail_cells
    assert book.sheet(2)[0].find("m:autoFilter", _NS).get("ref") == "B5:K9"


def test_alias_collision_and_existing_alias() -> None:
    assert hlm_alias("HLM-901") == "HLM-901"
    assert hlm_alias("alert_no_helmet_000001_aa11bb22cc33") == "HLM-AA11BB22"

    rows = [
        _row("alert_no_helmet_000001_aa11bb22cc33", shift_date="2026-12-01", shift_id="S1", start="2026-12-01T08:00:00+07:00", end="2026-12-01T08:01:00+07:00", status="PENDING"),
        _row("alert_no_helmet_000002_aa11bb22dd44", shift_date="2026-12-01", shift_id="S1", start="2026-12-01T09:00:00+07:00", end="2026-12-01T09:01:00+07:00", status="PENDING"),
    ]
    book = _Book(_build(rows).content)
    _detail, cells = book.sheet(2)
    assert cells["C6"][0] == "HLM-AA11BB22"
    assert cells["C7"][0] == "HLM-AA11BB22-2"
