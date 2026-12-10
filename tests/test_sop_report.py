from __future__ import annotations

import io
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple
import xml.etree.ElementTree as ET

from Action_Detection_SOP.shifts import WIB
from Action_Detection_SOP.web_mvp.helmet_report import excel_date_serial
from Action_Detection_SOP.web_mvp.sop_report import build_sop_workbook

_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_T = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t"


def _at(day: str, hour: int, minute: int) -> str:
    return f"{day}T{hour:02d}:{minute:02d}:00+07:00"


def _frac(hour: int, minute: int = 0, second: int = 0) -> float:
    return round((hour * 3600 + minute * 60 + second) / 86400, 8)


def _row(
    session_id: str,
    *,
    shift_date: str = "2026-12-02",
    shift_id: str = "S1",
    shift_name: str = "",
    start: str = "2026-12-02T07:00:00+07:00",
    end: str = "2026-12-02T07:05:00+07:00",
    verdict: str = "DONE",
    source: str = "AUTO",
    cleaned: str = "DONE",
    labeled: str = "DONE",
    note: str = "",
    duration_s: Any = 300.0,
    profile: str = "roll_sop_v1",
    final: Dict[str, Any] | None = None,
    session_uid: str | None = None,
    **extra: Any,
) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "session_uid": session_uid or f"uid-{session_id}",
        "session_id": session_id,
        "shift_date": shift_date,
        "shift_id": shift_id,
        "shift_name": shift_name,
        "start_time_iso": start,
        "end_time_iso": end,
        "duration_s": duration_s,
        "operator_verdict": verdict,
        "review_source": source,
        "review_note": note,
        "sop": {
            "profile": profile,
            "final": {"cleaned": cleaned, "labeled": labeled}
            if final is None
            else final,
        },
    }
    row.update(extra)
    return row


def _build(
    rows: List[Dict[str, Any]] | None = None,
    *,
    date_from: str | None = "2026-12-01",
    date_to: str | None = "2026-12-02",
    camera: str = "RW3",
):
    return build_sop_workbook(
        rows=[] if rows is None else rows,
        applied_date_from=date_from,
        applied_date_to=date_to,
        generated_at=datetime(2026, 12, 10, 14, 5, tzinfo=WIB),
        camera=camera,
    )


def _template_rows() -> List[Dict[str, Any]]:
    """Two dates reproducing the plan template-reference rows for 2 Dec.

    1 Dec occupies rows 7-17 (block heights 4, 4, 2 plus subtotal), so
    2 Dec starts at row 18: shift 1 (p=1) row 18, shift 2 (p=4) rows
    19-22, shift 3 (p=0) row 23, subtotal 24, TOTAL PERIODE 25.
    """
    rows: List[Dict[str, Any]] = []
    counter = [100]

    def next_id() -> str:
        counter[0] += 1
        return f"{counter[0]:06d}"

    def add(
        *,
        day: str,
        shift: str,
        start: str,
        end: str,
        verdict: str,
        source: str,
        cleaned: str,
        labeled: str,
        duration: float = 600.0,
        note: str = "",
    ) -> None:
        rows.append(
            _row(
                next_id(),
                shift_date=day,
                shift_id=shift,
                start=start,
                end=end,
                verdict=verdict,
                source=source,
                cleaned=cleaned,
                labeled=labeled,
                duration_s=duration,
                note=note,
            )
        )

    def add_perlu(day: str, shift: str, times: List[Tuple[str, int, int]]) -> None:
        for start_day, hour, minute in times:
            add(
                day=day,
                shift=shift,
                start=_at(start_day, hour, minute),
                end=_at(start_day, hour, minute + 10),
                verdict="NEEDS_REVIEW",
                source="PENDING",
                cleaned="UNKNOWN",
                labeled="UNKNOWN",
                duration=540.0,
            )

    # 2026-12-01, shift 1: E=1, F=1 (G=1, H=0), p=4, added latest first.
    add(
        day="2026-12-01",
        shift="S1",
        start=_at("2026-12-01", 7, 0),
        end=_at("2026-12-01", 7, 10),
        verdict="DONE",
        source="AUTO",
        cleaned="DONE",
        labeled="DONE",
    )
    add(
        day="2026-12-01",
        shift="S1",
        start=_at("2026-12-01", 8, 0),
        end=_at("2026-12-01", 8, 12),
        verdict="NOT_DONE",
        source="MANUAL",
        cleaned="NOT_DONE",
        labeled="DONE",
        note="cleaning tidak sesuai",
    )
    add_perlu(
        "2026-12-01",
        "S1",
        [
            ("2026-12-01", 10, 30),
            ("2026-12-01", 10, 0),
            ("2026-12-01", 9, 30),
            ("2026-12-01", 9, 0),
        ],
    )

    # 2026-12-01, shift 2: E=2, F=0, p=4.
    add(
        day="2026-12-01",
        shift="S2",
        start=_at("2026-12-01", 16, 0),
        end=_at("2026-12-01", 16, 10),
        verdict="DONE",
        source="MANUAL",
        cleaned="DONE",
        labeled="DONE",
    )
    add(
        day="2026-12-01",
        shift="S2",
        start=_at("2026-12-01", 17, 0),
        end=_at("2026-12-01", 17, 10),
        verdict="DONE",
        source="MANUAL",
        cleaned="DONE",
        labeled="DONE",
    )
    add_perlu(
        "2026-12-01",
        "S2",
        [
            ("2026-12-01", 18, 0),
            ("2026-12-01", 18, 30),
            ("2026-12-01", 19, 0),
            ("2026-12-01", 19, 30),
        ],
    )

    # 2026-12-01, shift 3: E=0, F=2 (G=1, H=2), p=2.
    add(
        day="2026-12-01",
        shift="S3",
        start=_at("2026-12-01", 23, 45),
        end=_at("2026-12-01", 23, 55),
        verdict="NOT_DONE",
        source="MANUAL",
        cleaned="DONE",
        labeled="NOT_DONE",
    )
    add(
        day="2026-12-01",
        shift="S3",
        start=_at("2026-12-02", 1, 0),
        end=_at("2026-12-02", 1, 10),
        verdict="NOT_DONE",
        source="MANUAL",
        cleaned="NOT_DONE",
        labeled="NOT_DONE",
    )
    add_perlu(
        "2026-12-01",
        "S3",
        [("2026-12-02", 2, 0), ("2026-12-02", 3, 0)],
    )

    # 2026-12-02, shift 1: E=2, F=1 (G=1, H=0), p=1.
    add(
        day="2026-12-02",
        shift="S1",
        start=_at("2026-12-02", 7, 0),
        end=_at("2026-12-02", 7, 10),
        verdict="DONE",
        source="AUTO",
        cleaned="DONE",
        labeled="DONE",
    )
    add(
        day="2026-12-02",
        shift="S1",
        start=_at("2026-12-02", 8, 0),
        end=_at("2026-12-02", 8, 10),
        verdict="DONE",
        source="AUTO",
        cleaned="DONE",
        labeled="DONE",
    )
    add(
        day="2026-12-02",
        shift="S1",
        start=_at("2026-12-02", 9, 0),
        end=_at("2026-12-02", 9, 10),
        verdict="NOT_DONE",
        source="MANUAL",
        cleaned="NOT_DONE",
        labeled="DONE",
    )
    add_perlu("2026-12-02", "S1", [("2026-12-02", 7, 15)])

    # 2026-12-02, shift 2: p=4 only, so E+F == 0.
    add_perlu(
        "2026-12-02",
        "S2",
        [
            ("2026-12-02", 14, 0),
            ("2026-12-02", 14, 20),
            ("2026-12-02", 14, 40),
            ("2026-12-02", 15, 0),
        ],
    )

    # 2026-12-02, shift 3: E=1, F=1 (G=0, H=1), p=0.
    add(
        day="2026-12-02",
        shift="S3",
        start=_at("2026-12-02", 23, 35),
        end=_at("2026-12-02", 23, 45),
        verdict="DONE",
        source="MANUAL",
        cleaned="DONE",
        labeled="DONE",
    )
    add(
        day="2026-12-02",
        shift="S3",
        start=_at("2026-12-03", 0, 10),
        end=_at("2026-12-03", 0, 20),
        verdict="NOT_DONE",
        source="MANUAL",
        cleaned="DONE",
        labeled="NOT_DONE",
    )

    return rows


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
                else:
                    try:
                        if "." in text or "E" in text.upper():
                            value = float(text)
                        else:
                            value = int(text)
                    except ValueError:
                        value = text
            cells[ref] = (value, style, formula_node.text if formula_node is not None else None)
        return root, cells

    def names(self) -> List[str]:
        root = ET.fromstring(self.archive.read("xl/workbook.xml"))
        return [node.get("name") for node in root.iter(f"{{{_NS['m']}}}sheet")]


def _merges(root: ET.Element) -> set:
    return {node.get("ref") for node in root.iter(f"{{{_NS['m']}}}mergeCell")}


def _widths(root: ET.Element) -> Dict[int, float]:
    result: Dict[int, float] = {}
    cols = root.find("m:cols", _NS)
    if cols is not None:
        for col in cols.findall("m:col", _NS):
            result[int(col.get("min"))] = float(col.get("width"))
    return result


def _detail_by_session(cells: Dict[str, Tuple[Any, int, str | None]]) -> Dict[str, Dict[str, Tuple[Any, int, str | None]]]:
    by_session: Dict[str, Dict[str, Tuple[Any, int, str | None]]] = {}
    row_number = 6
    while f"C{row_number}" in cells:
        session = cells[f"C{row_number}"][0]
        by_session[str(session)] = {
            col: cells.get(f"{col}{row_number}", (None, 0, None))
            for col in "BCDEFGHIJKLM"
        }
        row_number += 1
    return by_session


def test_sheet_names_titles_headers_merges_freeze_and_widths() -> None:
    book = _Book(_build(_template_rows()).content)
    assert book.names() == ["Ringkasan SOP", "Detail Roll"]

    summary, cells = book.sheet(1)
    assert cells["B1"] == ("Ringkasan Kepatuhan SOP Roll Wrapping", 1, None)
    assert cells["B2"][0] == (
        "Periode (tanggal shift): 01 Dec 2026 \u2013 02 Dec 2026    |    Kamera: RW3"
    )
    assert cells["B2"][1] == 2
    assert cells["B3"] == ("Dibuat: 10 Dec 2026 14:05", 2, None)

    detail, detail_cells = book.sheet(2)
    assert detail_cells["B1"] == ("Detail Semua Roll", 1, None)
    assert detail_cells["B2"][0] == cells["B2"][0]
    assert detail_cells["B3"][0] == "Dibuat: 10 Dec 2026 14:05"

    headers = {
        "B5": "Tanggal Shift",
        "C5": "Shift",
        "D5": "Total Roll",
        "E5": "Sesuai SOP",
        "F5": "Tidak Sesuai SOP",
        "I5": "% Sesuai SOP",
        "J5": "Perlu ditinjau",
        "K5": "Verifikasi Perlu ditinjau",
    }
    for ref, label in headers.items():
        assert cells[ref] == (label, 3, None), ref
    assert cells["G5"] == (None, 3, None)
    assert cells["H5"] == (None, 3, None)
    assert cells["L5"] == (None, 3, None)
    for ref in ("B6", "C6", "D6", "E6", "I6", "J6"):
        assert cells[ref] == (None, 3, None), ref
    assert cells["F6"] == ("Total", 17, None)
    assert cells["G6"] == ("Cleaning", 17, None)
    assert cells["H6"] == ("Labeling", 17, None)
    assert cells["K6"] == ("Time", 17, None)
    assert cells["L6"] == ("Hasil Verifikasi", 17, None)

    merges = _merges(summary)
    assert {
        "B5:B6",
        "C5:C6",
        "D5:D6",
        "E5:E6",
        "I5:I6",
        "J5:J6",
        "F5:H5",
        "K5:L5",
        "B7:B17",
        "B18:B24",
        "B25:C25",
    } <= merges

    summary_view = summary.find("m:sheetViews/m:sheetView", _NS)
    assert summary_view.get("showGridLines") == "0"
    assert summary.find("m:sheetViews/m:sheetView/m:pane", _NS).get("ySplit") == "6"
    assert summary.find("m:pageSetup", _NS).get("orientation") == "landscape"
    detail_pane = detail.find("m:sheetViews/m:sheetView/m:pane", _NS)
    assert detail_pane.get("ySplit") == "5"
    assert detail.find("m:pageSetup", _NS).get("orientation") == "landscape"

    assert _widths(summary) == {
        1: 2.5,
        2: 14,
        3: 8,
        4: 11,
        5: 11,
        6: 9,
        7: 10,
        8: 10,
        9: 11,
        10: 11,
        11: 10,
        12: 18,
    }
    assert _widths(detail) == {
        1: 2.5,
        2: 6,
        3: 10,
        4: 14,
        5: 7,
        6: 11,
        7: 11,
        8: 10,
        9: 10,
        10: 10,
        11: 17,
        12: 15,
        13: 40,
    }

    detail_headers = {
        "B5": "No",
        "C5": "Session",
        "D5": "Shift date",
        "E5": "Shift",
        "F5": "Start",
        "G5": "End",
        "H5": "Durasi (detik)",
        "I5": "Cleaning",
        "J5": "Labeling",
        "K5": "Hasil akhir",
        "L5": "Diputuskan oleh",
        "M5": "Catatan",
    }
    for ref, label in detail_headers.items():
        assert detail_cells[ref] == (label, 3, None), ref


def test_outcome_table_decided_by_and_exclusions() -> None:
    day = "2026-12-03"

    def at(hour: int, minute: int = 0) -> str:
        return _at(day, hour, minute)

    rows = [
        _row("100001", shift_date=day, start=at(7, 0), end=at(7, 5), verdict="DONE", source="AUTO"),
        _row("100002", shift_date=day, start=at(7, 10), end=at(7, 15), verdict="DONE", source="MANUAL"),
        _row("100003", shift_date=day, start=at(7, 20), end=at(7, 25), verdict="DONE", source="PENDING"),
        _row(
            "100004",
            shift_date=day,
            start=at(7, 30),
            end=at(7, 35),
            verdict="NOT_DONE",
            source="MANUAL",
            cleaned="NOT_DONE",
            labeled="DONE",
        ),
        _row(
            "100005",
            shift_date=day,
            start=at(7, 40),
            end=at(7, 45),
            verdict="NOT_DONE",
            source="AUTO",
            cleaned="DONE",
            labeled="NOT_DONE",
        ),
        _row("100006", shift_date=day, start=at(7, 50), end=at(7, 55), verdict="NEEDS_REVIEW", source="AUTO"),
        _row("100007", shift_date=day, start=at(8, 0), end=at(8, 5), verdict="NEEDS_REVIEW", source="MANUAL"),
        _row("100008", shift_date=day, start=at(8, 10), end=at(8, 15), verdict="NEEDS_REVIEW", source="PENDING"),
        _row("100009", shift_date=day, start=at(8, 20), end=at(8, 25), verdict="DONE", source=""),
        _row(
            "100010",
            shift_date=day,
            start=at(8, 30),
            end=at(8, 35),
            verdict="NEEDS_REVIEW",
            source="MANUAL",
            cleaned="NOT_DONE",
            labeled="NOT_DONE",
            machine_sop="NOT_DONE",
        ),
        # Excluded rows.
        _row("200001", shift_date=day, start=at(9, 0), end=at(9, 5), verdict="OUT_OF_SCOPE", source="MANUAL"),
        _row("200002", shift_date=day, start=at(9, 10), end=at(9, 15), verdict="OUT_OF_SCOPE", source="AUTO"),
        _row("200003", shift_date=day, start=at(9, 20), end=at(9, 25), verdict="DONE", source="AUTO", profile="operator_v0"),
        _row("200004", shift_date=day, start=at(9, 30), end=at(9, 35), verdict="DONE", source="AUTO", profile=""),
        _row("200005", shift_date=day, shift_id="", start=at(9, 40), end=at(9, 45), verdict="DONE", source="AUTO"),
        _row("200006", shift_date="", start=at(9, 50), end=at(9, 55), verdict="DONE", source="AUTO"),
        _row("200007", shift_date="not-a-date", start=at(10, 0), end=at(10, 5), verdict="DONE", source="AUTO"),
    ]

    book = _Book(_build(rows, date_from=day, date_to=day).content)
    _detail, detail_cells = book.sheet(2)
    by_session = _detail_by_session(detail_cells)

    expected = {
        "100001": ("Sesuai SOP", 13, "Otomatis", "Ya", "Ya"),
        "100002": ("Sesuai SOP", 13, "Reviewer", "Ya", "Ya"),
        "100003": ("Sesuai SOP", 13, "-", "Ya", "Ya"),
        "100004": ("Tidak Sesuai SOP", 14, "Reviewer", "Tidak", "Ya"),
        "100005": ("Tidak Sesuai SOP", 14, "Otomatis", "Ya", "Tidak"),
        "100006": ("Perlu ditinjau", 15, "-", "Ya", "Ya"),
        "100007": ("Perlu ditinjau", 15, "-", "Ya", "Ya"),
        "100008": ("Perlu ditinjau", 15, "-", "Ya", "Ya"),
        "100009": ("Sesuai SOP", 13, "-", "Ya", "Ya"),
        # A machine NOT_DONE with verdict NEEDS_REVIEW is Perlu ditinjau.
        "100010": ("Perlu ditinjau", 15, "-", "Tidak", "Tidak"),
    }
    assert set(by_session) == set(expected)
    for session, (label, style, decided_by, cleaning, labeling) in expected.items():
        entry = by_session[session]
        assert entry["K"] == (label, style, None), session
        assert entry["L"] == (decided_by, 4, None), session
        assert entry["I"][0] == cleaning, session
        assert entry["J"][0] == labeling, session

    for excluded in ("200001", "200002", "200003", "200004", "200005", "200006", "200007"):
        assert excluded not in by_session

    _summary, summary_cells = book.sheet(1)
    # All included rows are shift 1 on one date: rows 7-10 (p=4), shift 2
    # row 11, shift 3 row 12, subtotal 13, TOTAL PERIODE 14. The machine
    # NOT_DONE / NEEDS_REVIEW row counts as Perlu, never as Tidak Sesuai.
    assert summary_cells["D14"][0] == 10
    assert summary_cells["E14"][0] == 4
    assert summary_cells["F14"][0] == 2
    assert summary_cells["J14"][0] == 4


def test_template_block_heights_merges_and_perlu_lists() -> None:
    book = _Book(_build(_template_rows()).content)
    summary, cells = book.sheet(1)
    merges = _merges(summary)

    assert cells["B7"][0] == excel_date_serial(datetime(2026, 12, 1).date())
    assert cells["B18"][0] == excel_date_serial(datetime(2026, 12, 2).date())
    assert cells["B8"] == (None, 6, None)
    assert cells["B19"] == (None, 6, None)

    # 2 Dec, shift 1, p=1: a single row at 18 with no C..J merge.
    assert cells["C18"] == (1, 4, None)
    assert not any(merge.startswith("C18:") for merge in merges)
    assert cells["K18"] == (_frac(7, 15), 7, None)
    assert cells["L18"] == (None, 15, None)

    # 2 Dec, shift 2, p=4: rows 19-22, C..J merged, values only in row 19.
    for column in ("C", "D", "E", "F", "G", "H", "I", "J"):
        assert f"{column}19:{column}22" in merges, column
    assert cells["C19"] == (2, 4, None)
    assert cells["J19"] == (4, 4, None)
    for ref in ("C20", "D21", "E22", "F20", "G21", "H22", "J20"):
        assert cells[ref] == (None, 4, None), ref
    assert cells["I20"] == (None, 8, None)
    assert cells["I22"] == (None, 8, None)
    assert [cells[f"K{r}"][0] for r in (19, 20, 21, 22)] == [
        _frac(14, 0),
        _frac(14, 20),
        _frac(14, 40),
        _frac(15, 0),
    ]
    for r in (19, 20, 21, 22):
        assert cells[f"K{r}"][1] == 7
        assert cells[f"L{r}"] == (None, 15, None)

    # 2 Dec, shift 3, p=0: row 23, K blank style 7, L blank style 4.
    assert cells["C23"] == (3, 4, None)
    assert cells["K23"] == (None, 7, None)
    assert cells["L23"] == (None, 4, None)

    # 1 Dec, shift 1, p=4 was supplied latest-first; K/L come out sorted.
    assert [cells[f"K{r}"][0] for r in (7, 8, 9, 10)] == [
        _frac(9, 0),
        _frac(9, 30),
        _frac(10, 0),
        _frac(10, 30),
    ]
    for column in ("C", "D", "E", "F", "G", "H", "I", "J"):
        assert f"{column}7:{column}10" in merges, column

    assert cells["C17"][0] == "Subtotal"
    assert cells["C24"][0] == "Subtotal"
    assert cells["B25"][0] == "TOTAL PERIODE"


def test_subtotal_total_formulas_and_percent_cache() -> None:
    book = _Book(_build(_template_rows()).content)
    _summary, cells = book.sheet(1)

    assert cells["D7"] == (6, 4, "E7+F7+J7")
    assert cells["I7"] == (0.5, 8, 'IFERROR(E7/(E7+F7),"-")')
    assert cells["D19"] == (4, 4, "E19+F19+J19")
    assert cells["I19"] == ("-", 8, 'IFERROR(E19/(E19+F19),"-")')

    assert cells["C17"] == ("Subtotal", 9, None)
    assert cells["D17"] == (16, 9, "SUM(D7:D16)")
    assert cells["E17"] == (3, 9, "SUM(E7:E16)")
    assert cells["F17"] == (3, 9, "SUM(F7:F16)")
    assert cells["G17"] == (2, 9, "SUM(G7:G16)")
    assert cells["H17"] == (2, 9, "SUM(H7:H16)")
    assert cells["J17"] == (10, 9, "SUM(J7:J16)")
    assert cells["I17"] == (0.5, 10, 'IFERROR(E17/(E17+F17),"-")')
    assert cells["K17"] == (None, 9, None)
    assert cells["L17"] == (None, 9, None)

    assert cells["D24"] == (10, 9, "SUM(D18:D23)")
    assert cells["E24"] == (3, 9, "SUM(E18:E23)")
    assert cells["F24"] == (2, 9, "SUM(F18:F23)")
    assert cells["G24"] == (1, 9, "SUM(G18:G23)")
    assert cells["H24"] == (1, 9, "SUM(H18:H23)")
    assert cells["J24"] == (5, 9, "SUM(J18:J23)")
    assert cells["I24"] == (0.6, 10, 'IFERROR(E24/(E24+F24),"-")')

    assert cells["B25"] == ("TOTAL PERIODE", 11, None)
    assert cells["C25"] == (None, 11, None)
    assert cells["D25"] == (26, 11, 'SUMIF(C7:C24,"Subtotal",D7:D24)')
    assert cells["E25"] == (6, 11, 'SUMIF(C7:C24,"Subtotal",E7:E24)')
    assert cells["F25"] == (5, 11, 'SUMIF(C7:C24,"Subtotal",F7:F24)')
    assert cells["G25"] == (3, 11, 'SUMIF(C7:C24,"Subtotal",G7:G24)')
    assert cells["H25"] == (3, 11, 'SUMIF(C7:C24,"Subtotal",H7:H24)')
    assert cells["J25"] == (15, 11, 'SUMIF(C7:C24,"Subtotal",J7:J24)')
    assert cells["I25"] == (6 / 11, 12, 'IFERROR(E25/(E25+F25),"-")')
    assert cells["K25"] == (None, 11, None)
    assert cells["L25"] == (None, 11, None)

    # A date whose E+F is zero at shift, subtotal and total level.
    only_perlu = [
        _row(
            "300001",
            shift_date="2026-12-04",
            shift_id="S1",
            start=_at("2026-12-04", 8, 0),
            end=_at("2026-12-04", 8, 5),
            verdict="NEEDS_REVIEW",
            source="PENDING",
            cleaned="UNKNOWN",
            labeled="UNKNOWN",
        )
    ]
    small = _Book(_build(only_perlu, date_from="2026-12-04", date_to="2026-12-04").content)
    _small_summary, small_cells = small.sheet(1)
    assert small_cells["I7"] == ("-", 8, 'IFERROR(E7/(E7+F7),"-")')
    assert small_cells["I8"] == ("-", 8, 'IFERROR(E8/(E8+F8),"-")')
    assert small_cells["I10"] == ("-", 10, 'IFERROR(E10/(E10+F10),"-")')
    assert small_cells["I11"] == ("-", 12, 'IFERROR(E11/(E11+F11),"-")')
    assert small_cells["D11"][0] == 1
    assert small_cells["E11"][0] == 0
    assert small_cells["F11"][0] == 0
    assert small_cells["J11"][0] == 1


def test_detail_sorting_text_session_and_step_mapping() -> None:
    rows = [
        _row(
            "032181",
            shift_date="2026-12-02",
            shift_id="S1",
            start=_at("2026-12-02", 9, 0),
            end=_at("2026-12-02", 9, 10),
            verdict="DONE",
            source="AUTO",
            cleaned="DONE",
            labeled="DONE",
            duration_s=612.4,
        ),
        _row(
            "111111",
            shift_date="2026-12-01",
            shift_id="S3",
            start=_at("2026-12-01", 23, 50),
            end=_at("2026-12-02", 0, 0),
            verdict="NEEDS_REVIEW",
            source="PENDING",
            cleaned="NOT_DONE",
            labeled="UNKNOWN",
            duration_s=600.0,
        ),
        _row(
            "222222",
            shift_date="2026-12-01",
            shift_id="S1",
            start=_at("2026-12-01", 8, 0),
            end=_at("2026-12-01", 8, 2),
            verdict="NOT_DONE",
            source="MANUAL",
            cleaned="DONE",
            labeled="NOT_DONE",
            duration_s=100.6,
        ),
        _row(
            "333333",
            shift_date="2026-12-01",
            shift_id="S1",
            start=_at("2026-12-01", 7, 0),
            end=_at("2026-12-01", 7, 5),
            verdict="DONE",
            source="MANUAL",
            cleaned="UNKNOWN",
            labeled="DONE",
            duration_s=300.0,
            note="sudah dicek",
        ),
        _row(
            "",
            shift_date="2026-12-01",
            shift_id="S1",
            start=_at("2026-12-01", 7, 30),
            end=_at("2026-12-01", 7, 35),
            verdict="DONE",
            source="AUTO",
            cleaned="DONE",
            labeled="DONE",
            duration_s=300.0,
            session_uid="uid-fallback-9",
        ),
    ]

    book = _Book(_build(rows).content)
    sheet, cells = book.sheet(2)

    assert [cells[f"C{r}"][0] for r in range(6, 11)] == [
        "333333",
        "uid-fallback-9",
        "222222",
        "111111",
        "032181",
    ]
    assert [cells[f"B{r}"][0] for r in range(6, 11)] == [1, 2, 3, 4, 5]

    # Leading zeros survive because the session cell is a shared string.
    assert cells["C10"] == ("032181", 4, None)
    assert isinstance(cells["C10"][0], str)
    session_cell = sheet.find("m:sheetData/m:row[@r='10']/m:c[@r='C10']", _NS)
    assert session_cell.get("t") == "s"

    assert cells["D6"][0] == excel_date_serial(datetime(2026, 12, 1).date())
    assert cells["D10"][0] == excel_date_serial(datetime(2026, 12, 2).date())
    assert cells["E9"] == (3, 4, None)
    assert cells["F6"] == (_frac(7, 0), 7, None)
    assert cells["G6"] == (_frac(7, 5), 7, None)
    assert cells["H10"] == (612, 4, None)
    assert cells["H8"] == (101, 4, None)

    assert cells["I6"][0] == "-"
    assert cells["J6"][0] == "Ya"
    assert cells["M6"] == ("sudah dicek", 18, None)
    assert cells["I7"][0] == "Ya"
    assert cells["J7"][0] == "Ya"
    assert cells["I8"][0] == "Ya"
    assert cells["J8"][0] == "Tidak"
    assert cells["I9"][0] == "Tidak"
    assert cells["J9"][0] == "-"
    assert cells["I10"][0] == "Ya"
    assert cells["J10"][0] == "Ya"

    assert sheet.find("m:autoFilter", _NS).get("ref") == "B5:M10"
    assert sheet.find("m:dimension", _NS).get("ref") == "B1:M10"


def test_filename_and_zero_rows() -> None:
    wb = _build(_template_rows())
    assert wb.filename == "Laporan_SOP_RW3_2026-12-01_sd_2026-12-02.xlsx"

    rw1 = _build(_template_rows(), camera="RW1")
    assert rw1.filename == "Laporan_SOP_RW1_2026-12-01_sd_2026-12-02.xlsx"
    _rw1_book = _Book(rw1.content)
    _rw1_summary, rw1_cells = _rw1_book.sheet(1)
    assert rw1_cells["B2"][0].endswith("Kamera: RW1")

    single_day = [
        _row(
            "400001",
            shift_date="2026-12-02",
            start=_at("2026-12-02", 8, 0),
            end=_at("2026-12-02", 8, 5),
        )
    ]
    observed = _build(single_day, date_from=None, date_to=None)
    assert observed.filename == "Laporan_SOP_RW3_2026-12-02_sd_2026-12-02.xlsx"
    observed_book = _Book(observed.content)
    _observed_summary, observed_cells = observed_book.sheet(1)
    assert observed_cells["B2"][0] == (
        "Periode (tanggal shift): 02 Dec 2026 \u2013 02 Dec 2026    |    Kamera: RW3"
    )

    empty = _build([], date_from=None, date_to=None)
    assert empty.filename == "Laporan_SOP_RW3_ALL_sd_ALL.xlsx"
    book = _Book(empty.content)
    summary, cells = book.sheet(1)
    assert cells["B7"] == ("TOTAL PERIODE", 11, None)
    assert cells["C7"] == (None, 11, None)
    for column in ("D", "E", "F", "G", "H", "J"):
        assert cells[f"{column}7"] == (0, 11, None), column
    assert cells["I7"] == ("-", 12, 'IFERROR(E7/(E7+F7),"-")')
    assert cells["K7"] == (None, 11, None)
    assert cells["L7"] == (None, 11, None)
    assert "B7:C7" in _merges(summary)

    _detail, detail_cells = book.sheet(2)
    assert detail_cells["B5"][0] == "No"
    assert "B6" not in detail_cells
    assert book.sheet(2)[0].find("m:autoFilter", _NS).get("ref") == "B5:M5"

    empty_applied = _build([], date_from="2026-12-01", date_to="2026-12-02")
    assert empty_applied.filename == "Laporan_SOP_RW3_2026-12-01_sd_2026-12-02.xlsx"


def test_sop_report_source_guard() -> None:
    source_path = (
        Path(__file__).resolve().parent.parent
        / "Action_Detection_SOP"
        / "web_mvp"
        / "sop_report.py"
    )
    text = source_path.read_text(encoding="utf-8")
    assert "machine_sop" not in text
    assert "roll_scope" not in text
    assert "settings" not in text
