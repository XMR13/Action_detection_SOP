"""Helmet-alert Excel report matching ``Laporan_Helm_RW3_*.xlsx`` (v3).

The workbook layout, styles, merges and formulas are copied from the
user-approved template. Rows arrive already filtered and sorted by
``web_mvp.app``; this module only maps them, aggregates per shift and writes
the two sheets.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from ..shifts import WIB, as_wib, parse_iso_datetime
from ..xlsx_writer import Cell, Sheet, write_xlsx

MAX_HELMET_XLSX_ALERTS = 100_000

# Style ids refer to the cellXfs order in STYLES_XML below.
STYLE_TITLE = 1
STYLE_CAPTION = 2
STYLE_HEADER = 3
STYLE_CELL = 4
STYLE_DATE = 5
STYLE_TIME = 6
STYLE_SUBTOTAL = 7
STYLE_TOTAL_VALUE = 8
STYLE_OK = 9
STYLE_VIOLATION = 10
STYLE_PENDING = 11
STYLE_GROUP_HEADER = 12
STYLE_NOTE = 13
STYLE_SUMMARY_HEADER = 14
STYLE_SUMMARY_DATE = 15
STYLE_TOTAL_LABEL = 16

_STATUS_LABEL = {
    "CONFIRMED": "Pelanggaran",
    "DISMISSED": "Bukan Pelanggaran",
}
_STATUS_STYLE = {
    "CONFIRMED": STYLE_VIOLATION,
    "DISMISSED": STYLE_OK,
}
_PENDING_LABEL = "Belum Ditinjau"

_MONTHS = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)
_SHIFT_NUMBERS = {"S1": 1, "S2": 2, "S3": 3, "1": 1, "2": 2, "3": 3}
_HEX12 = re.compile(r"([0-9a-fA-F]{12})$")
_CAMERA_RW = re.compile(r"\bRW-?(\d+)\b", re.IGNORECASE)

STYLES_XML = r"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
<numFmts count="1"><numFmt numFmtId="164" formatCode="dd\ mmm\ yyyy"/></numFmts>
<fonts count="5">
<font><sz val="11"/><name val="Calibri"/></font>
<font><b/><sz val="14"/><color rgb="FF1F4E78"/><name val="Calibri"/></font>
<font><i/><sz val="10"/><color rgb="FF595959"/><name val="Calibri"/></font>
<font><b/><sz val="11"/><color rgb="FFFFFFFF"/><name val="Calibri"/></font>
<font><b/><sz val="11"/><name val="Calibri"/></font>
</fonts>
<fills count="9">
<fill><patternFill patternType="none"/></fill>
<fill><patternFill patternType="gray125"/></fill>
<fill><patternFill patternType="solid"><fgColor rgb="FF1F4E78"/><bgColor indexed="64"/></patternFill></fill>
<fill><patternFill patternType="solid"><fgColor rgb="FFF2F2F2"/><bgColor indexed="64"/></patternFill></fill>
<fill><patternFill patternType="solid"><fgColor rgb="FFDDEBF7"/><bgColor indexed="64"/></patternFill></fill>
<fill><patternFill patternType="solid"><fgColor rgb="FFC6EFCE"/><bgColor indexed="64"/></patternFill></fill>
<fill><patternFill patternType="solid"><fgColor rgb="FFFFC7CE"/><bgColor indexed="64"/></patternFill></fill>
<fill><patternFill patternType="solid"><fgColor rgb="FFFFEB9C"/><bgColor indexed="64"/></patternFill></fill>
<fill><patternFill patternType="solid"><fgColor rgb="FF2E75B6"/><bgColor indexed="64"/></patternFill></fill>
</fills>
<borders count="2">
<border><left/><right/><top/><bottom/><diagonal/></border>
<border><left style="thin"><color rgb="FFA6A6A6"/></left><right style="thin"><color rgb="FFA6A6A6"/></right><top style="thin"><color rgb="FFA6A6A6"/></top><bottom style="thin"><color rgb="FFA6A6A6"/></bottom><diagonal/></border>
</borders>
<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
<cellXfs count="17">
<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>
<xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/>
<xf numFmtId="0" fontId="2" fillId="0" borderId="0" xfId="0" applyFont="1"/>
<xf numFmtId="0" fontId="3" fillId="2" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center" wrapText="1"/></xf>
<xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>
<xf numFmtId="164" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>
<xf numFmtId="21" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>
<xf numFmtId="0" fontId="4" fillId="3" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>
<xf numFmtId="0" fontId="4" fillId="4" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>
<xf numFmtId="0" fontId="0" fillId="5" borderId="1" xfId="0" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>
<xf numFmtId="0" fontId="0" fillId="6" borderId="1" xfId="0" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>
<xf numFmtId="0" fontId="0" fillId="7" borderId="1" xfId="0" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>
<xf numFmtId="0" fontId="3" fillId="8" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center" wrapText="1"/></xf>
<xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyBorder="1" applyAlignment="1"><alignment horizontal="left" vertical="center" wrapText="1"/></xf>
<xf numFmtId="0" fontId="3" fillId="2" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center" wrapText="1"/></xf>
<xf numFmtId="164" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>
<xf numFmtId="0" fontId="4" fillId="4" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>
</cellXfs>
<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>
<dxfs count="0"/>
<tableStyles count="0" defaultTableStyle="TableStyleMedium2" defaultPivotStyle="PivotStyleLight16"/>
</styleSheet>"""


@dataclass(frozen=True)
class HelmetWorkbook:
    content: bytes
    filename: str


@dataclass(frozen=True)
class _AlertRow:
    alert_uid: str
    shift_date: date
    shift_number: int
    alias: str
    start_fraction: Optional[float]
    end_fraction: Optional[float]
    duration_s: Optional[int]
    status: str
    note: str
    session_label: str


def hlm_alias(alert_uid: str) -> str:
    """Return the report-facing ``HLM-`` alias for an alert UID."""
    raw = str(alert_uid or "").strip()
    if raw.upper().startswith("HLM-"):
        return raw
    tail = _HEX12.search(raw)
    if tail is not None:
        return "HLM-" + tail.group(1)[:8].upper()
    return "HLM-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8].upper()


def _parse_shift_date(row: Mapping[str, Any]) -> Optional[date]:
    raw = str(row.get("shift_date") or row.get("date") or "").strip()
    if not raw:
        return None
    try:
        return date.fromisoformat(raw[:10])
    except ValueError:
        return None


def _parse_shift_number(row: Mapping[str, Any]) -> Optional[int]:
    raw = str(row.get("shift_id") or "").strip().upper().replace(" ", "")
    if raw in _SHIFT_NUMBERS:
        return _SHIFT_NUMBERS[raw]
    name = str(row.get("shift_name") or "").strip().upper().replace(" ", "")
    if name.startswith("SHIFT") and name[-1:] in {"1", "2", "3"}:
        return int(name[-1])
    return None


def _wib_time_fraction(value: Any) -> Optional[float]:
    dt = parse_iso_datetime(value)
    if dt is None:
        return None
    dt = as_wib(dt)
    seconds = dt.hour * 3600 + dt.minute * 60 + dt.second + dt.microsecond / 1_000_000
    return round(seconds / 86400, 8)


def _duration_seconds(row: Mapping[str, Any]) -> Optional[int]:
    start = parse_iso_datetime(row.get("start_time_iso"))
    end = parse_iso_datetime(row.get("end_time_iso"))
    if start is not None and end is not None:
        return max(0, int(round((end - start).total_seconds())))
    try:
        start_s = float(row.get("start_time_s") or 0.0)
        end_s = float(row.get("end_time_s") or 0.0)
    except (TypeError, ValueError):
        return None
    if end_s > start_s > 0:
        return max(0, int(round(end_s - start_s)))
    return None


def _normalize_status(value: Any) -> str:
    status = str(value or "PENDING").strip().upper()
    return status if status in {"PENDING", "CONFIRMED", "DISMISSED"} else "PENDING"


def excel_date_serial(value: date) -> int:
    """Excel 1900-system serial; 2026-12-01 -> 46357."""
    return (value - date(1899, 12, 30)).days


def _format_date(value: date) -> str:
    return f"{value.day:02d} {_MONTHS[value.month - 1]} {value.year}"


def _camera_label(labels: Iterable[str], default: str) -> str:
    found = list(dict.fromkeys(label for label in labels if label))
    if not found:
        return default
    if len(found) > 1:
        return "MULTI"
    return found[0]


def _period_text(date_from: Optional[str], date_to: Optional[str]) -> str:
    def parse(raw: Optional[str]) -> Optional[date]:
        if not raw:
            return None
        try:
            return date.fromisoformat(str(raw)[:10])
        except ValueError:
            return None

    lower = parse(date_from)
    upper = parse(date_to)
    if lower and upper:
        return f"{_format_date(lower)} – {_format_date(upper)}"
    if lower:
        return f"{_format_date(lower)} – sekarang"
    if upper:
        return f"Awal – {_format_date(upper)}"
    return "Semua tanggal"


def _filename_token(value: Optional[str]) -> str:
    if not value:
        return "ALL"
    try:
        return date.fromisoformat(str(value)[:10]).isoformat()
    except ValueError:
        return "ALL"


def build_helmet_workbook(
    *,
    rows: Sequence[Mapping[str, Any]],
    applied_date_from: Optional[str],
    applied_date_to: Optional[str],
    related_session_ids: Mapping[str, str],
    generated_at: Optional[datetime] = None,
    default_camera: str = "RW3",
) -> HelmetWorkbook:
    """Build the two-sheet helmet workbook from already filtered alert rows."""
    parsed: List[_AlertRow] = []
    camera_labels: List[str] = []
    alias_counts: Dict[str, int] = {}

    for row in rows:
        shift_date = _parse_shift_date(row)
        shift_number = _parse_shift_number(row)
        if shift_date is None or shift_number is None:
            # Strict layout: a row without a shift date/shift cannot sit in the
            # fixed 3-shift summary, so it is excluded from both sheets.
            continue

        alert_uid = str(row.get("alert_uid") or "").strip()
        base_alias = hlm_alias(alert_uid)
        count = alias_counts.get(base_alias, 0) + 1
        alias_counts[base_alias] = count
        alias = base_alias if count == 1 else f"{base_alias}-{count}"

        session_uid = str(row.get("related_session_uid") or "").strip()
        session_label = related_session_ids.get(session_uid, session_uid) if session_uid else "-"

        camera_match = _CAMERA_RW.search(str(row.get("camera_id") or ""))
        if camera_match is not None:
            camera_labels.append(f"RW{camera_match.group(1)}")

        parsed.append(
            _AlertRow(
                alert_uid=alert_uid,
                shift_date=shift_date,
                shift_number=shift_number,
                alias=alias,
                start_fraction=_wib_time_fraction(row.get("start_time_iso")),
                end_fraction=_wib_time_fraction(row.get("end_time_iso")),
                duration_s=_duration_seconds(row),
                status=_normalize_status(row.get("status") or row.get("review_status")),
                note=str(row.get("review_note") or ""),
                session_label=session_label or "-",
            )
        )

    camera = _camera_label(camera_labels, default_camera)
    date_from = applied_date_from
    date_to = applied_date_to
    if parsed:
        observed = sorted({item.shift_date for item in parsed})
        if not date_from:
            date_from = observed[0].isoformat()
        if not date_to:
            date_to = observed[-1].isoformat()

    generated = generated_at or datetime.now(WIB)
    if generated.tzinfo is None:
        generated = generated.replace(tzinfo=WIB)
    generated = generated.astimezone(WIB)

    summary = _summary_sheet(
        parsed=parsed,
        camera=camera,
        date_from=date_from,
        date_to=date_to,
        generated=generated,
    )
    detail = _detail_sheet(
        parsed=parsed,
        camera=camera,
        date_from=date_from,
        date_to=date_to,
        generated=generated,
    )

    content = write_xlsx(
        sheets=[summary, detail],
        styles_xml=STYLES_XML,
        creator="Action Detection SOP",
        generated_at=generated,
    )
    filename = (
        f"Laporan_Helm_{camera}_{_filename_token(date_from)}_sd_"
        f"{_filename_token(date_to)}.xlsx"
    )
    return HelmetWorkbook(content=content, filename=filename)


def _title_cells(
    *,
    title: str,
    camera: str,
    date_from: Optional[str],
    date_to: Optional[str],
    generated: datetime,
) -> Dict[str, Cell]:
    return {
        "B1": Cell(value=title, style=STYLE_TITLE),
        "B2": Cell(
            value=(
                f"Periode (tanggal shift): {_period_text(date_from, date_to)}"
                f"    |    Kamera: {camera}"
            ),
            style=STYLE_CAPTION,
        ),
        "B3": Cell(
            value=f"Dibuat: {_format_date(generated.date())} {generated.strftime('%H:%M')}",
            style=STYLE_CAPTION,
        ),
    }


def _summary_sheet(
    *,
    parsed: Sequence[_AlertRow],
    camera: str,
    date_from: Optional[str],
    date_to: Optional[str],
    generated: datetime,
) -> Sheet:
    cells: Dict[str, Cell] = _title_cells(
        title="Ringkasan Peringatan Tanpa Helm",
        camera=camera,
        date_from=date_from,
        date_to=date_to,
        generated=generated,
    )
    cells.update(
        {
            "B5": Cell(value="Tanggal Shift", style=STYLE_SUMMARY_HEADER),
            "C5": Cell(value="Shift", style=STYLE_SUMMARY_HEADER),
            "D5": Cell(value="Total Peringatan", style=STYLE_SUMMARY_HEADER),
            "E5": Cell(value="Hasil Review", style=STYLE_SUMMARY_HEADER),
            "F5": Cell(style=STYLE_SUMMARY_HEADER),
            "G5": Cell(style=STYLE_SUMMARY_HEADER),
            "B6": Cell(style=STYLE_SUMMARY_HEADER),
            "C6": Cell(style=STYLE_SUMMARY_HEADER),
            "D6": Cell(style=STYLE_SUMMARY_HEADER),
            "E6": Cell(value="Pelanggaran", style=STYLE_GROUP_HEADER),
            "F6": Cell(value="Bukan Pelanggaran", style=STYLE_GROUP_HEADER),
            "G6": Cell(value="Belum Ditinjau", style=STYLE_GROUP_HEADER),
        }
    )

    counts: Dict[date, Dict[int, Dict[str, int]]] = {}
    for item in parsed:
        per_shift = counts.setdefault(item.shift_date, {})
        bucket = per_shift.setdefault(
            item.shift_number,
            {"total": 0, "CONFIRMED": 0, "DISMISSED": 0, "PENDING": 0},
        )
        bucket[item.status] = bucket.get(item.status, 0) + 1
        bucket["total"] += 1

    merges: List[str] = ["B5:B6", "C5:C6", "D5:D6", "E5:G5"]
    for index, shift_date in enumerate(sorted(counts)):
        start = 7 + 4 * index
        cells[f"B{start}"] = Cell(value=excel_date_serial(shift_date), style=STYLE_SUMMARY_DATE)
        for offset in range(1, 4):
            cells[f"B{start + offset}"] = Cell(style=STYLE_SUMMARY_DATE)

        for shift_number in (1, 2, 3):
            row_number = start + shift_number - 1
            bucket = counts[shift_date].get(
                shift_number,
                {"total": 0, "CONFIRMED": 0, "DISMISSED": 0, "PENDING": 0},
            )
            confirmed = int(bucket.get("CONFIRMED", 0))
            dismissed = int(bucket.get("DISMISSED", 0))
            pending = int(bucket.get("PENDING", 0))
            total = confirmed + dismissed + pending
            cells[f"C{row_number}"] = Cell(value=shift_number, style=STYLE_CELL)
            cells[f"D{row_number}"] = Cell(
                formula=f"SUM(E{row_number}:G{row_number})",
                cached=total,
                style=STYLE_CELL,
            )
            cells[f"E{row_number}"] = Cell(value=confirmed, style=STYLE_CELL)
            cells[f"F{row_number}"] = Cell(value=dismissed, style=STYLE_CELL)
            cells[f"G{row_number}"] = Cell(value=pending, style=STYLE_CELL)

        subtotal_row = start + 3
        cells[f"C{subtotal_row}"] = Cell(value="Subtotal", style=STYLE_SUBTOTAL)
        column_totals = {
            "D": 0,
            "E": 0,
            "F": 0,
            "G": 0,
        }
        for shift_number in (1, 2, 3):
            bucket = counts[shift_date].get(shift_number, {})
            column_totals["E"] += int(bucket.get("CONFIRMED", 0))
            column_totals["F"] += int(bucket.get("DISMISSED", 0))
            column_totals["G"] += int(bucket.get("PENDING", 0))
        column_totals["D"] = column_totals["E"] + column_totals["F"] + column_totals["G"]
        for column in ("D", "E", "F", "G"):
            cells[f"{column}{subtotal_row}"] = Cell(
                formula=f"SUM({column}{start}:{column}{start + 2})",
                cached=column_totals[column],
                style=STYLE_SUBTOTAL,
            )
        merges.append(f"B{start}:B{start + 3}")

    total_row = 7 + 4 * len(counts)
    cells[f"B{total_row}"] = Cell(value="TOTAL PERIODE", style=STYLE_TOTAL_LABEL)
    cells[f"C{total_row}"] = Cell(style=STYLE_TOTAL_LABEL)
    merges.append(f"B{total_row}:C{total_row}")

    if counts:
        period = {"D": 0, "E": 0, "F": 0, "G": 0}
        for per_shift in counts.values():
            for bucket in per_shift.values():
                period["E"] += int(bucket.get("CONFIRMED", 0))
                period["F"] += int(bucket.get("DISMISSED", 0))
                period["G"] += int(bucket.get("PENDING", 0))
        period["D"] = period["E"] + period["F"] + period["G"]
        for column in ("D", "E", "F", "G"):
            cached = period[column]
            cells[f"{column}{total_row}"] = Cell(
                formula=(
                    f'SUMIF(C7:C{total_row - 1},"Subtotal",'
                    f"{column}7:{column}{total_row - 1})"
                ),
                cached=cached,
                style=STYLE_TOTAL_VALUE,
            )
    else:
        for column in ("D", "E", "F", "G"):
            cells[f"{column}{total_row}"] = Cell(value=0, style=STYLE_TOTAL_VALUE)

    return Sheet(
        name="Ringkasan Helm",
        cells=cells,
        merges=tuple(merges),
        widths=((1, 1, 2.42578125), (2, 2, 14), (3, 3, 10), (4, 4, 13), (5, 6, 15), (7, 7, 13)),
        row_heights={1: 21.95, 6: 30},
        freeze_rows=6,
        show_grid_lines=False,
    )


def _detail_sheet(
    *,
    parsed: Sequence[_AlertRow],
    camera: str,
    date_from: Optional[str],
    date_to: Optional[str],
    generated: datetime,
) -> Sheet:
    cells: Dict[str, Cell] = _title_cells(
        title="Detail Peringatan Tanpa Helm",
        camera=camera,
        date_from=date_from,
        date_to=date_to,
        generated=generated,
    )
    headers = {
        "B": "No",
        "C": "ID Peringatan",
        "D": "Shift date",
        "E": "Shift",
        "F": "Jam Mulai",
        "G": "Jam Selesai",
        "H": "Durasi (detik)",
        "I": "Hasil Review",
        "J": "Catatan",
        "K": "Session Terkait",
    }
    for column, label in headers.items():
        cells[f"{column}5"] = Cell(value=label, style=STYLE_HEADER)

    last_row = 5 + len(parsed)
    for index, item in enumerate(parsed, start=1):
        row_number = 5 + index
        cells[f"B{row_number}"] = Cell(value=index, style=STYLE_CELL)
        cells[f"C{row_number}"] = Cell(value=item.alias, style=STYLE_CELL)
        cells[f"D{row_number}"] = Cell(
            value=excel_date_serial(item.shift_date), style=STYLE_DATE
        )
        cells[f"E{row_number}"] = Cell(value=item.shift_number, style=STYLE_CELL)
        if item.start_fraction is not None:
            cells[f"F{row_number}"] = Cell(value=item.start_fraction, style=STYLE_TIME)
        if item.end_fraction is not None:
            cells[f"G{row_number}"] = Cell(value=item.end_fraction, style=STYLE_TIME)
        if item.duration_s is not None:
            cells[f"H{row_number}"] = Cell(value=item.duration_s, style=STYLE_CELL)
        cells[f"I{row_number}"] = Cell(
            value=_STATUS_LABEL.get(item.status, _PENDING_LABEL),
            style=_STATUS_STYLE.get(item.status, STYLE_PENDING),
        )
        cells[f"J{row_number}"] = Cell(value=item.note, style=STYLE_NOTE)
        cells[f"K{row_number}"] = Cell(value=item.session_label, style=STYLE_CELL)

    return Sheet(
        name="Detail Helm",
        cells=cells,
        widths=(
            (1, 1, 2.42578125),
            (2, 2, 6),
            (3, 3, 13),
            (4, 4, 14),
            (5, 5, 7),
            (6, 7, 11),
            (8, 8, 10),
            (9, 9, 18),
            (10, 10, 36),
            (11, 11, 14),
        ),
        row_heights={1: 21.95, 5: 30},
        freeze_rows=5,
        auto_filter=f"B5:K{max(5, last_row)}",
        show_grid_lines=False,
        selected=True,
    )
