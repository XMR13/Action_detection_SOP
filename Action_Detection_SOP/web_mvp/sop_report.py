"""SOP session Excel report matching ``Laporan_SOP_*_CONTOH_v3.xlsx``.

Rows arrive already filtered by ``web_mvp.app``; this module only maps the
operator verdict each row already carries, aggregates per shift and writes
the two sheets. It makes no verdict decision of its own.
"""

from __future__ import annotations

from collections.abc import Mapping as MappingABC
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ..shifts import WIB, as_wib, parse_iso_datetime
from ..xlsx_writer import Cell, Sheet, write_xlsx
from .helmet_report import (
    _filename_token,
    _format_date,
    _parse_shift_date,
    _parse_shift_number,
    _period_text,
    _wib_time_fraction,
    excel_date_serial,
)

MAX_SOP_XLSX_SESSIONS = 100_000

# Style ids refer to the cellXfs order in STYLES_XML below.
STYLE_TITLE = 1
STYLE_CAPTION = 2
STYLE_HEADER = 3
STYLE_CELL = 4
STYLE_CELL_LEFT = 5
STYLE_DATE = 6
STYLE_TIME = 7
STYLE_PERCENT = 8
STYLE_SUBTOTAL = 9
STYLE_SUBTOTAL_PERCENT = 10
STYLE_TOTAL = 11
STYLE_TOTAL_PERCENT = 12
STYLE_OK = 13
STYLE_VIOLATION = 14
STYLE_PENDING = 15
STYLE_SUBHEADER = 17
STYLE_CELL_LEFT_WRAP = 18

STYLES_XML = r"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
<numFmts count="3"><numFmt numFmtId="164" formatCode="dd mmm yyyy"/><numFmt numFmtId="165" formatCode="hh:mm:ss"/><numFmt numFmtId="166" formatCode="0.0%"/></numFmts>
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
<cellXfs count="19">
<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>
<xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/>
<xf numFmtId="0" fontId="2" fillId="0" borderId="0" xfId="0" applyFont="1"/>
<xf numFmtId="0" fontId="3" fillId="2" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center" wrapText="1"/></xf>
<xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>
<xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyBorder="1" applyAlignment="1"><alignment horizontal="left" vertical="center"/></xf>
<xf numFmtId="164" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>
<xf numFmtId="165" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>
<xf numFmtId="166" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>
<xf numFmtId="0" fontId="4" fillId="3" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>
<xf numFmtId="166" fontId="4" fillId="3" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>
<xf numFmtId="0" fontId="4" fillId="4" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>
<xf numFmtId="166" fontId="4" fillId="4" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>
<xf numFmtId="0" fontId="0" fillId="5" borderId="1" xfId="0" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>
<xf numFmtId="0" fontId="0" fillId="6" borderId="1" xfId="0" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>
<xf numFmtId="0" fontId="0" fillId="7" borderId="1" xfId="0" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>
<xf numFmtId="0" fontId="2" fillId="0" borderId="0" xfId="0" applyFont="1" applyAlignment="1"><alignment horizontal="left" vertical="top" wrapText="1"/></xf>
<xf numFmtId="0" fontId="3" fillId="8" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center" wrapText="1"/></xf>
<xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyBorder="1" applyAlignment="1"><alignment horizontal="left" vertical="center" wrapText="1"/></xf>
</cellXfs>
<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>
</styleSheet>"""


@dataclass(frozen=True)
class SopWorkbook:
    content: bytes
    filename: str


@dataclass(frozen=True)
class _Classification:
    verdict: str
    label: str
    style: int
    decided_by: str
    cleaned: str
    labeled: str


@dataclass(frozen=True)
class _SessionRow:
    shift_date: Any
    shift_number: int
    start_sort: float
    start_fraction: Optional[float]
    end_fraction: Optional[float]
    duration_s: Optional[int]
    session_label: str
    cleaned: str
    labeled: str
    verdict: str
    label: str
    style: int
    decided_by: str
    note: str


def _classification(row: Mapping[str, Any]) -> Optional[_Classification]:
    """Map one row to its outcome, or ``None`` when the row is excluded.

    Excluded rows are out-of-scope verdicts and rows whose SOP profile is
    not the current roll profile. The outcome is read only from the
    operator verdict and the review source already present on the row.
    """
    verdict_raw = str(row.get("operator_verdict") or "").strip().upper()
    if verdict_raw == "OUT_OF_SCOPE":
        return None

    sop = row.get("sop")
    if not isinstance(sop, MappingABC):
        return None
    if str(sop.get("profile") or "").strip() != "roll_sop_v1":
        return None

    final = sop.get("final")
    if not isinstance(final, MappingABC):
        final = {}
    cleaned = str(final.get("cleaned") or "").strip().upper()
    labeled = str(final.get("labeled") or "").strip().upper()

    if verdict_raw == "DONE":
        verdict = "DONE"
        label = "Sesuai SOP"
        style = STYLE_OK
    elif verdict_raw == "NOT_DONE":
        verdict = "NOT_DONE"
        label = "Tidak Sesuai SOP"
        style = STYLE_VIOLATION
    else:
        verdict = "NEEDS_REVIEW"
        label = "Perlu ditinjau"
        style = STYLE_PENDING

    if verdict == "NEEDS_REVIEW":
        decided_by = "-"
    else:
        source = str(row.get("review_source") or "").strip().upper()
        if source == "AUTO":
            decided_by = "Otomatis"
        elif source == "MANUAL":
            decided_by = "Reviewer"
        else:
            decided_by = "-"

    return _Classification(
        verdict=verdict,
        label=label,
        style=style,
        decided_by=decided_by,
        cleaned=cleaned,
        labeled=labeled,
    )


def _session_label(row: Mapping[str, Any]) -> str:
    raw = row.get("session_id")
    text = "" if raw is None else str(raw).strip()
    if text:
        return text
    return str(row.get("session_uid") or "").strip()


def _start_sort_key(row: Mapping[str, Any]) -> float:
    raw_ts = row.get("_sort_start_ts")
    if raw_ts is not None and raw_ts != "":
        try:
            return float(raw_ts)  # type: ignore[arg-type]
        except (TypeError, ValueError, OverflowError):
            pass
    dt = parse_iso_datetime(row.get("start_time_iso"))
    if dt is None:
        dt = parse_iso_datetime(row.get("end_time_iso"))
    if dt is None:
        return float("inf")
    return as_wib(dt).timestamp()


def _duration_seconds(row: Mapping[str, Any]) -> Optional[int]:
    raw = row.get("duration_s")
    if raw is None or raw == "" or isinstance(raw, bool):
        return None
    try:
        return int(round(float(raw)))
    except (TypeError, ValueError, OverflowError):
        return None


def _step_label(value: str) -> str:
    if value == "DONE":
        return "Ya"
    if value == "NOT_DONE":
        return "Tidak"
    return "-"


def _percent_cached(sesuai: int, tidak: int) -> Any:
    denominator = sesuai + tidak
    if denominator == 0:
        return "-"
    return sesuai / denominator


def _percent_formula(row_number: int) -> str:
    return f'IFERROR(E{row_number}/(E{row_number}+F{row_number}),"-")'


def build_sop_workbook(
    *,
    rows: Sequence[Mapping[str, Any]],
    applied_date_from: Optional[str],
    applied_date_to: Optional[str],
    generated_at: Optional[datetime] = None,
    camera: str = "RW3",
) -> SopWorkbook:
    """Build the two-sheet SOP workbook from already filtered session rows."""
    parsed: List[_SessionRow] = []

    for row in rows:
        classification = _classification(row)
        if classification is None:
            continue
        shift_date = _parse_shift_date(row)
        shift_number = _parse_shift_number(row)
        if shift_date is None or shift_number is None:
            # Strict layout: a row without a shift date/shift cannot sit in
            # the fixed 3-shift summary, so it is excluded from both sheets.
            continue

        parsed.append(
            _SessionRow(
                shift_date=shift_date,
                shift_number=shift_number,
                start_sort=_start_sort_key(row),
                start_fraction=_wib_time_fraction(row.get("start_time_iso")),
                end_fraction=_wib_time_fraction(row.get("end_time_iso")),
                duration_s=_duration_seconds(row),
                session_label=_session_label(row),
                cleaned=classification.cleaned,
                labeled=classification.labeled,
                verdict=classification.verdict,
                label=classification.label,
                style=classification.style,
                decided_by=classification.decided_by,
                note=str(row.get("review_note") or ""),
            )
        )

    parsed.sort(
        key=lambda item: (item.shift_date, item.shift_number, item.start_sort)
    )

    camera_label = str(camera or "RW3").strip() or "RW3"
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
        camera=camera_label,
        date_from=date_from,
        date_to=date_to,
        generated=generated,
    )
    detail = _detail_sheet(
        parsed=parsed,
        camera=camera_label,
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
        f"Laporan_SOP_{camera_label}_{_filename_token(date_from)}_sd_"
        f"{_filename_token(date_to)}.xlsx"
    )
    return SopWorkbook(content=content, filename=filename)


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
    parsed: Sequence[_SessionRow],
    camera: str,
    date_from: Optional[str],
    date_to: Optional[str],
    generated: datetime,
) -> Sheet:
    cells: Dict[str, Cell] = _title_cells(
        title="Ringkasan Kepatuhan SOP Roll Wrapping",
        camera=camera,
        date_from=date_from,
        date_to=date_to,
        generated=generated,
    )
    cells.update(
        {
            "B5": Cell(value="Tanggal Shift", style=STYLE_HEADER),
            "C5": Cell(value="Shift", style=STYLE_HEADER),
            "D5": Cell(value="Total Roll", style=STYLE_HEADER),
            "E5": Cell(value="Sesuai SOP", style=STYLE_HEADER),
            "F5": Cell(value="Tidak Sesuai SOP", style=STYLE_HEADER),
            "G5": Cell(style=STYLE_HEADER),
            "H5": Cell(style=STYLE_HEADER),
            "I5": Cell(value="% Sesuai SOP", style=STYLE_HEADER),
            "J5": Cell(value="Perlu ditinjau", style=STYLE_HEADER),
            "K5": Cell(value="Verifikasi Perlu ditinjau", style=STYLE_HEADER),
            "L5": Cell(style=STYLE_HEADER),
            "B6": Cell(style=STYLE_HEADER),
            "C6": Cell(style=STYLE_HEADER),
            "D6": Cell(style=STYLE_HEADER),
            "E6": Cell(style=STYLE_HEADER),
            "F6": Cell(value="Total", style=STYLE_SUBHEADER),
            "G6": Cell(value="Cleaning", style=STYLE_SUBHEADER),
            "H6": Cell(value="Labeling", style=STYLE_SUBHEADER),
            "I6": Cell(style=STYLE_HEADER),
            "J6": Cell(style=STYLE_HEADER),
            "K6": Cell(value="Time", style=STYLE_SUBHEADER),
            "L6": Cell(value="Hasil Verifikasi", style=STYLE_SUBHEADER),
        }
    )

    counts: Dict[Any, Dict[int, Dict[str, Any]]] = {}
    for item in parsed:
        per_shift = counts.setdefault(item.shift_date, {})
        bucket = per_shift.setdefault(
            item.shift_number,
            {
                "sesuai": 0,
                "tidak": 0,
                "cleaning_not_done": 0,
                "labeling_not_done": 0,
                "perlu": [],
            },
        )
        if item.verdict == "DONE":
            bucket["sesuai"] += 1
        elif item.verdict == "NOT_DONE":
            bucket["tidak"] += 1
            if item.cleaned == "NOT_DONE":
                bucket["cleaning_not_done"] += 1
            if item.labeled == "NOT_DONE":
                bucket["labeling_not_done"] += 1
        else:
            bucket["perlu"].append(item)

    merges: List[str] = [
        "B5:B6",
        "C5:C6",
        "D5:D6",
        "E5:E6",
        "I5:I6",
        "J5:J6",
        "F5:H5",
        "K5:L5",
    ]

    period_totals = {"D": 0, "E": 0, "F": 0, "G": 0, "H": 0, "J": 0}
    row_number = 7
    for shift_date in sorted(counts):
        first_row = row_number
        cells[f"B{first_row}"] = Cell(
            value=excel_date_serial(shift_date), style=STYLE_DATE
        )
        date_totals = {"E": 0, "F": 0, "G": 0, "H": 0, "J": 0}

        for shift_number in (1, 2, 3):
            bucket = counts[shift_date].get(
                shift_number,
                {
                    "sesuai": 0,
                    "tidak": 0,
                    "cleaning_not_done": 0,
                    "labeling_not_done": 0,
                    "perlu": [],
                },
            )
            sesuai = int(bucket.get("sesuai", 0))
            tidak = int(bucket.get("tidak", 0))
            cleaning_not_done = int(bucket.get("cleaning_not_done", 0))
            labeling_not_done = int(bucket.get("labeling_not_done", 0))
            perlu_items = list(bucket.get("perlu", []))
            perlu = len(perlu_items)
            height = max(1, perlu)
            r = row_number

            if r != first_row:
                cells[f"B{r}"] = Cell(style=STYLE_DATE)

            cells[f"C{r}"] = Cell(value=shift_number, style=STYLE_CELL)
            cells[f"D{r}"] = Cell(
                formula=f"E{r}+F{r}+J{r}",
                cached=sesuai + tidak + perlu,
                style=STYLE_CELL,
            )
            cells[f"E{r}"] = Cell(value=sesuai, style=STYLE_CELL)
            cells[f"F{r}"] = Cell(value=tidak, style=STYLE_CELL)
            cells[f"G{r}"] = Cell(value=cleaning_not_done, style=STYLE_CELL)
            cells[f"H{r}"] = Cell(value=labeling_not_done, style=STYLE_CELL)
            cells[f"I{r}"] = Cell(
                formula=_percent_formula(r),
                cached=_percent_cached(sesuai, tidak),
                style=STYLE_PERCENT,
            )
            cells[f"J{r}"] = Cell(value=perlu, style=STYLE_CELL)

            for rr in range(r + 1, r + height):
                cells[f"B{rr}"] = Cell(style=STYLE_DATE)
                for column in ("C", "D", "E", "F", "G", "H", "J"):
                    cells[f"{column}{rr}"] = Cell(style=STYLE_CELL)
                cells[f"I{rr}"] = Cell(style=STYLE_PERCENT)

            if height > 1:
                for column in ("C", "D", "E", "F", "G", "H", "I", "J"):
                    merges.append(f"{column}{r}:{column}{r + height - 1}")

            if perlu == 0:
                cells[f"K{r}"] = Cell(style=STYLE_TIME)
                cells[f"L{r}"] = Cell(style=STYLE_CELL)
            else:
                for offset, item in enumerate(perlu_items):
                    rr = r + offset
                    if item.start_fraction is not None:
                        cells[f"K{rr}"] = Cell(
                            value=item.start_fraction, style=STYLE_TIME
                        )
                    else:
                        cells[f"K{rr}"] = Cell(style=STYLE_TIME)
                    cells[f"L{rr}"] = Cell(style=STYLE_PENDING)

            date_totals["E"] += sesuai
            date_totals["F"] += tidak
            date_totals["G"] += cleaning_not_done
            date_totals["H"] += labeling_not_done
            date_totals["J"] += perlu
            row_number = r + height

        subtotal_row = row_number
        cells[f"B{subtotal_row}"] = Cell(style=STYLE_DATE)
        cells[f"C{subtotal_row}"] = Cell(value="Subtotal", style=STYLE_SUBTOTAL)
        date_total_roll = date_totals["E"] + date_totals["F"] + date_totals["J"]
        column_values = {
            "D": date_total_roll,
            "E": date_totals["E"],
            "F": date_totals["F"],
            "G": date_totals["G"],
            "H": date_totals["H"],
            "J": date_totals["J"],
        }
        for column in ("D", "E", "F", "G", "H", "J"):
            cells[f"{column}{subtotal_row}"] = Cell(
                formula=f"SUM({column}{first_row}:{column}{subtotal_row - 1})",
                cached=column_values[column],
                style=STYLE_SUBTOTAL,
            )
        cells[f"I{subtotal_row}"] = Cell(
            formula=_percent_formula(subtotal_row),
            cached=_percent_cached(date_totals["E"], date_totals["F"]),
            style=STYLE_SUBTOTAL_PERCENT,
        )
        cells[f"K{subtotal_row}"] = Cell(style=STYLE_SUBTOTAL)
        cells[f"L{subtotal_row}"] = Cell(style=STYLE_SUBTOTAL)
        merges.append(f"B{first_row}:B{subtotal_row}")

        for column in ("D", "E", "F", "G", "H", "J"):
            period_totals[column] += int(column_values[column])

        row_number = subtotal_row + 1

    total_row = row_number
    cells[f"B{total_row}"] = Cell(value="TOTAL PERIODE", style=STYLE_TOTAL)
    cells[f"C{total_row}"] = Cell(style=STYLE_TOTAL)
    merges.append(f"B{total_row}:C{total_row}")

    if counts:
        for column in ("D", "E", "F", "G", "H", "J"):
            cells[f"{column}{total_row}"] = Cell(
                formula=(
                    f'SUMIF(C7:C{total_row - 1},"Subtotal",'
                    f"{column}7:{column}{total_row - 1})"
                ),
                cached=period_totals[column],
                style=STYLE_TOTAL,
            )
        cells[f"I{total_row}"] = Cell(
            formula=_percent_formula(total_row),
            cached=_percent_cached(period_totals["E"], period_totals["F"]),
            style=STYLE_TOTAL_PERCENT,
        )
    else:
        for column in ("D", "E", "F", "G", "H", "J"):
            cells[f"{column}{total_row}"] = Cell(value=0, style=STYLE_TOTAL)
        cells[f"I{total_row}"] = Cell(
            formula=_percent_formula(total_row),
            cached="-",
            style=STYLE_TOTAL_PERCENT,
        )
    cells[f"K{total_row}"] = Cell(style=STYLE_TOTAL)
    cells[f"L{total_row}"] = Cell(style=STYLE_TOTAL)

    return Sheet(
        name="Ringkasan SOP",
        cells=cells,
        merges=tuple(merges),
        widths=(
            (1, 1, 2.5),
            (2, 2, 14),
            (3, 3, 8),
            (4, 4, 11),
            (5, 5, 11),
            (6, 6, 9),
            (7, 7, 10),
            (8, 8, 10),
            (9, 9, 11),
            (10, 10, 11),
            (11, 11, 10),
            (12, 12, 18),
        ),
        row_heights={1: 21.95, 6: 30},
        freeze_rows=6,
        show_grid_lines=False,
    )


def _detail_sheet(
    *,
    parsed: Sequence[_SessionRow],
    camera: str,
    date_from: Optional[str],
    date_to: Optional[str],
    generated: datetime,
) -> Sheet:
    cells: Dict[str, Cell] = _title_cells(
        title="Detail Semua Roll",
        camera=camera,
        date_from=date_from,
        date_to=date_to,
        generated=generated,
    )
    headers = {
        "B": "No",
        "C": "Session",
        "D": "Shift date",
        "E": "Shift",
        "F": "Start",
        "G": "End",
        "H": "Durasi (detik)",
        "I": "Cleaning",
        "J": "Labeling",
        "K": "Hasil akhir",
        "L": "Diputuskan oleh",
        "M": "Catatan",
    }
    for column, label in headers.items():
        cells[f"{column}5"] = Cell(value=label, style=STYLE_HEADER)

    last_row = 5 + len(parsed)
    for index, item in enumerate(parsed, start=1):
        row_number = 5 + index
        cells[f"B{row_number}"] = Cell(value=index, style=STYLE_CELL)
        cells[f"C{row_number}"] = Cell(value=item.session_label, style=STYLE_CELL)
        cells[f"D{row_number}"] = Cell(
            value=excel_date_serial(item.shift_date), style=STYLE_DATE
        )
        cells[f"E{row_number}"] = Cell(value=item.shift_number, style=STYLE_CELL)
        if item.start_fraction is not None:
            cells[f"F{row_number}"] = Cell(value=item.start_fraction, style=STYLE_TIME)
        else:
            cells[f"F{row_number}"] = Cell(style=STYLE_TIME)
        if item.end_fraction is not None:
            cells[f"G{row_number}"] = Cell(value=item.end_fraction, style=STYLE_TIME)
        else:
            cells[f"G{row_number}"] = Cell(style=STYLE_TIME)
        if item.duration_s is not None:
            cells[f"H{row_number}"] = Cell(value=item.duration_s, style=STYLE_CELL)
        else:
            cells[f"H{row_number}"] = Cell(style=STYLE_CELL)
        cells[f"I{row_number}"] = Cell(
            value=_step_label(item.cleaned), style=STYLE_CELL
        )
        cells[f"J{row_number}"] = Cell(
            value=_step_label(item.labeled), style=STYLE_CELL
        )
        cells[f"K{row_number}"] = Cell(value=item.label, style=item.style)
        cells[f"L{row_number}"] = Cell(value=item.decided_by, style=STYLE_CELL)
        cells[f"M{row_number}"] = Cell(value=item.note, style=STYLE_CELL_LEFT_WRAP)

    return Sheet(
        name="Detail Roll",
        cells=cells,
        widths=(
            (1, 1, 2.5),
            (2, 2, 6),
            (3, 3, 10),
            (4, 4, 14),
            (5, 5, 7),
            (6, 6, 11),
            (7, 7, 11),
            (8, 8, 10),
            (9, 9, 10),
            (10, 10, 10),
            (11, 11, 17),
            (12, 12, 15),
            (13, 13, 40),
        ),
        row_heights={1: 21.95, 5: 30},
        freeze_rows=5,
        auto_filter=f"B5:M{max(5, last_row)}",
        show_grid_lines=False,
    )
