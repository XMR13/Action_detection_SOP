"""Minimal XLSX writer built on the standard library.

The project must not add a spreadsheet dependency, so this module emits the
small OOXML subset our reports need: sparse cells, shared strings, styles,
merges, column widths, row heights, frozen panes, autofilters and formulas
with cached values.

Callers supply the complete ``xl/styles.xml`` body. That keeps this module free
of a style object model while still letting each report match its own approved
template exactly.
"""

from __future__ import annotations

import io
import math
import re
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Mapping, Sequence, Tuple
from xml.sax.saxutils import escape

_MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
_CELL_RE = re.compile(r"^([A-Z]{1,3})([1-9][0-9]*)$")
_INVALID_XML_CHARS = re.compile(
    "[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]"
)
_MAX_ROW = 1_048_576
_MAX_COL = 16_384
_MAX_CELL_CHARS = 32_767
_MAX_SHEET_NAME = 31
_INVALID_SHEET_CHARS = set('[]:*?/\\')

# Fixed archive timestamps keep generated workbooks byte-reproducible.
_ZIP_DATE = (1980, 1, 1, 0, 0, 0)


@dataclass(frozen=True)
class Cell:
    """One worksheet cell.

    ``formula`` must be paired with ``cached`` so readers that do not recalculate
    still see a value. ``value`` is ignored for formula cells.
    """

    value: str | int | float | None = None
    style: int = 0
    formula: str | None = None
    cached: str | int | float | None = None


@dataclass(frozen=True)
class Sheet:
    name: str
    cells: Mapping[str, Cell]
    merges: Tuple[str, ...] = ()
    widths: Tuple[Tuple[int, int, float], ...] = ()
    row_heights: Mapping[int, float] = field(default_factory=dict)
    freeze_rows: int = 0
    auto_filter: str | None = None
    show_grid_lines: bool = True
    selected: bool = False
    landscape: bool = True


def column_index(letters: str) -> int:
    """Return a zero-based column index for ``A``..``XFD``."""
    value = 0
    for char in letters:
        value = value * 26 + (ord(char) - 64)
    return value - 1


def column_letters(index: int) -> str:
    """Return the spreadsheet letters for a zero-based column index."""
    if index < 0:
        raise ValueError("Column index must be >= 0")
    letters = ""
    value = index + 1
    while value:
        value, remainder = divmod(value - 1, 26)
        letters = chr(65 + remainder) + letters
    return letters


def _parse_ref(ref: str) -> Tuple[int, int]:
    match = _CELL_RE.match(ref)
    if not match:
        raise ValueError(f"Invalid cell reference: {ref!r}")
    col = column_index(match.group(1))
    row = int(match.group(2))
    if col >= _MAX_COL or row > _MAX_ROW:
        raise ValueError(f"Cell reference outside Excel limits: {ref!r}")
    return row, col


def _clean_text(value: str) -> str:
    text = _INVALID_XML_CHARS.sub("", str(value))
    if len(text) > _MAX_CELL_CHARS:
        text = text[:_MAX_CELL_CHARS]
    return text


def _number_xml(value: int | float) -> str:
    if isinstance(value, bool):
        raise TypeError("Boolean cell values are not supported; use 0/1 or text")
    if isinstance(value, int):
        return str(value)
    if not math.isfinite(float(value)):
        raise ValueError(f"Non-finite numeric cell value: {value!r}")
    if float(value).is_integer():
        return str(int(value))
    return repr(float(value))


class _SharedStrings:
    def __init__(self) -> None:
        self._index: Dict[str, int] = {}
        self.values: List[str] = []

    def intern(self, value: str) -> int:
        text = _clean_text(value)
        existing = self._index.get(text)
        if existing is not None:
            return existing
        index = len(self.values)
        self._index[text] = index
        self.values.append(text)
        return index

    def to_xml(self) -> str:
        items = []
        for text in self.values:
            space = ' xml:space="preserve"' if text != text.strip() else ""
            items.append(f"<si><t{space}>{escape(text)}</t></si>")
        unique = len(self.values)
        # count/uniqueCount are advisory; Excel accepts the same value for both.
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<sst xmlns="{_MAIN_NS}" count="{unique}" uniqueCount="{unique}">'
            + "".join(items)
            + "</sst>"
        )


def _validate_sheets(sheets: Sequence[Sheet]) -> None:
    if not sheets:
        raise ValueError("At least one sheet is required")
    names: set[str] = set()
    for sheet in sheets:
        name = str(sheet.name or "")
        if not name:
            raise ValueError("Sheet name must not be empty")
        if len(name) > _MAX_SHEET_NAME:
            raise ValueError(f"Sheet name too long (max {_MAX_SHEET_NAME}): {name!r}")
        if _INVALID_SHEET_CHARS.intersection(name):
            raise ValueError(f"Sheet name contains invalid characters: {name!r}")
        if name.strip("'") == "":
            raise ValueError("Sheet name must not be only apostrophes")
        if name.casefold() in names:
            raise ValueError(f"Duplicate sheet name: {name!r}")
        names.add(name.casefold())
        for ref, cell in sheet.cells.items():
            _parse_ref(ref)
            if not isinstance(cell.style, int) or cell.style < 0:
                raise ValueError(f"Invalid style id on {name}!{ref}")
            if cell.formula is not None:
                if cell.cached is None:
                    raise ValueError(f"Formula cell {name}!{ref} needs a cached value")
                _number_or_text(cell.cached, ref)
            elif cell.value is not None:
                _number_or_text(cell.value, ref)
        for merge in sheet.merges:
            start, _, end = merge.partition(":")
            if not end:
                raise ValueError(f"Invalid merge reference: {merge!r}")
            start_row, start_col = _parse_ref(start)
            end_row, end_col = _parse_ref(end)
            if (start_row, start_col) > (end_row, end_col):
                raise ValueError(f"Merge start is after its end: {merge!r}")
        if sheet.auto_filter is not None:
            start, _, end = sheet.auto_filter.partition(":")
            if not end:
                raise ValueError(f"Invalid autofilter reference: {sheet.auto_filter!r}")
            _parse_ref(start)
            _parse_ref(end)
        if sheet.freeze_rows < 0:
            raise ValueError("freeze_rows must be >= 0")


def _number_or_text(value: object, ref: str) -> None:
    if isinstance(value, str):
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"Unsupported cell value on {ref}: {value!r}")
    _number_xml(value)


def _cell_xml(ref: str, cell: Cell, strings: _SharedStrings) -> str:
    style = f' s="{cell.style}"' if cell.style else ""
    if cell.formula is not None:
        cached = cell.cached if cell.cached is not None else 0
        if isinstance(cached, str):
            value_xml = f"<v>{escape(_clean_text(cached))}</v>"
        else:
            value_xml = f"<v>{_number_xml(cached)}</v>"
        return f'<c r="{ref}"{style}><f>{escape(cell.formula)}</f>{value_xml}</c>'

    value = cell.value
    if value is None:
        if cell.style:
            return f'<c r="{ref}"{style}/>'
        return ""
    if isinstance(value, str):
        return f'<c r="{ref}"{style} t="s"><v>{strings.intern(value)}</v></c>'
    return f'<c r="{ref}"{style}><v>{_number_xml(value)}</v></c>'


def _sheet_xml(sheet: Sheet, strings: _SharedStrings) -> str:
    rows: Dict[int, List[Tuple[int, str, Cell]]] = {}
    for ref, cell in sheet.cells.items():
        row, col = _parse_ref(ref)
        rows.setdefault(row, []).append((col, ref, cell))

    row_xml = []
    for row_number in sorted(rows):
        height = sheet.row_heights.get(row_number)
        attrs = f' r="{row_number}"'
        if height is not None:
            attrs += f' ht="{float(height)}" customHeight="1"'
        cells_xml = "".join(
            _cell_xml(ref, cell, strings) for _col, ref, cell in sorted(rows[row_number])
        )
        row_xml.append(f"<row{attrs}>{cells_xml}</row>")

    refs = [_parse_ref(ref) for ref in sheet.cells]
    if refs:
        min_row = min(r for r, _c in refs)
        max_row = max(r for r, _c in refs)
        min_col = min(c for _r, c in refs)
        max_col = max(c for _r, c in refs)
        dimension = (
            f"{column_letters(min_col)}{min_row}:"
            f"{column_letters(max_col)}{max_row}"
        )
        if (min_row, min_col) == (max_row, max_col):
            dimension = f"{column_letters(min_col)}{min_row}"
    else:
        dimension = "A1"

    view_attrs = ' showGridLines="0"' if not sheet.show_grid_lines else ""
    if sheet.selected:
        view_attrs += ' tabSelected="1"'
    pane = ""
    if sheet.freeze_rows > 0:
        top_left = f"A{sheet.freeze_rows + 1}"
        pane = (
            f'<pane ySplit="{sheet.freeze_rows}" topLeftCell="{top_left}" '
            'activePane="bottomLeft" state="frozen"/>'
        )
    selection = '<selection pane="bottomLeft"/>' if pane else ""
    sheet_views = (
        "<sheetViews>"
        f'<sheetView{view_attrs} workbookViewId="0">{pane}{selection}</sheetView>'
        "</sheetViews>"
    )

    cols_xml = ""
    if sheet.widths:
        entries = []
        for first, last, width in sheet.widths:
            if first < 1 or last < first:
                raise ValueError(f"Invalid column width range: {first}-{last}")
            entries.append(
                f'<col min="{int(first)}" max="{int(last)}" '
                f'width="{float(width)}" customWidth="1"/>'
            )
        cols_xml = "<cols>" + "".join(entries) + "</cols>"

    merges_xml = ""
    if sheet.merges:
        entries = "".join(
            f'<mergeCell ref="{escape(merge)}"/>' for merge in sheet.merges
        )
        merges_xml = (
            f'<mergeCells count="{len(sheet.merges)}">{entries}</mergeCells>'
        )

    filter_xml = (
        f'<autoFilter ref="{escape(sheet.auto_filter)}"/>'
        if sheet.auto_filter
        else ""
    )

    page_setup = '<pageSetup orientation="landscape"/>' if sheet.landscape else ""

    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<worksheet xmlns="{_MAIN_NS}" xmlns:r="{_REL_NS}">'
        f'<dimension ref="{dimension}"/>'
        f"{sheet_views}<sheetFormatPr defaultRowHeight=\"15\"/>"
        f"{cols_xml}<sheetData>{''.join(row_xml)}</sheetData>"
        f"{merges_xml}{filter_xml}"
        '<pageMargins left="0.5" right="0.5" top="0.75" bottom="0.75" '
        'header="0.3" footer="0.3"/>'
        f"{page_setup}</worksheet>"
    )


def _workbook_xml(sheets: Sequence[Sheet]) -> str:
    entries = []
    for index, sheet in enumerate(sheets, start=1):
        entries.append(
            f'<sheet name="{escape(sheet.name)}" sheetId="{index}" '
            f'r:id="rId{index}"/>'
        )
    active = next(
        (index for index, sheet in enumerate(sheets, start=1) if sheet.selected),
        1,
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<workbook xmlns="{_MAIN_NS}" xmlns:r="{_REL_NS}">'
        "<bookViews>"
        f'<workbookView activeTab="{active - 1}"/>'
        "</bookViews>"
        "<sheets>" + "".join(entries) + "</sheets>"
        '<calcPr calcId="191029" fullCalcOnLoad="1"/>'
        "</workbook>"
    )


def _workbook_rels_xml(sheets: Sequence[Sheet]) -> str:
    entries = []
    for index in range(1, len(sheets) + 1):
        entries.append(
            f'<Relationship Id="rId{index}" '
            f'Type="{_REL_NS}/worksheet" Target="worksheets/sheet{index}.xml"/>'
        )
    entries.append(
        f'<Relationship Id="rId{len(sheets) + 1}" '
        f'Type="{_REL_NS}/styles" Target="styles.xml"/>'
    )
    entries.append(
        f'<Relationship Id="rId{len(sheets) + 2}" '
        f'Type="{_REL_NS}/sharedStrings" Target="sharedStrings.xml"/>'
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Relationships xmlns="{_PKG_REL_NS}">' + "".join(entries) + "</Relationships>"
    )


def _content_types_xml(sheets: Sequence[Sheet]) -> str:
    overrides = [
        '<Override PartName="/xl/workbook.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.'
        'spreadsheetml.sheet.main+xml"/>',
        '<Override PartName="/xl/styles.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.'
        'spreadsheetml.styles+xml"/>',
        '<Override PartName="/xl/sharedStrings.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.'
        'spreadsheetml.sharedStrings+xml"/>',
        '<Override PartName="/docProps/core.xml" '
        'ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>',
        '<Override PartName="/docProps/app.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.'
        'extended-properties+xml"/>',
    ]
    for index in range(1, len(sheets) + 1):
        overrides.append(
            f'<Override PartName="/xl/worksheets/sheet{index}.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.'
            'spreadsheetml.worksheet+xml"/>'
        )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" '
        'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        + "".join(overrides)
        + "</Types>"
    )


def _package_rels_xml() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Relationships xmlns="{_PKG_REL_NS}">'
        f'<Relationship Id="rId1" Type="{_REL_NS}/officeDocument" '
        'Target="xl/workbook.xml"/>'
        '<Relationship Id="rId2" '
        'Type="http://schemas.openxmlformats.org/package/2006/relationships/'
        'metadata/core-properties" Target="docProps/core.xml"/>'
        f'<Relationship Id="rId3" Type="{_REL_NS}/extended-properties" '
        'Target="docProps/app.xml"/>'
        "</Relationships>"
    )


def _iso_utc(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _core_xml(*, creator: str, generated_at: datetime) -> str:
    stamp = _iso_utc(generated_at)
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<cp:coreProperties '
        'xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" '
        'xmlns:dcterms="http://purl.org/dc/terms/" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
        f"<dc:creator>{escape(creator)}</dc:creator>"
        f"<cp:lastModifiedBy>{escape(creator)}</cp:lastModifiedBy>"
        f'<dcterms:created xsi:type="dcterms:W3CDTF">{stamp}</dcterms:created>'
        f'<dcterms:modified xsi:type="dcterms:W3CDTF">{stamp}</dcterms:modified>'
        "</cp:coreProperties>"
    )


def _app_xml() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/'
        'extended-properties" '
        'xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/'
        'docPropsVTypes">'
        "<Application>Action Detection SOP</Application>"
        "</Properties>"
    )


def write_xlsx(
    *,
    sheets: Sequence[Sheet],
    styles_xml: str,
    creator: str = "Action Detection SOP",
    generated_at: datetime | None = None,
) -> bytes:
    """Build a complete .xlsx package and return its bytes."""
    _validate_sheets(sheets)
    if not str(styles_xml or "").strip():
        raise ValueError("styles_xml must be provided")

    strings = _SharedStrings()
    worksheet_parts = [_sheet_xml(sheet, strings) for sheet in sheets]
    now = generated_at or datetime.now(timezone.utc)

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        def add(name: str, content: str) -> None:
            info = zipfile.ZipInfo(name, date_time=_ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, content.encode("utf-8"))

        add("[Content_Types].xml", _content_types_xml(sheets))
        add("_rels/.rels", _package_rels_xml())
        add("docProps/core.xml", _core_xml(creator=creator, generated_at=now))
        add("docProps/app.xml", _app_xml())
        add("xl/workbook.xml", _workbook_xml(sheets))
        add("xl/_rels/workbook.xml.rels", _workbook_rels_xml(sheets))
        add("xl/styles.xml", str(styles_xml))
        add("xl/sharedStrings.xml", strings.to_xml())
        for index, part in enumerate(worksheet_parts, start=1):
            add(f"xl/worksheets/sheet{index}.xml", part)

    return buffer.getvalue()
