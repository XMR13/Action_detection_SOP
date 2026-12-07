from __future__ import annotations

import io
import math
import xml.etree.ElementTree as ET
import zipfile

import pytest

from Action_Detection_SOP.xlsx_writer import Cell, Sheet, write_xlsx

_MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"

_STYLES = (
    '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
    '<numFmts count="0"/>'
    '<fonts count="1"><font><sz val="11"/><name val="Calibri"/></font></fonts>'
    '<fills count="2"><fill><patternFill patternType="none"/></fill>'
    '<fill><patternFill patternType="gray125"/></fill></fills>'
    '<borders count="1"><border/></borders>'
    '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
    '<cellXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/></cellXfs>'
    "</styleSheet>"
)


def _zip(data: bytes) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BytesIO(data))


def test_package_parts_and_sheet_order() -> None:
    data = write_xlsx(
        sheets=[
            Sheet(name="First", cells={"A1": Cell(value="hello")}),
            Sheet(name="Second", cells={"B2": Cell(value=3)}, selected=True),
        ],
        styles_xml=_STYLES,
    )
    with _zip(data) as archive:
        assert archive.testzip() is None
        names = set(archive.namelist())
        assert {
            "[Content_Types].xml",
            "_rels/.rels",
            "xl/workbook.xml",
            "xl/_rels/workbook.xml.rels",
            "xl/styles.xml",
            "xl/sharedStrings.xml",
            "xl/worksheets/sheet1.xml",
            "xl/worksheets/sheet2.xml",
        } <= names
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        sheets = [node.get("name") for node in workbook.iter(f"{_MAIN}sheet")]
        assert sheets == ["First", "Second"]
        view = workbook.find(f"{_MAIN}bookViews/{_MAIN}workbookView")
        assert view is not None and view.get("activeTab") == "1"
        sheet1 = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
        assert sheet1.find(f"{_MAIN}dimension").get("ref") == "A1"


def test_string_number_and_formula_cells() -> None:
    data = write_xlsx(
        sheets=[
            Sheet(
                name="Cells",
                cells={
                    "A1": Cell(value="text"),
                    "B1": Cell(value=7),
                    "C1": Cell(value=1.5),
                    "D1": Cell(formula="SUM(B1:C1)", cached=8.5),
                },
            )
        ],
        styles_xml=_STYLES,
    )
    with _zip(data) as archive:
        sheet = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
        cells = {c.get("r"): c for c in sheet.iter(f"{_MAIN}c")}
        assert cells["A1"].get("t") == "s"
        assert cells["B1"].get("t") is None
        assert cells["B1"].find(f"{_MAIN}v").text == "7"
        assert cells["C1"].find(f"{_MAIN}v").text == "1.5"
        assert cells["D1"].find(f"{_MAIN}f").text == "SUM(B1:C1)"
        assert cells["D1"].find(f"{_MAIN}v").text == "8.5"
        assert "E1" not in cells
        assert sheet.find(f"{_MAIN}dimension").get("ref") == "A1:D1"


def test_shared_strings_are_deduplicated_and_escaped() -> None:
    data = write_xlsx(
        sheets=[
            Sheet(
                name="Strings",
                cells={
                    "A1": Cell(value="repeat"),
                    "A2": Cell(value="repeat"),
                    "A3": Cell(value="a & b < c"),
                    "A4": Cell(value="  spaced  "),
                },
            )
        ],
        styles_xml=_STYLES,
    )
    with _zip(data) as archive:
        root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
        values = [
            "".join(t.text or "" for t in si.iter(f"{_MAIN}t"))
            for si in root.findall(f"{_MAIN}si")
        ]
        assert values == ["repeat", "a & b < c", "  spaced  "]
        spaced = root.findall(f"{_MAIN}si")[2].find(f"{_MAIN}t")
        assert spaced.get("{http://www.w3.org/XML/1998/namespace}space") == "preserve"


def test_merges_widths_freeze_and_autofilter() -> None:
    data = write_xlsx(
        sheets=[
            Sheet(
                name="Layout",
                cells={"A1": Cell(value=1), "B2": Cell(value=2)},
                merges=("A1:B1",),
                widths=((1, 2, 12.5),),
                row_heights={1: 21.95},
                freeze_rows=1,
                auto_filter="A1:B2",
                show_grid_lines=False,
                landscape=True,
            )
        ],
        styles_xml=_STYLES,
    )
    with _zip(data) as archive:
        sheet = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
        assert sheet.find(f"{_MAIN}mergeCells/{_MAIN}mergeCell").get("ref") == "A1:B1"
        col = sheet.find(f"{_MAIN}cols/{_MAIN}col")
        assert col.get("width") == "12.5"
        pane = sheet.find(f"{_MAIN}sheetViews/{_MAIN}sheetView/{_MAIN}pane")
        assert pane.get("ySplit") == "1"
        assert sheet.find(f"{_MAIN}autoFilter").get("ref") == "A1:B2"
        assert sheet.find(f"{_MAIN}sheetViews/{_MAIN}sheetView").get("showGridLines") == "0"
        assert sheet.find(f"{_MAIN}pageSetup").get("orientation") == "landscape"
        row = sheet.find(f"{_MAIN}sheetData/{_MAIN}row")
        assert row.get("ht") == "21.95"


def test_invalid_input_is_rejected() -> None:
    with pytest.raises(ValueError):
        write_xlsx(sheets=[Sheet(name="Bad", cells={"a1": Cell(value=1)})], styles_xml=_STYLES)
    with pytest.raises(ValueError):
        write_xlsx(sheets=[Sheet(name="Bad", cells={"A1": Cell(formula="1+1")})], styles_xml=_STYLES)
    with pytest.raises(ValueError):
        write_xlsx(sheets=[Sheet(name="Bad", cells={"A1": Cell(value=math.nan)})], styles_xml=_STYLES)
    with pytest.raises(ValueError):
        write_xlsx(
            sheets=[Sheet(name="A", cells={}), Sheet(name="a", cells={})],
            styles_xml=_STYLES,
        )
    with pytest.raises(ValueError):
        write_xlsx(sheets=[Sheet(name="x" * 32, cells={})], styles_xml=_STYLES)
    with pytest.raises(ValueError):
        write_xlsx(sheets=[Sheet(name="Bad", cells={}, merges=("B2:A1",))], styles_xml=_STYLES)


def test_control_characters_are_removed() -> None:
    data = write_xlsx(
        sheets=[Sheet(name="Text", cells={"A1": Cell(value="ok\x00\x07fine")})],
        styles_xml=_STYLES,
    )
    with _zip(data) as archive:
        shared = archive.read("xl/sharedStrings.xml").decode("utf-8")
        assert "okfine" in shared
