"""Shared fixtures for the tests."""

import datetime as dt
import io
import zipfile
from xml.sax.saxutils import escape

import pytest

_XLSX_TYPES = "application/vnd.openxmlformats-officedocument.spreadsheetml"
_XLSX_RELS = (
    "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
)


def _xlsx(sheets):
    """Build an .xlsx workbook from {sheet name: rows}: numbers become
    numeric cells, strings text cells, dates date cells, and None empty
    cells."""

    def cell(value, ref):
        if value is None:
            return ""
        if isinstance(value, dt.date):
            # Excel stores a date as days since 1899-12-30, formatted
            # with the built-in date format of style 1.
            serial = (value - dt.date(1899, 12, 30)).days
            return f'<c r="{ref}" s="1"><v>{serial}</v></c>'
        if isinstance(value, str):
            return (
                f'<c r="{ref}" t="inlineStr"><is><t>{escape(value)}</t>'
                "</is></c>"
            )
        return f'<c r="{ref}"><v>{value}</v></c>'

    def rows_xml(rows):
        return "".join(
            f'<row r="{r + 1}">'
            + "".join(
                cell(value, f"{chr(ord('A') + c)}{r + 1}")
                for c, value in enumerate(row)
            )
            + "</row>"
            for r, row in enumerate(rows)
        )

    names = list(sheets)
    ids = range(1, len(names) + 1)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr(
            "[Content_Types].xml",
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/'
            'content-types">'
            '<Default Extension="rels" ContentType="application/'
            'vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" '
            f'ContentType="{_XLSX_TYPES}.sheet.main+xml"/>'
            '<Override PartName="/xl/styles.xml" '
            f'ContentType="{_XLSX_TYPES}.styles+xml"/>'
            + "".join(
                f'<Override PartName="/xl/worksheets/sheet{i}.xml" '
                f'ContentType="{_XLSX_TYPES}.worksheet+xml"/>'
                for i in ids
            )
            + "</Types>",
        )
        z.writestr(
            "_rels/.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/'
            'package/2006/relationships">'
            f'<Relationship Id="rId1" Type="{_XLSX_RELS}/officeDocument" '
            'Target="xl/workbook.xml"/></Relationships>',
        )
        z.writestr(
            "xl/workbook.xml",
            '<workbook xmlns="http://schemas.openxmlformats.org/'
            f'spreadsheetml/2006/main" xmlns:r="{_XLSX_RELS}"><sheets>'
            + "".join(
                f'<sheet name="{escape(name)}" sheetId="{i}" r:id="rId{i}"/>'
                for i, name in zip(ids, names)
            )
            + "</sheets></workbook>",
        )
        z.writestr(
            "xl/_rels/workbook.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/'
            'package/2006/relationships">'
            + "".join(
                f'<Relationship Id="rId{i}" Type="{_XLSX_RELS}/worksheet" '
                f'Target="worksheets/sheet{i}.xml"/>'
                for i in ids
            )
            + f'<Relationship Id="rIdStyles" Type="{_XLSX_RELS}/styles" '
            'Target="styles.xml"/></Relationships>',
        )
        z.writestr(
            "xl/styles.xml",
            '<styleSheet xmlns="http://schemas.openxmlformats.org/'
            'spreadsheetml/2006/main">'
            '<fonts count="1"><font/></fonts>'
            '<fills count="1"><fill/></fills>'
            '<borders count="1"><border/></borders>'
            '<cellStyleXfs count="1"><xf/></cellStyleXfs>'
            '<cellXfs count="2"><xf/>'
            '<xf numFmtId="14" applyNumberFormat="1"/></cellXfs>'
            "</styleSheet>",
        )
        for i, name in zip(ids, names):
            z.writestr(
                f"xl/worksheets/sheet{i}.xml",
                '<worksheet xmlns="http://schemas.openxmlformats.org/'
                'spreadsheetml/2006/main"><sheetData>'
                f"{rows_xml(sheets[name])}</sheetData></worksheet>",
            )
    return buffer.getvalue()


@pytest.fixture
def xlsx():
    """Build .xlsx workbooks for the downloads that read Excel files."""
    return _xlsx
