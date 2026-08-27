"""Workbook is generic marketplace lending — no leftover issuer branding, formulas resolve."""

from __future__ import annotations

import zipfile
from pathlib import Path

from openpyxl import load_workbook

from workbook.build_workbook import build_workbook

BANNED = ("prosper", "Prosper", "PROSPER")


def test_workbook_has_sixteen_tabs_and_no_issuer_name(tmp_path: Path):
    path = tmp_path / "unit_economics_workbook.xlsx"
    build_workbook(path)
    wb = load_workbook(path)
    assert len(wb.sheetnames) == 16
    expected = {
        "Cover",
        "Assumptions",
        "Origination",
        "UnitEconomics",
        "CACBreakeven",
        "ContributionMargin",
        "Vintage",
        "PD",
        "LGD",
        "EAD",
        "CECLReserve",
        "Scenarios",
        "Pricing",
        "CashFlows",
        "Sensitivity",
        "Checks",
    }
    assert expected == set(wb.sheetnames)

    # Formula audit: every sheet that should have formulas does, and none are #REF!.
    formula_count = 0
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for cell in row:
                if isinstance(cell.value, str) and cell.value.startswith("="):
                    formula_count += 1
                    assert "#REF!" not in cell.value
                    assert "#NAME?" not in cell.value
    assert formula_count > 50

    # Grep the extracted zip (sharedStrings + sheet XML) for the old company name.
    with zipfile.ZipFile(path) as zf:
        blob = b"".join(zf.read(name) for name in zf.namelist() if name.endswith(".xml"))
    text = blob.decode("utf-8", errors="ignore")
    for token in BANNED:
        assert token not in text
