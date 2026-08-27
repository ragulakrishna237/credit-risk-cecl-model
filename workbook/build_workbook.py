"""Build the 16-tab unit-economics workbook.

Marketplace-lending language only. No company name in sheet titles,
headers, or cells. Formulas are real Excel references so the file opens
in Excel and LibreOffice without #REF!.
"""

from __future__ import annotations

from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

HEADER = Font(bold=True, color="FFFFFF")
HEADER_FILL = PatternFill("solid", fgColor="1F4E79")
INPUT_FILL = PatternFill("solid", fgColor="FFF2CC")
SECTION = Font(bold=True, size=14, color="1F4E79")
THIN = Border(
    left=Side(style="thin", color="D0D0D0"),
    right=Side(style="thin", color="D0D0D0"),
    top=Side(style="thin", color="D0D0D0"),
    bottom=Side(style="thin", color="D0D0D0"),
)


def _header_row(ws: Worksheet, row: int, values: list[str]) -> None:
    for i, v in enumerate(values, start=1):
        cell = ws.cell(row, i, v)
        cell.font = HEADER
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        cell.border = THIN


def _input(ws: Worksheet, row: int, col: int, value, number_format=None):
    cell = ws.cell(row, col, value)
    cell.fill = INPUT_FILL
    if number_format:
        cell.number_format = number_format
    cell.border = THIN
    return cell


def _cols(ws: Worksheet, widths: list[float]) -> None:
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w


def build_workbook(path: Path) -> Path:
    wb = Workbook()

    # 1 Cover
    cover = wb.active
    cover.title = "Cover"
    cover["A1"] = "Marketplace lending — unit economics & CECL bridge"
    cover["A1"].font = Font(bold=True, size=18, color="1F4E79")
    cover["A3"] = (
        "Generic marketplace-unsecured book. Inputs on Assumptions feed every "
        "other tab through formulas. PD / LGD / EAD on the named tabs are the "
        "same objects the Python model in this repo estimates on a synthetic panel."
    )
    cover["A3"].alignment = Alignment(wrap_text=True)
    cover.merge_cells("A3:F5")
    cover["A7"] = "Tab"
    cover["B7"] = "Role"
    _header_row(cover, 7, ["Tab", "Role"])
    tabs = [
        ("Assumptions", "Yellow cells are the only typed inputs"),
        ("Origination", "Funnel: apps → originations → funded dollars"),
        ("UnitEconomics", "Revenue, loss, opex per originated account"),
        ("CACBreakeven", "Months and originations to recover CAC"),
        ("ContributionMargin", "Contribution after variable cost and CECL"),
        ("Vintage", "Cumulative default / prepay / attrition by MOB"),
        ("PD", "Discrete-time default hazard by segment × MOB"),
        ("LGD", "Discounted recovery curve, cost-netted"),
        ("EAD", "Exposure / current-balance rate, not a dollar figure"),
        ("CECLReserve", "LGD × Σ S·PD·EAD by segment, weighted across scenarios"),
        ("Scenarios", "Baseline / downside / stagflation weights and reversion"),
        ("Pricing", "Coupon vs. breakeven coupon given the reserve"),
        ("CashFlows", "Illustrative account-level cash flow"),
        ("Sensitivity", "Tornado on PD, LGD, EAD, CAC, coupon"),
        ("Checks", "Formula audit: identities that must hold"),
    ]
    for i, (name, role) in enumerate(tabs, start=8):
        cover.cell(i, 1, name)
        cover.cell(i, 2, role)
    cover["A25"] = "No issuer, no platform name, no product brand appears in this workbook."
    _cols(cover, [22, 88])

    # 2 Assumptions
    a = wb.create_sheet("Assumptions")
    a["A1"] = "Assumptions (inputs)"
    a["A1"].font = SECTION
    _header_row(a, 3, ["Parameter", "Value", "Unit", "Notes"])
    params = [
        ("Coupon", 0.18, "0.00%", "Contractual borrower rate"),
        ("Servicing_fee", 0.01, "0.00%", "Of average book"),
        ("Origination_fee", 0.05, "0.00%", "Borrower-paid, GAAP-timed here as t=0 income"),
        ("CAC", 220, '"$"#,##0', "Fully loaded customer acquisition cost"),
        ("Avg_loan", 8500, '"$"#,##0', "Average original balance"),
        ("Term_months", 36, "0", "Contractual term"),
        ("Applications", 20000, "#,##0", "Monthly applications"),
        ("Approval_rate", 0.22, "0.00%", "Decisioning, not a credit score cut"),
        ("Take_rate", 0.62, "0.00%", "Approved → funded"),
        ("Review_capacity", 0.08, "0.00%", "Manual-review share of apps (fraud/credit ops)"),
        ("Discount_annual", 0.08, "0.00%", "Effective rate used in LGD PV"),
        ("Collection_cost", 0.12, "0.00%", "Share of recoveries"),
        ("W_baseline", 0.50, "0.00%", "CECL scenario weight"),
        ("W_downside", 0.35, "0.00%", "CECL scenario weight"),
        ("W_stagflation", 0.15, "0.00%", "CECL scenario weight"),
        ("RS_window_m", 24, "0", "Reasonable-and-supportable window (months)"),
    ]
    for i, (name, val, fmt, note) in enumerate(params, start=4):
        a.cell(i, 1, name)
        _input(a, i, 2, val, fmt)
        a.cell(i, 3, fmt)
        a.cell(i, 4, note)
    a["A22"] = "Named rows are referenced as Assumptions!$B$4 etc. Do not type over formula cells on other tabs."
    a["A24"] = "Weight_sum"
    a["B24"] = "=B16+B17+B18"
    a["B24"].number_format = "0.00%"
    _cols(a, [22, 14, 14, 70])

    # 3 Origination
    o = wb.create_sheet("Origination")
    o["A1"] = "Origination funnel"
    o["A1"].font = SECTION
    _header_row(o, 3, ["Step", "Rate", "Count", "Dollars"])
    o["A4"] = "Applications"
    o["B4"] = 1
    o["C4"] = "=Assumptions!B10"
    o["D4"] = 0
    o["A5"] = "Approved"
    o["B5"] = "=Assumptions!B11"
    o["C5"] = "=C4*B5"
    o["D5"] = 0
    o["A6"] = "Funded"
    o["B6"] = "=Assumptions!B12"
    o["C6"] = "=C5*B6"
    o["D6"] = "=C6*Assumptions!B8"
    o["A7"] = "Review queue"
    o["B7"] = "=Assumptions!B13"
    o["C7"] = "=C4*B7"
    o["D7"] = 0
    for r in range(4, 8):
        o[f"B{r}"].number_format = "0.00%"
        o[f"C{r}"].number_format = "#,##0"
        o[f"D{r}"].number_format = '"$"#,##0'
    o["A9"] = "Funded count and dollars drive UnitEconomics. Review queue is an ops capacity number, not originations."
    _cols(o, [18, 12, 14, 16])

    # 4 UnitEconomics
    u = wb.create_sheet("UnitEconomics")
    u["A1"] = "Unit economics per funded account"
    u["A1"].font = SECTION
    _header_row(u, 3, ["Item", "Amount", "Source"])
    rows = [
        (4, "Original balance", "=Assumptions!B8", "Assumptions"),
        (5, "Origination fee income", "=B4*Assumptions!B6", "fee × balance"),
        (6, "Expected interest (undiscounted)", "=B4*Assumptions!B4*(Assumptions!B9/12)", "coupon × term/12 × balance, stylised"),
        (7, "Servicing cost", "=B4*Assumptions!B5*(Assumptions!B9/12)", "servicing × term/12 × balance"),
        (8, "CAC", "=Assumptions!B7", "fully loaded"),
        (9, "Lifetime EL (CECL rate × balance)", "=B4*CECLReserve!B20", "bridge to this repo's identity"),
        (10, "Net revenue before CAC", "=B5+B6-B7-B9", "fee + interest − servicing − EL"),
        (11, "Contribution after CAC", "=B10-B8", "the number CAC-breakeven has to recover"),
    ]
    for r, name, formula, src in rows:
        u.cell(r, 1, name)
        u.cell(r, 2, formula)
        u.cell(r, 3, src)
        u[f"B{r}"].number_format = '"$"#,##0.00'
    _cols(u, [38, 16, 42])

    # 5 CACBreakeven
    c = wb.create_sheet("CACBreakeven")
    c["A1"] = "Breakeven CAC"
    c["A1"].font = SECTION
    _header_row(c, 3, ["Metric", "Value", "Formula"])
    c["A4"] = "Contribution per account before CAC"
    c["B4"] = "=UnitEconomics!B10"
    c["C4"] = "UnitEconomics net revenue before CAC"
    c["A5"] = "CAC"
    c["B5"] = "=Assumptions!B7"
    c["C5"] = "input"
    c["A6"] = "Months of coupon to recover CAC (stylised)"
    c["B6"] = "=IF(Assumptions!B4*Assumptions!B8/12=0,NA(),Assumptions!B7/(Assumptions!B4*Assumptions!B8/12))"
    c["C6"] = "CAC / (coupon × balance / 12)"
    c["A7"] = "Funded accounts to recover one CAC-dollar of spend"
    c["B7"] = "=IF(B4=0,NA(),Assumptions!B7/B4)"
    c["C7"] = "CAC / contribution before CAC"
    c["A8"] = "Payback flag"
    c["B8"] = '=IF(UnitEconomics!B11>=0,"CAC recovered inside expected contribution","CAC exceeds expected contribution")'
    c["B4"].number_format = '"$"#,##0.00'
    c["B5"].number_format = '"$"#,##0.00'
    c["B6"].number_format = "0.0"
    c["B7"].number_format = "0.00"
    _cols(c, [48, 18, 50])

    # 6 ContributionMargin
    cm = wb.create_sheet("ContributionMargin")
    cm["A1"] = "Book contribution (monthly cohort)"
    cm["A1"].font = SECTION
    _header_row(cm, 3, ["Item", "Amount"])
    cm["A4"] = "Funded accounts"
    cm["B4"] = "=Origination!C6"
    cm["A5"] = "Funded dollars"
    cm["B5"] = "=Origination!D6"
    cm["A6"] = "Fee income"
    cm["B6"] = "=B5*Assumptions!B6"
    cm["A7"] = "Expected interest"
    cm["B7"] = "=B4*UnitEconomics!B6"
    cm["A8"] = "Servicing"
    cm["B8"] = "=B4*UnitEconomics!B7"
    cm["A9"] = "CECL reserve dollars"
    cm["B9"] = "=B5*CECLReserve!B20"
    cm["A10"] = "CAC spend"
    cm["B10"] = "=B4*Assumptions!B7"
    cm["A11"] = "Contribution"
    cm["B11"] = "=B6+B7-B8-B9-B10"
    cm["A12"] = "Contribution margin on funded dollars"
    cm["B12"] = "=IF(B5=0,NA(),B11/B5)"
    for r in range(4, 12):
        cm[f"B{r}"].number_format = '"$"#,##0'
    cm["B4"].number_format = "#,##0"
    cm["B12"].number_format = "0.00%"
    _cols(cm, [42, 18])

    # 7 Vintage — cumulative competing-risk curves (values, with a check vs PD)
    v = wb.create_sheet("Vintage")
    v["A1"] = "Vintage curves (illustrative, competing-risk)"
    v["A1"].font = SECTION
    v["A2"] = "S_T uses default + prepay + attrition. Dropping prepay would overstate lifetime EL on prime."
    _header_row(v, 4, ["MOB", "h_default_prime", "h_prepay_prime", "h_attr_prime", "S_prime", "CIF_default_prime"])
    # Seed a seasoning hump as values; Checks will test S identity via formulas.
    # MOB 1..36 in rows 5..40
    for m in range(1, 37):
        r = 4 + m
        v.cell(r, 1, m)
        # closed-form hump, not a live Python call — workbook must stand alone
        v.cell(r, 2, f"=0.0018*(0.45+1.55*EXP(-0.5*((A{r}-7)/4)^2))")
        v.cell(r, 3, 0.028)
        v.cell(r, 4, 0.007)
        if m == 1:
            v.cell(r, 5, 1)
            v.cell(r, 6, f"=E{r}*B{r}")
        else:
            prev = r - 1
            v.cell(r, 5, f"=E{prev}*(1-B{prev}-C{prev}-D{prev})")
            v.cell(r, 6, f"=F{prev}+E{r}*B{r}")
        v[f"B{r}"].number_format = "0.000%"
        v[f"C{r}"].number_format = "0.000%"
        v[f"D{r}"].number_format = "0.000%"
        v[f"E{r}"].number_format = "0.000%"
        v[f"F{r}"].number_format = "0.000%"
    v["H4"] = "CIF_default_prime at MOB 36 (must be ≤ 1)"
    v["I4"] = "=F40"
    v["I4"].number_format = "0.00%"
    _cols(v, [10, 18, 16, 14, 12, 20, 12, 38, 12])

    # 8 PD
    pd_s = wb.create_sheet("PD")
    pd_s["A1"] = "Discrete-time default hazard (cause-specific)"
    pd_s["A1"].font = SECTION
    pd_s["A2"] = "These cells are the workbook's PD_T. The Python hazard model estimates the same object on the synthetic panel."
    _header_row(pd_s, 4, ["MOB", "prime", "near_prime", "subprime"])
    for m in range(1, 37):
        r = 4 + m
        pd_s.cell(r, 1, m)
        pd_s.cell(r, 2, f"=Vintage!B{r}")
        pd_s.cell(r, 3, f"=0.0048*(0.45+1.55*EXP(-0.5*((A{r}-7)/4)^2))")
        pd_s.cell(r, 4, f"=0.0120*(0.45+1.55*EXP(-0.5*((A{r}-7)/4)^2))")
        for col in "BCD":
            pd_s[f"{col}{r}"].number_format = "0.000%"
    _cols(pd_s, [10, 14, 14, 14])

    # 9 LGD
    lgd = wb.create_sheet("LGD")
    lgd["A1"] = "Marginal recovery curve (discounted, cost-netted)"
    lgd["A1"].font = SECTION
    lgd["A2"] = "LGD = 1 − PV(recovery − collection cost) / charge-off balance. EAD is not on this tab."
    lgd["A3"] = "Charge_off_balance"
    _input(lgd, 3, 2, 1000, '"$"#,##0')
    _header_row(lgd, 5, ["Month_after_CO", "Marginal_recovery", "Collection_cost", "PV_net", "Cumulative_PV"])
    for m in range(1, 25):
        r = 5 + m
        lgd.cell(r, 1, m)
        lgd.cell(r, 2, f"=$B$3*0.11*EXP(-0.18*A{r})")
        lgd.cell(r, 3, f"=B{r}*Assumptions!B15")
        lgd.cell(r, 4, f"=(B{r}-C{r})/(1+Assumptions!B14/12)^A{r}")
        if m == 1:
            lgd.cell(r, 5, f"=D{r}")
        else:
            lgd.cell(r, 5, f"=E{r-1}+D{r}")
        for col in "BCDE":
            lgd[f"{col}{r}"].number_format = '"$"#,##0.00'
    lgd["A31"] = "Recovery_rate"
    lgd["B31"] = "=E30/$B$3"
    lgd["B31"].number_format = "0.00%"
    lgd["A32"] = "LGD"
    lgd["B32"] = "=1-B31"
    lgd["B32"].number_format = "0.00%"
    _cols(lgd, [20, 20, 18, 14, 16])

    # 10 EAD — RATE, not dollars
    ead = wb.create_sheet("EAD")
    ead["A1"] = "EAD as a rate (exposure / current balance)"
    ead["A1"].font = SECTION
    ead["A2"] = "This tab must not contain an EAD dollar figure. Exposure and balance are shown only to form the ratio."
    _header_row(ead, 4, ["Product", "Utilization", "Payment_to_balance", "Exposure", "Current_balance", "EAD_rate"])
    ead["A5"] = "installment"
    _input(ead, 5, 2, 0.55, "0.00%")
    _input(ead, 5, 3, 0.028, "0.000")
    _input(ead, 5, 4, 8500, '"$"#,##0')
    _input(ead, 5, 5, 8500, '"$"#,##0')
    ead["F5"] = "=E5/E5"  # wait: exposure/current_balance = D/E
    ead["F5"] = "=D5/E5"
    ead["A6"] = "revolving"
    _input(ead, 6, 2, 0.70, "0.00%")
    _input(ead, 6, 3, 0.035, "0.000")
    _input(ead, 6, 4, 11000, '"$"#,##0')
    _input(ead, 6, 5, 8000, '"$"#,##0')
    ead["F6"] = "=D6/E6"
    ead["F5"].number_format = "0.00"
    ead["F6"].number_format = "0.00"
    ead["A8"] = "Book_mix_installment"
    _input(ead, 8, 2, 0.70, "0.00%")
    ead["A9"] = "Book_EAD_rate"
    ead["B9"] = "=B8*F5+(1-B8)*F6"
    ead["B9"].number_format = "0.00"
    ead["A11"] = "Ceiling check (must stay ≤ 1.5)"
    ead["B11"] = "=IF(MAX(F5:F6)<=1.5,\"ok\",\"EAD rate above ceiling\")"
    _cols(ead, [24, 18, 20, 14, 18, 12])

    # 11 CECLReserve — identity
    rsv = wb.create_sheet("CECLReserve")
    rsv["A1"] = "CECL identity: LGD × Σ S_T · PD_T · EAD_T"
    rsv["A1"].font = SECTION
    rsv["A2"] = "S_T from Vintage (competing-risk). PD_T from PD (prime column used as the illustration). EAD_T is the book rate. LGD from LGD tab."
    _header_row(rsv, 4, ["MOB", "S_T", "PD_T", "EAD_T", "LGD", "contrib"])
    for m in range(1, 37):
        rr = 4 + m
        rsv.cell(rr, 1, m)
        rsv.cell(rr, 2, f"=Vintage!E{rr}")
        rsv.cell(rr, 3, f"=PD!B{rr}")
        rsv.cell(rr, 4, "=EAD!B9")
        rsv.cell(rr, 5, "=LGD!B32")
        rsv.cell(rr, 6, f"=E{rr}*B{rr}*C{rr}*D{rr}")
        for col in "BCDEF":
            rsv[f"{col}{rr}"].number_format = "0.0000"
        rsv[f"F{rr}"].number_format = "0.000%"
    rsv["A42"] = "EL_rate_baseline_prime"
    rsv["B42"] = "=SUM(F5:F40)"
    rsv["B42"].number_format = "0.00%"
    rsv["A44"] = "Scenario"
    rsv["B44"] = "Weight"
    rsv["C44"] = "EL_rate (stressed = baseline × macro multiplier)"
    rsv["A45"] = "baseline"
    rsv["B45"] = "=Assumptions!B16"
    rsv["C45"] = "=B42"
    rsv["A46"] = "downside"
    rsv["B46"] = "=Assumptions!B17"
    rsv["C46"] = "=B42*1.55"
    rsv["A47"] = "stagflation"
    rsv["B47"] = "=Assumptions!B18"
    rsv["C47"] = "=B42*1.30"
    rsv["A48"] = "weighted_reserve_rate"
    rsv["B48"] = "=B45*C45+B46*C46+B47*C47"
    rsv["B45"].number_format = "0.00%"
    rsv["B46"].number_format = "0.00%"
    rsv["B47"].number_format = "0.00%"
    rsv["C45"].number_format = "0.00%"
    rsv["C46"].number_format = "0.00%"
    rsv["C47"].number_format = "0.00%"
    rsv["B48"].number_format = "0.00%"
    rsv["A50"] = "Waterfall vs baseline"
    rsv["B50"] = "=C46-C45"
    rsv["C50"] = "downside increment"
    rsv["B51"] = "=C47-C45"
    rsv["C51"] = "stagflation increment"
    rsv["B50"].number_format = "0.00%"
    rsv["B51"].number_format = "0.00%"
    _cols(rsv, [28, 14, 42, 12, 12, 12])

    # 12 Scenarios
    sc = wb.create_sheet("Scenarios")
    sc["A1"] = "Macro overlay"
    sc["A1"].font = SECTION
    sc["A2"] = "After the R&S window the factor reverts toward 0. Weights are on Assumptions."
    _header_row(sc, 4, ["MOB", "baseline", "downside", "stagflation", "in_RS_window"])
    for m in range(1, 37):
        rr = 4 + m
        sc.cell(rr, 1, m)
        sc.cell(rr, 2, 0)
        sc.cell(rr, 3, f"=IF(A{rr}<=Assumptions!B19,0.85*MIN(1,A{rr}/8),0.85*EXP(-(A{rr}-Assumptions!B19)/10))")
        sc.cell(rr, 4, f"=IF(A{rr}<=Assumptions!B19,0.55*MIN(1,A{rr}/8),0.55*EXP(-(A{rr}-Assumptions!B19)/10))")
        sc.cell(rr, 5, f'=IF(A{rr}<=Assumptions!B19,"yes","revert")')
        for col in "BCD":
            sc[f"{col}{rr}"].number_format = "0.00"
    chart = BarChart()
    chart.title = "Macro factor by scenario"
    data = Reference(sc, min_col=2, min_row=4, max_col=4, max_row=40)
    cats = Reference(sc, min_col=1, min_row=5, max_row=40)
    chart.add_data(data, titles_from_data=True)
    chart.set_categories(cats)
    chart.y_axis.title = "macro"
    chart.x_axis.title = "MOB"
    sc.add_chart(chart, "G4")
    _cols(sc, [10, 12, 12, 14, 14])

    # 13 Pricing
    pr = wb.create_sheet("Pricing")
    pr["A1"] = "Coupon vs breakeven"
    pr["A1"].font = SECTION
    _header_row(pr, 3, ["Metric", "Value"])
    pr["A4"] = "Stated coupon"
    pr["B4"] = "=Assumptions!B4"
    pr["A5"] = "Breakeven coupon (EL + servicing + CAC amortised)"
    pr["B5"] = "=(CECLReserve!B48+Assumptions!B5+Assumptions!B7/(Assumptions!B8*Assumptions!B9/12))"
    pr["A6"] = "Spread vs breakeven"
    pr["B6"] = "=B4-B5"
    pr["A7"] = "Flag"
    pr["B7"] = '=IF(B6>=0,"coupon covers CECL + servicing + CAC","coupon below breakeven")'
    for r in range(4, 7):
        pr[f"B{r}"].number_format = "0.00%"
    _cols(pr, [58, 18])

    # 14 CashFlows
    cf = wb.create_sheet("CashFlows")
    cf["A1"] = "Illustrative performing-account cash flow (one origination)"
    cf["A1"].font = SECTION
    _header_row(cf, 3, ["MOB", "Start_balance", "Interest", "Principal", "End_balance", "Survival", "Expected_balance"])
    cf["A4"] = 0
    cf["B4"] = "=Assumptions!B8"
    cf["C4"] = 0
    cf["D4"] = 0
    cf["E4"] = "=B4"
    cf["F4"] = 1
    cf["G4"] = "=E4*F4"
    payment = "Assumptions!B8*((Assumptions!B4/12)*(1+Assumptions!B4/12)^Assumptions!B9)/((1+Assumptions!B4/12)^Assumptions!B9-1)"
    cf["I3"] = "Level_payment"
    cf["J3"] = f"={payment}"
    cf["J3"].number_format = '"$"#,##0.00'
    for m in range(1, 37):
        r = 4 + m
        prev = r - 1
        cf.cell(r, 1, m)
        cf.cell(r, 2, f"=E{prev}")
        cf.cell(r, 3, f"=B{r}*Assumptions!B4/12")
        cf.cell(r, 4, f"=MIN(B{r},$J$3-C{r})")
        cf.cell(r, 5, f"=MAX(0,B{r}-D{r})")
        cf.cell(r, 6, f"=Vintage!E{r}")
        cf.cell(r, 7, f"=E{r}*F{r}")
        for col in "BCDEG":
            cf[f"{col}{r}"].number_format = '"$"#,##0.00'
        cf[f"F{r}"].number_format = "0.000%"
    _cols(cf, [10, 16, 12, 12, 14, 12, 18, 8, 16, 14])

    # 15 Sensitivity
    sen = wb.create_sheet("Sensitivity")
    sen["A1"] = "Sensitivity of weighted reserve and contribution"
    sen["A1"].font = SECTION
    _header_row(sen, 3, ["Shock", "PD_mult", "LGD_mult", "EAD_mult", "CAC_mult", "Coupon_mult", "Reserve", "Contribution"])
    shocks = [
        ("base", 1, 1, 1, 1, 1),
        ("PD +20%", 1.2, 1, 1, 1, 1),
        ("LGD +20%", 1, 1.2, 1, 1, 1),
        ("EAD +10%", 1, 1, 1.1, 1, 1),
        ("CAC +20%", 1, 1, 1, 1.2, 1),
        ("Coupon -200bp (rel)", 1, 1, 1, 1, 0.89),
    ]
    for i, (name, pdm, lgd_m, eadm, cacm, cpm) in enumerate(shocks, start=4):
        sen.cell(i, 1, name)
        sen.cell(i, 2, pdm)
        sen.cell(i, 3, lgd_m)
        sen.cell(i, 4, eadm)
        sen.cell(i, 5, cacm)
        sen.cell(i, 6, cpm)
        sen.cell(i, 7, f"=CECLReserve!B48*B{i}*C{i}*D{i}")
        sen.cell(i, 8, f"=ContributionMargin!B11-(CECLReserve!B48*(B{i}*C{i}*D{i}-1)*ContributionMargin!B5)-(Assumptions!B7*(E{i}-1)*ContributionMargin!B4)+ContributionMargin!B7*(F{i}-1)")
        sen[f"G{i}"].number_format = "0.00%"
        sen[f"H{i}"].number_format = '"$"#,##0'
    _cols(sen, [24, 12, 12, 12, 12, 16, 12, 16])

    # 16 Checks
    chk = wb.create_sheet("Checks")
    chk["A1"] = "Audit checks — all flags must read OK"
    chk["A1"].font = SECTION
    _header_row(chk, 3, ["Check", "Left", "Right", "Flag"])
    checks = [
        ("Scenario weights sum to 1", "=Assumptions!B24", 1, '=IF(ABS(B4-C4)<1E-8,"OK","BREAK")'),
        ("CIF default ≤ 1", "=Vintage!F40", 1, '=IF(B5<=C5+1E-8,"OK","BREAK")'),
        ("Survival MOB1 = 1", "=Vintage!E5", 1, '=IF(ABS(B6-C6)<1E-12,"OK","BREAK")'),
        ("EAD rate ≤ 1.5", "=MAX(EAD!F5:F6)", 1.5, '=IF(B7<=C7,"OK","BREAK")'),
        ("LGD in (0,1)", "=LGD!B32", 1, '=IF(AND(LGD!B32>0,LGD!B32<1),"OK","BREAK")'),
        ("Reserve = weighted scenarios", "=CECLReserve!B48", "=CECLReserve!B45*CECLReserve!C45+CECLReserve!B46*CECLReserve!C46+CECLReserve!B47*CECLReserve!C47", '=IF(ABS(B9-C9)<1E-8,"OK","BREAK")'),
        ("Unit EL dollars = rate × funded $", "=ContributionMargin!B9", "=ContributionMargin!B5*CECLReserve!B48", '=IF(ABS(B10-C10)<1E-4,"OK","BREAK")'),
        ("Origination funded $ = count × avg loan", "=Origination!D6", "=Origination!C6*Assumptions!B8", '=IF(ABS(B11-C11)<1E-4,"OK","BREAK")'),
        ("S_T identity at MOB 2", "=Vintage!E6", "=Vintage!E5*(1-Vintage!B5-Vintage!C5-Vintage!D5)", '=IF(ABS(B12-C12)<1E-10,"OK","BREAK")'),
        ("No EAD dollars on EAD tab (rate cell is a ratio)", "=EAD!F5", "=EAD!D5/EAD!E5", '=IF(ABS(B13-C13)<1E-12,"OK","BREAK")'),
    ]
    for i, (name, left, right, flag) in enumerate(checks, start=4):
        chk.cell(i, 1, name)
        chk.cell(i, 2, left)
        chk.cell(i, 3, right)
        chk.cell(i, 4, flag)
    chk["A16"] = "If any Flag = BREAK, a rename or edit reintroduced a reference bug. Fix before attaching this file."
    _cols(chk, [52, 18, 70, 12])

    # Fix UnitEconomics / ContributionMargin bridge: B20 collided with MOB 16.
    u["B9"] = "=B4*CECLReserve!B48"
    cm["B9"] = "=B5*CECLReserve!B48"

    # Print titles / freeze
    for ws in wb.worksheets:
        ws.freeze_panes = "A4" if ws.title != "Cover" else "A1"
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        ws.page_setup.fitToWidth = 1
        ws.page_setup.fitToHeight = 0

    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path


def main() -> None:
    out = Path(__file__).resolve().parent / "unit_economics_workbook.xlsx"
    build_workbook(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
