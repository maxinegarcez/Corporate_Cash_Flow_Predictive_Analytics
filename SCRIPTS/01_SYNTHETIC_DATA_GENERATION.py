# -*- coding: utf-8 -*-
# =============================================================================
# PROJECT     : Corporate Cash Flow & Predictive Analytics
# MODULE      : 01_SYNTHETIC_DATA_GENERATION
# AUTHOR      : Maxine Garcez, MBA
# INSTITUTION : USP/ESALQ
# PROGRAM     : MBA Data Science & Analytics
# VERSION     : 1.0.0
# DATE        : 2026-12-29
# ENVIRONMENT : Windows | Python | Spyder
#
# OBJECTIVE:
# Generate synthetic, relational accounting and treasury data for a direct
# corporate cash flow model, daily cash positioning, budgeting and later
# predictive analytics. No external data or macroeconomic API is used.
#
# INPUT: Reproducible synthetic assumptions and local project configuration.
# OUTPUT: 20 CSV datasets in a versioned DATA/RAW run directory and audit logs.
#
# BUSINESS RULES:
# - Three companies, two business units per company, multiple banks/currencies.
# - Reporting currency BRL; foreign exchange rates are entirely synthetic.
# - Invoice recognition is accrual-based; only settlement produces cash flow.
# - Payment delays, partial payments and unpaid balances are modeled at cutoff.
# - Every cash movement has exactly one corresponding double-entry journal.
# - Amounts are calculated in integer cents; GL is maintained in BRL cents.
# - FX remeasurement is separate from operating/investing/financing cash flow.
# - No transfer between cash accounts is simulated in this version.
# - Interest paid is operating cash flow (explicit managerial policy).
# - Investments are non-cash-equivalent instruments, classified as investing.
# - Inventory uses moving weighted average cost; no negative inventory.
# - Budget is generated from independent planned assumptions, not actuals.
# - Forecast is NOT generated here; future settlement outcomes beyond cutoff
#   are not exported, and must not leak into subsequent model training.
# - As-of-cutoff invoice fields must never be used as historical features;
#   reconstruct earlier snapshots from transaction dates to prevent leakage.
# =============================================================================

# =============================================================================
# 01 - LIBRARY IMPORTS
# =============================================================================
# Standard libraries and validated numerical/data engineering dependencies.
from pathlib import Path
from datetime import datetime
import os
import json
import time
import hashlib
from collections import defaultdict

import numpy as np
import pandas as pd

# =============================================================================
# 02 - PROJECT CONFIGURATION AND SYNTHETIC ASSUMPTIONS
# =============================================================================
# Override CASHFLOW_PROJECT_ROOT only for testing or a different installation.
# Run IDs prevent accidental overwrite of previous datasets.
ROOT = Path(os.environ.get(
    "CASHFLOW_PROJECT_ROOT",
    str(Path(__file__).resolve().parents[1])
))
START = pd.Timestamp("2021-01-01")
END = pd.Timestamp("2025-12-31")
OPEN_DATE = START - pd.Timedelta(days=1)
BUDGET_END = pd.Timestamp("2026-12-31")
SEED = 20261229
RNG = np.random.default_rng(SEED)
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
T0 = time.perf_counter()
DAYS = pd.date_range(START, END, freq="D")
MONTHS = pd.date_range(START, END, freq="MS")
REQUIRED_DIRS = ["DATA/RAW", "LOGS"]
LOG = []
DATA = {}
CHECKS = []

def report(message):
    """Print an execution message and retain it for the audit log."""
    print(message)
    LOG.append(str(message))

def require(condition, description):
    """Record and enforce a mandatory data integrity rule."""
    CHECKS.append({"check": description, "passed": bool(condition)})
    report(f"[{'OK' if condition else 'FAIL'}] {description}")
    if not condition:
        write_log()
        raise RuntimeError(description)

def cents(amount):
    """Convert monetary units to integer cents using nearest-cent rounding."""
    return int(round(float(amount) * 100))

def date(day):
    return pd.Timestamp(day).normalize()

def add(df_name, rows):
    """Materialize one of the twenty relational datasets."""
    DATA[df_name] = pd.DataFrame(rows)
    report(f"{df_name:<30} {len(DATA[df_name]):>10,} rows")

def write_log():
    if (ROOT / "LOGS").is_dir():
        (ROOT / "LOGS" / f"01_SYNTHETIC_DATA_GENERATION_{RUN_ID}.txt").write_text(
            "\n".join(LOG), encoding="utf-8")

# =============================================================================
# 03 - DIMENSIONS AND ACCOUNTING CLASSIFICATION
# =============================================================================
# Company and business unit keys propagate to every financial transaction.
# Each operating unit owns a BRL and a USD account; no shared bank balances.
ACCOUNTS = {
    "1100": ("Cash and bank", "ASSET", "DEBIT"),
    "1200": ("Accounts receivable", "ASSET", "DEBIT"),
    "1300": ("Inventory", "ASSET", "DEBIT"),
    "1400": ("Financial investments", "ASSET", "DEBIT"),
    "1500": ("Fixed assets", "ASSET", "DEBIT"),
    "1590": ("Accumulated depreciation", "ASSET", "CREDIT"),
    "2100": ("Accounts payable", "LIABILITY", "CREDIT"),
    "2200": ("Payroll payable", "LIABILITY", "CREDIT"),
    "2300": ("Taxes payable", "LIABILITY", "CREDIT"),
    "2400": ("Borrowings", "LIABILITY", "CREDIT"),
    "2500": ("Interest payable", "LIABILITY", "CREDIT"),
    "3100": ("Capital and retained earnings", "EQUITY", "CREDIT"),
    "4100": ("Revenue", "REVENUE", "CREDIT"),
    "4200": ("Other operating income", "REVENUE", "CREDIT"),
    "5100": ("Cost of goods sold", "EXPENSE", "DEBIT"),
    "5200": ("Operating expenses", "EXPENSE", "DEBIT"),
    "5300": ("Payroll expense", "EXPENSE", "DEBIT"),
    "5400": ("Tax expense", "EXPENSE", "DEBIT"),
    "5500": ("Interest expense", "EXPENSE", "DEBIT"),
    "5600": ("FX gain or loss", "P&L", "DEBIT"),
    "5700": ("Depreciation", "EXPENSE", "DEBIT"),
    "5800": ("Gain or loss on asset disposal", "P&L", "DEBIT"),
    "5900": ("Investment income", "REVENUE", "CREDIT"),
}
CATEGORIES = {
    "CUSTOMER_RECEIPTS": ("OPERATING", 1),
    "OTHER_OPERATING_RECEIPTS": ("OPERATING", 1),
    "SUPPLIER_PAYMENTS": ("OPERATING", -1),
    "PAYROLL": ("OPERATING", -1),
    "TAXES": ("OPERATING", -1),
    "INTEREST_PAID": ("OPERATING", -1),
    "CAPEX": ("INVESTING", -1),
    "ASSET_SALE": ("INVESTING", 1),
    "INVESTMENT_APPLICATION": ("INVESTING", -1),
    "INVESTMENT_REDEMPTION": ("INVESTING", 1),
    "DEBT_DRAW": ("FINANCING", 1),
    "DEBT_PRINCIPAL": ("FINANCING", -1),
    "CAPITAL_CONTRIBUTION": ("FINANCING", 1),
    "DIVIDENDS": ("FINANCING", -1),
}
companies = [{"company_id": f"CO{i:02}", "company_name": f"Synthetic Company {i:02}",
              "country": "BR", "reporting_currency": "BRL", "scale": s}
             for i, s in enumerate([1.0, 0.8, 1.25], 1)]
units = []
banks = []
customers = []
suppliers = []
for co in companies:
    cid = co["company_id"]
    for u, name in enumerate(["Commercial", "Industrial"], 1):
        bid = f"{cid}-BU{u:02}"
        units.append({"company_id": cid, "business_unit_id": bid,
                      "business_unit_name": name, "scale": co["scale"] * (1 if u == 1 else 1.15)})
        for currency, bank_name, opening in [
            ("BRL", ["Synthetic Bank A", "Synthetic Bank B"][u-1], 8_000_000),
            ("USD", "Synthetic Bank C", 400_000),
        ]:
            banks.append({"bank_account_id": f"{bid}-{currency}", "company_id": cid,
                          "business_unit_id": bid, "bank_name": bank_name,
                          "currency": currency, "opening_balance_cents": cents(opening * co["scale"])})
        for j in range(1, 31):
            customers.append({"customer_id": f"{bid}-C{j:03}", "company_id": cid,
                              "business_unit_id": bid, "payment_terms_days": int(RNG.choice([15,30,45,60])),
                              "risk_band": str(RNG.choice(["LOW","MEDIUM","HIGH"], p=[.60,.30,.10])),
                              "currency": "USD" if j <= 5 else "BRL"})
        for j in range(1, 16):
            suppliers.append({"supplier_id": f"{bid}-S{j:03}", "company_id": cid,
                              "business_unit_id": bid, "payment_terms_days": int(RNG.choice([15,30,45,60])),
                              "currency": "USD" if j <= 2 else "BRL",
                              "purchase_type": "INVENTORY" if j <= 9 else "OPEX"})
bank_lookup = {b["bank_account_id"]: b for b in banks}

# =============================================================================
# 04 - SYNTHETIC FX RATE GENERATION
# =============================================================================
# Positive bounded stochastic USD/BRL series, with no actual market data.
# Daily rates are defined on calendar days, including weekends.
fx = {}
fx_rows = []
usd = 5.10
for d in pd.date_range(OPEN_DATE, END):
    if d != OPEN_DATE and d.weekday() < 5:
        usd = float(np.clip(usd * np.exp(RNG.normal(0, .003)), 4.0, 7.5))
    for currency, rate in [("BRL", 1.0), ("USD", round(usd, 6))]:
        fx[(d, currency)] = rate
        fx_rows.append({"date": d, "currency": currency, "brl_per_unit": rate,
                        "source": "SYNTHETIC", "is_business_day": d.weekday() < 5})

def brl(local_cents, currency, d):
    return int(round(local_cents * fx[(date(d), currency)]))

# =============================================================================
# 05 - CENTRAL DOUBLE-ENTRY AND CASH MOVEMENT ENGINE
# =============================================================================
# Debit positive, credit negative. All financial source events pass through
# this engine; cash is never booked twice. Cash movements retain local and BRL
# amounts and share the exact journal ID with their corresponding GL entry.
gl = []
cash = []
journal_sequence = 0

def posting(d, unit, source, ref, lines, bank_id=None):
    global journal_sequence
    journal_sequence += 1
    jid = f"J{journal_sequence:09}"
    lines = [(str(a), int(v)) for a, v in lines if v != 0]
    if not lines or sum(v for _, v in lines) != 0:
        raise ValueError(f"Unbalanced journal {source} {ref}: {lines}")
    for line, (account, value) in enumerate(lines, 1):
        gl.append({"journal_id": jid, "line_number": line, "date": date(d),
                   "company_id": unit.split("-BU")[0], "business_unit_id": unit,
                   "source": source, "source_id": ref, "account_code": account,
                   "bank_account_id": bank_id if account == "1100" else None,
                   "debit_brl_cents": max(value, 0), "credit_brl_cents": max(-value, 0),
                   "signed_brl_cents": value})
    return jid

def transfer(d, bank_id, local_amount, category, source, ref, counterpart_lines):
    """Book a signed bank movement and balanced BRL counterpart entries."""
    bank = bank_lookup[bank_id]
    group, sign = CATEGORIES[category]
    local_amount = int(local_amount)
    if local_amount * sign <= 0:
        raise ValueError(f"Invalid movement sign: {category}")
    value = brl(local_amount, bank["currency"], d)
    tid = f"T{len(cash)+1:09}"
    jid = posting(d, bank["business_unit_id"], source, ref,
                  [("1100", value)] + list(counterpart_lines), bank_id)
    cash.append({"transaction_id": tid, "journal_id": jid, "date": date(d),
                 "company_id": bank["company_id"], "business_unit_id": bank["business_unit_id"],
                 "bank_account_id": bank_id, "currency": bank["currency"],
                 "cash_flow_group": group, "cash_flow_category": category,
                 "source": source, "source_id": ref, "amount_local_cents": local_amount,
                 "fx_rate": fx[(date(d), bank["currency"])], "amount_brl_cents": value,
                 "version": "ACTUAL"})
    return tid

def simple_cash(d, bank_id, amount, category, source, ref, account):
    bank = bank_lookup[bank_id]
    return transfer(d, bank_id, amount, category, source, ref,
                    [(account, -brl(amount, bank["currency"], d))])

# Opening balances are equity-funded and are not period cash inflows.
for b in banks:
    value = brl(b["opening_balance_cents"], b["currency"], OPEN_DATE)
    posting(OPEN_DATE, b["business_unit_id"], "OPENING_BALANCE", b["bank_account_id"],
            [("1100", value), ("3100", -value)], b["bank_account_id"])

# =============================================================================
# 06 - COMMERCIAL DOCUMENTS, CREDIT TERMS AND PAYMENT BEHAVIOR
# =============================================================================
# Amounts include deterministic seasonality, nominal growth, risk-linked
# delays and partial settlements. Unobserved post-cutoff payments stay null.
# One row per invoice; installments are stored as separate bank/GL events
# using the same invoice ID. Receipts/payments never create revenue/expense twice.
ar = []
ap = []
inventory_events = []
monthly_revenue = defaultdict(int)

def invoice(kind, partner, d, local_amount):
    is_ar = kind == "AR"
    rows = ar if is_ar else ap
    ref = f"{kind}{len(rows)+1:08}"
    unit = partner["business_unit_id"]
    ccy = partner["currency"]
    bank_id = f"{unit}-{ccy}"
    due = date(d) + pd.Timedelta(days=partner["payment_terms_days"])
    initial_brl = brl(local_amount, ccy, d)
    if is_ar:
        posting(d, unit, kind, ref, [("1200", initial_brl), ("4100", -initial_brl)])
        monthly_revenue[(unit, d.to_period("M"))] += initial_brl
        # COGS will be recognized against inventory in chronological order.
        inventory_events.append((d, 1, unit, ref, initial_brl))
        risk = partner["risk_band"]
        delay_prob = {"LOW": .15, "MEDIUM": .38, "HIGH": .65}[risk]
        partial_prob = {"LOW": .07, "MEDIUM": .18, "HIGH": .35}[risk]
    else:
        expense = "1300" if partner["purchase_type"] == "INVENTORY" else "5200"
        posting(d, unit, kind, ref, [(expense, initial_brl), ("2100", -initial_brl)])
        if expense == "1300":
            inventory_events.append((d, 0, unit, ref, initial_brl))
        delay_prob, partial_prob = .22, .08
    late = RNG.random() < delay_prob
    delay = int(RNG.integers(3, 66)) if late else int(RNG.integers(-5, 3))
    first = max(date(d), due + pd.Timedelta(days=delay))
    schedule = [(first, local_amount)]
    if RNG.random() < partial_prob:
        part = max(1, min(local_amount-1, int(local_amount * RNG.uniform(.35,.75))))
        schedule = [(first, part), (first + pd.Timedelta(days=int(RNG.integers(10,51))), local_amount-part)]
    # Some historical high-risk customers remain unresolved at cutoff.
    if is_ar and partner["risk_band"] == "HIGH" and RNG.random() < .06:
        schedule = schedule[:1] if len(schedule) == 2 else []
    paid_local = 0
    carrying_released = 0
    paid_brl = 0
    last_payment = pd.NaT
    for settlement, part in schedule:
        if settlement > END:
            continue
        actual_brl = brl(part, ccy, settlement)
        # Cumulative rounding ensures fully paid invoices clear exactly.
        new_release = int(round(initial_brl * (paid_local + part) / local_amount))
        released = new_release - carrying_released
        if is_ar:
            counterpart = [("1200", -released), ("5600", released - actual_brl)]
            signed = part
            category = "CUSTOMER_RECEIPTS"
        else:
            counterpart = [("2100", released), ("5600", actual_brl - released)]
            signed = -part
            category = "SUPPLIER_PAYMENTS"
        transfer(settlement, bank_id, signed, category, kind, ref, counterpart)
        carrying_released = new_release
        paid_local += part
        paid_brl += actual_brl
        last_payment = settlement
    status = "PAID" if paid_local == local_amount else ("PARTIAL" if paid_local else "OPEN")
    row = {"invoice_id": ref, "company_id": partner["company_id"], "business_unit_id": unit,
           "bank_account_id": bank_id, "currency": ccy, "issue_date": date(d), "due_date": due,
           "invoice_amount_local_cents": local_amount, "invoice_fx_rate": fx[(date(d), ccy)],
           "invoice_amount_brl_cents": initial_brl, "paid_local_cents_as_of_cutoff": paid_local,
           "paid_brl_cents_as_of_cutoff": paid_brl,
           "outstanding_local_cents_as_of_cutoff": local_amount-paid_local,
           "outstanding_carrying_brl_cents_as_of_cutoff": initial_brl-carrying_released,
           "last_observed_payment_date": last_payment, "status_as_of_cutoff": status,
           "snapshot_date": END}
    if is_ar:
        row.update(customer_id=partner["customer_id"], risk_band_at_issue=partner["risk_band"])
    else:
        row.update(supplier_id=partner["supplier_id"], purchase_type=partner["purchase_type"])
    rows.append(row)

report("=" * 90)
report("CORPORATE CASH FLOW & PREDICTIVE ANALYTICS")
report(f"01 - SYNTHETIC DATA GENERATION | Seed: {SEED} | Run: {RUN_ID}")
report("=" * 90)
require(ROOT.is_dir() and all((ROOT/x).is_dir() for x in REQUIRED_DIRS), "Project root and required directories exist")
report("06 - Commercial document generation")
for u in units:
    unit = u["business_unit_id"]
    cs = [x for x in customers if x["business_unit_id"] == unit]
    ss = [x for x in suppliers if x["business_unit_id"] == unit]
    for m in MONTHS:
        season = 1 + .14 * np.sin(2*np.pi*(m.month-1)/12) + (.24 if m.month == 12 else 0)
        growth = 1.045 ** (m.year-START.year)
        scale = u["scale"] * season * growth
        # About 40 sales and 24 purchase invoices per month per unit.
        for kind, count, partners in [("AR",40,cs), ("AP",24,ss)]:
            for _ in range(count):
                p = partners[int(RNG.integers(len(partners)))]
                d = m + pd.Timedelta(days=int(RNG.integers(0,m.days_in_month)))
                base = 23_000 if kind == "AR" else (27_000 if p["purchase_type"] == "INVENTORY" else 12_000)
                amount = base * scale * RNG.lognormal(0,.38)
                local = cents(amount / fx[(d,p["currency"])])
                invoice(kind,p,d,local)

# =============================================================================
# 07 - INVENTORY AND COST OF GOODS SOLD
# =============================================================================
# A monetary inventory subledger is maintained with synthetic quantities.
# Purchases add stock; sales consume available units at weighted average cost.
# Initial inventory is funded by opening equity. Demand is capped by available
# quantity, with shortages flagged rather than creating negative inventory.
inventory = []
stock = {}
for u in units:
    unit = u["business_unit_id"]
    value = cents(700_000*u["scale"])
    qty = int(round(7000*u["scale"]))
    stock[unit] = [qty,value]
    posting(OPEN_DATE,unit,"OPENING_INVENTORY",unit,[("1300",value),("3100",-value)])
    inventory.append({"movement_id":f"IM{len(inventory)+1:08}","date":OPEN_DATE,
                      "company_id":u["company_id"],"business_unit_id":unit,"source_id":unit,
                      "movement_type":"OPENING","quantity_delta":qty,"value_delta_brl_cents":value,
                      "closing_quantity":qty,"closing_value_brl_cents":value,"unfulfilled_quantity":0})
for d, priority, unit, ref, value in sorted(inventory_events):
    qty, carrying = stock[unit]
    if priority == 0:
        delta_qty = max(1,int(round(value/10000)))
        delta_value = value
        shortage = 0
        typ = "PURCHASE"
    else:
        requested = max(1,int(round(value*.38/10000)))
        sold = min(qty,requested)
        cost = int(round(carrying*sold/qty)) if qty else 0
        delta_qty, delta_value = -sold,-cost
        shortage = requested-sold
        typ = "COGS"
        if cost:
            posting(d,unit,"INVENTORY_COGS",ref,[("5100",cost),("1300",-cost)])
    qty += delta_qty
    carrying += delta_value
    stock[unit] = [qty,carrying]
    inventory.append({"movement_id":f"IM{len(inventory)+1:08}","date":d,
                      "company_id":unit.split("-BU")[0],"business_unit_id":unit,"source_id":ref,
                      "movement_type":typ,"quantity_delta":delta_qty,"value_delta_brl_cents":delta_value,
                      "closing_quantity":qty,"closing_value_brl_cents":carrying,"unfulfilled_quantity":shortage})

# =============================================================================
# 08 - PAYROLL, TAXES AND OTHER OPERATING MOVEMENTS
# =============================================================================
# Monthly accruals are settled separately on predefined dates. Statutory
# amounts and deadlines are illustrative synthetic business rules, not legal
# calculations. Recovery receipts are independent non-trade operating income.
payroll = []
taxes = []
for u in units:
    unit = u["business_unit_id"]
    bank_id = f"{unit}-BRL"
    for m in MONTHS:
        close = m+pd.offsets.MonthEnd(0)
        for name, rows, expense, liability, category, lag, amount in [
            ("PAYROLL",payroll,"5300","2200","PAYROLL",5,
             cents(150_000*u["scale"]*(1.05**(m.year-START.year))*(1.7 if m.month==12 else 1))),
            ("TAX",taxes,"5400","2300","TAXES",18,
             max(1,int(round(monthly_revenue[(unit,m.to_period("M"))]*.075))))]:
            due = close + pd.Timedelta(days=lag)
            ref = f"{name}{len(rows)+1:07}"
            posting(close,unit,name,ref,[(expense,amount),(liability,-amount)])
            paid = due<=END
            if paid:
                simple_cash(due,bank_id,-amount,category,name,ref,liability)
            rows.append({"obligation_id":ref,"company_id":u["company_id"],"business_unit_id":unit,
                         "bank_account_id":bank_id,"currency":"BRL","accrual_date":close,
                         "due_date":due,"amount_brl_cents":amount,
                         "paid_brl_cents_as_of_cutoff":amount if paid else 0,
                         "payment_date":due if paid else pd.NaT,"snapshot_date":END})
        if m.month in [3,9]:
            simple_cash(m+pd.Timedelta(days=10),bank_id,cents(9000*u["scale"]),
                        "OTHER_OPERATING_RECEIPTS","OTHER_INCOME",f"OI-{unit}-{m:%Y%m}","4200")

# =============================================================================
# 09 - CAPEX, DEPRECIATION AND ASSET DISPOSAL
# =============================================================================
# Asset additions are investing outflows. Straight-line depreciation is a
# non-cash GL entry. One annual asset disposal may generate investing inflow.
capex = []
for u in units:
    unit = u["business_unit_id"]
    bank_id = f"{unit}-BRL"
    for yr in range(START.year,END.year+1):
        acquisition = pd.Timestamp(yr,4,15)
        value = cents(180_000*u["scale"]*1.04**(yr-START.year))
        ref = f"FA{len(capex)+1:06}"
        simple_cash(acquisition,bank_id,-value,"CAPEX","CAPEX",ref,"1500")
        disposal = pd.Timestamp(yr+2,10,15)
        disposal = disposal if disposal<=END else pd.NaT
        accumulated = 0
        for m in pd.date_range(acquisition+pd.offsets.MonthEnd(0), END, freq=pd.offsets.MonthEnd()):
            if not pd.isna(disposal) and m>=disposal:
                break
            dep = min(value-accumulated,int(round(value/60)))
            if dep<=0: break
            posting(m,unit,"DEPRECIATION",ref,[("5700",dep),("1590",-dep)])
            accumulated += dep
        proceeds = 0
        if not pd.isna(disposal):
            proceeds = int(round((value-accumulated)*.82))
            transfer(disposal,bank_id,proceeds,"ASSET_SALE","CAPEX",ref,
                     [("1500",-value),("1590",accumulated),
                      ("5800",value-accumulated-proceeds)])
        capex.append({"asset_id":ref,"company_id":u["company_id"],"business_unit_id":unit,
                      "currency":"BRL","bank_account_id":bank_id,"acquisition_date":acquisition,
                      "acquisition_brl_cents":value,"useful_life_months":60,
                      "depreciation_brl_cents":accumulated,"disposal_date":disposal,
                      "disposal_proceeds_brl_cents":proceeds,
                      "net_book_value_as_of_cutoff_brl_cents":value-accumulated if pd.isna(disposal) else 0,
                      "snapshot_date":END})

# =============================================================================
# 10 - FINANCING, CREDIT FACILITIES AND CAPITAL MOVEMENTS
# =============================================================================
# Fixed-rate synthetic borrowing: equal principal installments, interest
# calculated on outstanding principal and classified as operating cash flow.
# Facility availability equals commitment less outstanding debt at cutoff.
debt = []
facilities = []
for u in units:
    unit = u["business_unit_id"]
    bank_id = f"{unit}-BRL"
    facility = f"CL-{unit}"
    limit = cents(2_500_000*u["scale"])
    outstanding = 0
    for yr in [2021,2023,2025]:
        draw = pd.Timestamp(yr,2,10)
        principal = cents(650_000*u["scale"])
        ref = f"LN-{unit}-{yr}"
        simple_cash(draw,bank_id,principal,"DEBT_DRAW","DEBT",ref,"2400")
        remaining = principal
        debt.append({"loan_id":ref,"facility_id":facility,"company_id":u["company_id"],
                     "business_unit_id":unit,"bank_account_id":bank_id,"currency":"BRL",
                     "event_date":draw,"event_type":"DRAW","scheduled_principal_brl_cents":0,
                     "scheduled_interest_brl_cents":0,"principal_draw_brl_cents":principal,
                     "principal_paid_brl_cents":0,"interest_paid_brl_cents":0,
                     "outstanding_after_event_brl_cents":remaining,"status":"REALIZED"})
        for k in range(1,25):
            maturity = draw+pd.DateOffset(months=k)
            installment = min(remaining,principal//24 if k<24 else remaining)
            interest = int(round(remaining*.011))
            if maturity>END:
                # Contractual schedules are known at origination, not outcomes.
                debt.append({"loan_id":ref,"facility_id":facility,"company_id":u["company_id"],
                             "business_unit_id":unit,"bank_account_id":bank_id,"currency":"BRL",
                             "event_date":maturity,"event_type":"INSTALLMENT",
                             "scheduled_principal_brl_cents":installment,
                             "scheduled_interest_brl_cents":interest,"principal_draw_brl_cents":0,
                             "principal_paid_brl_cents":0,"interest_paid_brl_cents":0,
                             "outstanding_after_event_brl_cents":None,"status":"SCHEDULED"})
                remaining -= installment
                continue
            posting(maturity,unit,"INTEREST_ACCRUAL",ref,[("5500",interest),("2500",-interest)])
            simple_cash(maturity,bank_id,-interest,"INTEREST_PAID","DEBT",ref,"2500")
            simple_cash(maturity,bank_id,-installment,"DEBT_PRINCIPAL","DEBT",ref,"2400")
            remaining -= installment
            debt.append({"loan_id":ref,"facility_id":facility,"company_id":u["company_id"],
                         "business_unit_id":unit,"bank_account_id":bank_id,"currency":"BRL",
                         "event_date":maturity,"event_type":"INSTALLMENT",
                         "scheduled_principal_brl_cents":installment,
                         "scheduled_interest_brl_cents":interest,"principal_draw_brl_cents":0,
                         "principal_paid_brl_cents":installment,"interest_paid_brl_cents":interest,
                         "outstanding_after_event_brl_cents":remaining,"status":"REALIZED"})
    outstanding = sum(x["principal_draw_brl_cents"]-x["principal_paid_brl_cents"]
                      for x in debt if x["facility_id"]==facility)
    facilities.append({"facility_id":facility,"company_id":u["company_id"],"business_unit_id":unit,
                       "bank_account_id":bank_id,"currency":"BRL","commitment_brl_cents":limit,
                       "outstanding_brl_cents_as_of_cutoff":outstanding,
                       "available_brl_cents_as_of_cutoff":limit-outstanding,
                       "monthly_interest_rate":.011,"snapshot_date":END})
    simple_cash(pd.Timestamp("2021-01-15"),bank_id,cents(550_000*u["scale"]),
                "CAPITAL_CONTRIBUTION","EQUITY",f"EQ-{unit}","3100")
    for yr in range(2022,2026):
        simple_cash(pd.Timestamp(yr,11,15),bank_id,-cents(80_000*u["scale"]),
                    "DIVIDENDS","EQUITY",f"DIV-{unit}-{yr}","3100")

# =============================================================================
# 11 - NON-CASH-EQUIVALENT FINANCIAL INVESTMENTS
# =============================================================================
# Instruments mature after four months, are intentionally excluded from
# cash equivalents and generate investing cash flows, including redemption
# yield under the declared managerial classification.
investments = []
for u in units:
    unit = u["business_unit_id"]
    bank_id = f"{unit}-BRL"
    for yr in range(2021,2026):
        for month in [3,10]:
            d = pd.Timestamp(yr,month,12)
            maturity = d+pd.DateOffset(months=4)
            principal = cents(120_000*u["scale"])
            yield_amount = int(round(principal*.032))
            ref = f"INV{len(investments)+1:06}"
            simple_cash(d,bank_id,-principal,"INVESTMENT_APPLICATION","INVESTMENT",ref,"1400")
            redeemed = maturity<=END
            if redeemed:
                transfer(maturity,bank_id,principal+yield_amount,"INVESTMENT_REDEMPTION",
                         "INVESTMENT",ref,[("1400",-principal),("5900",-yield_amount)])
            investments.append({"investment_id":ref,"company_id":u["company_id"],
                                "business_unit_id":unit,"bank_account_id":bank_id,"currency":"BRL",
                                "application_date":d,"contractual_maturity":maturity,
                                "principal_brl_cents":principal,"contractual_yield_brl_cents":yield_amount,
                                "redemption_date":maturity if redeemed else pd.NaT,
                                "redemption_brl_cents_as_of_cutoff":principal+yield_amount if redeemed else 0,
                                "cash_equivalent":False,"snapshot_date":END})

# =============================================================================
# 12 - DAILY BANK POSITION AND FX REMEASUREMENT
# =============================================================================
# Daily cash rolls forward in native currency, and reporting BRL is translated
# at each day's closing FX. Separate FX effect bridges opening BRL to closing
# BRL exactly, including cent-rounding. FX effect is not a bank transaction.
positions = []
flows = defaultdict(lambda:[0,0])
for t in cash:
    key = (t["bank_account_id"],t["date"])
    flows[key][0] += t["amount_local_cents"]
    flows[key][1] += t["amount_brl_cents"]
for bank in banks:
    bid, ccy, unit = bank["bank_account_id"],bank["currency"],bank["business_unit_id"]
    opening = bank["opening_balance_cents"]
    opening_brl = brl(opening,ccy,OPEN_DATE)
    for d in DAYS:
        local_flow, brl_flow = flows[(bid,d)]
        closing = opening+local_flow
        closing_brl = brl(closing,ccy,d)
        fx_effect = closing_brl-opening_brl-brl_flow
        if fx_effect:
            posting(d,unit,"BANK_FX_REMEASUREMENT",f"{bid}-{d:%Y%m%d}",
                    [("1100",fx_effect),("5600",-fx_effect)],bid)
        positions.append({"date":d,"company_id":bank["company_id"],"business_unit_id":unit,
                          "bank_account_id":bid,"currency":ccy,"opening_local_cents":opening,
                          "net_movement_local_cents":local_flow,"closing_local_cents":closing,
                          "opening_brl_cents":opening_brl,"net_movement_brl_cents":brl_flow,
                          "fx_effect_brl_cents":fx_effect,"closing_brl_cents":closing_brl,
                          "closing_fx_rate":fx[(d,ccy)],"version":"ACTUAL"})
        opening, opening_brl = closing, closing_brl

# =============================================================================
# 13 - INDEPENDENT FINANCIAL BUDGET
# =============================================================================
# Monthly planned direct cash flows for 2021-2026. Assumptions are fixed
# ex ante; neither historical actual results nor future FX rates are used.
# Values are reporting BRL and allocated to bank/currency; budget FX is fixed.
budget = []
base_plan = {"CUSTOMER_RECEIPTS":930000,"OTHER_OPERATING_RECEIPTS":1500,
             "SUPPLIER_PAYMENTS":-490000,"PAYROLL":-155000,"TAXES":-70000,
             "INTEREST_PAID":-4500,"CAPEX":-15000,"ASSET_SALE":4000,
             "INVESTMENT_APPLICATION":-20000,"INVESTMENT_REDEMPTION":20500,
             "DEBT_DRAW":25000,"DEBT_PRINCIPAL":-27000,
             "CAPITAL_CONTRIBUTION":0,"DIVIDENDS":-6500}
for u in units:
    for m in pd.date_range(START,BUDGET_END,freq="MS"):
        season = 1+.12*np.sin(2*np.pi*(m.month-1)/12)+(.20 if m.month==12 else 0)
        growth = 1.04**(m.year-START.year)
        for category, base in base_plan.items():
            group, sign = CATEGORIES[category]
            season_factor = season if category in ["CUSTOMER_RECEIPTS","SUPPLIER_PAYMENTS","TAXES"] else (1.7 if category=="PAYROLL" and m.month==12 else 1)
            total = cents(base*u["scale"]*growth*season_factor)
            allocation = .16 if category=="CUSTOMER_RECEIPTS" else (.13 if category=="SUPPLIER_PAYMENTS" else 0)
            usd_part = round(total*allocation)
            for ccy, value in [("BRL",total-usd_part),("USD",usd_part)]:
                if not value: continue
                budget.append({"budget_id":f"B{len(budget)+1:07}","period":m,
                               "approved_date":pd.Timestamp(m.year-1,12,15),
                               "company_id":u["company_id"],"business_unit_id":u["business_unit_id"],
                               "bank_account_id":f"{u['business_unit_id']}-{ccy}","currency":ccy,
                               "cash_flow_group":group,"cash_flow_category":category,
                               "budget_fx_rate":1.0 if ccy=="BRL" else 5.10,
                               "amount_brl_cents":value,"version":"BUDGET"})

# =============================================================================
# 14 - MATERIALIZE THE TWENTY RELATIONAL DATASETS
# =============================================================================
# CSV is portable, lightweight and directly compatible with pandas, Spyder,
# Power BI and Excel. Monetary column suffix '_cents' explicitly denotes
# minor units; divide by 100 for currency-unit presentation.
report("\n14 - DATASET INVENTORY")
add("01_company_master",companies)
add("02_business_unit_master",units)
add("03_bank_account_master",banks)
add("04_chart_of_accounts",[{"account_code":a,"account_name":v[0],"account_type":v[1],
                             "normal_balance":v[2]} for a,v in ACCOUNTS.items()])
add("05_customer_master",customers)
add("06_supplier_master",suppliers)
add("07_accounts_receivable",ar)
add("08_accounts_payable",ap)
add("09_payroll",payroll)
add("10_tax_obligations",taxes)
add("11_capex",capex)
add("12_debt_financing",debt)
add("13_financial_investments",investments)
add("14_fx_rates",fx_rows)
add("15_bank_transactions",cash)
add("16_bank_balances",positions)
add("17_general_ledger",gl)
add("18_inventory",inventory)
add("19_budget",budget)
add("20_credit_facilities",facilities)

# =============================================================================
# 15 - MANDATORY BUSINESS AND ACCOUNTING VALIDATIONS
# =============================================================================
# Fail before publishing if any key reconciliation or cutoff rule fails.
report("\n15 - BUSINESS RULE VALIDATION")
require(len(DATA)==20,"Exactly 20 datasets generated")
g = DATA["17_general_ledger"]
t = DATA["15_bank_transactions"]
p = DATA["16_bank_balances"]
a = DATA["07_accounts_receivable"]
s = DATA["08_accounts_payable"]
i = DATA["18_inventory"]
require(g.groupby("journal_id")["signed_brl_cents"].sum().eq(0).all(),"Every journal balances in BRL cents")
require(g.set_index(["journal_id","line_number"]).index.is_unique,"Unique journal line keys")
require(g.account_code.isin(ACCOUNTS).all(),"Every GL account is valid")
require(t.transaction_id.is_unique and t.journal_id.is_unique,"Cash transaction and journal keys are unique")
require(t.date.between(START,END).all(),"Actual cash movement dates respect historical cutoff")
require(t.bank_account_id.isin(bank_lookup).all(),"Bank foreign keys exist")
require(a.customer_id.isin(DATA["05_customer_master"].customer_id).all(),"AR customer foreign keys exist")
require(s.supplier_id.isin(DATA["06_supplier_master"].supplier_id).all(),"AP supplier foreign keys exist")
require(a.invoice_id.is_unique and s.invoice_id.is_unique,"Unique commercial invoice identifiers")
cash_gl = g[g.account_code=="1100"].groupby("journal_id").signed_brl_cents.sum()
require(t.set_index("journal_id").amount_brl_cents.eq(cash_gl.reindex(t.journal_id).to_numpy()).all(),"Every bank movement equals its GL cash posting")
require((p.opening_local_cents+p.net_movement_local_cents==p.closing_local_cents).all(),"Daily local cash rolls forward")
require((p.opening_brl_cents+p.net_movement_brl_cents+p.fx_effect_brl_cents==p.closing_brl_cents).all(),"Daily BRL cash rolls forward including FX")
require(len(p)==len(DAYS)*len(banks) and not p.duplicated(["bank_account_id","date"]).any(),"All bank-account dates are complete and unique")
p = p.sort_values(["bank_account_id","date"])
for c in ["local","brl"]:
    prior = p.groupby("bank_account_id")[f"closing_{c}_cents"].shift()
    require(p.loc[prior.notna(),f"opening_{c}_cents"].eq(prior.dropna()).all(),f"Closing-to-opening continuity ({c})")
closing_position = p[p.date==END].set_index("bank_account_id").closing_brl_cents.sort_index()
closing_gl = g[g.account_code=="1100"].groupby("bank_account_id").signed_brl_cents.sum().sort_index()
require(closing_position.equals(closing_gl),"Closing bank position reconciles to GL cash by bank")
for frame, source, account, sign in [(a,"AR","1200",1),(s,"AP","2100",-1)]:
    require((frame.invoice_amount_local_cents==frame.paid_local_cents_as_of_cutoff+frame.outstanding_local_cents_as_of_cutoff).all(),f"{source} local invoice reconciliations")
    require(frame.outstanding_local_cents_as_of_cutoff.ge(0).all(),f"{source} no overpayment")
    require(frame.last_observed_payment_date.dropna().le(END).all(),f"{source} no observed settlement beyond cutoff")
    paid = (t[t.source==source].groupby("source_id").amount_local_cents.sum()*sign).reindex(frame.invoice_id,fill_value=0)
    require(np.array_equal(paid.to_numpy(),frame.paid_local_cents_as_of_cutoff.to_numpy()),f"{source} settlement links to bank transactions")
    ledger = (g[g.account_code==account].groupby("business_unit_id").signed_brl_cents.sum()*sign).sort_index()
    subledger = frame.groupby("business_unit_id").outstanding_carrying_brl_cents_as_of_cutoff.sum().sort_index()
    require(ledger.equals(subledger),f"{source} outstanding carrying values reconcile to GL")
require(i.closing_quantity.ge(0).all() and i.closing_value_brl_cents.ge(0).all(),"Inventory never becomes negative")
inventory_gl = g[g.account_code=="1300"].groupby("business_unit_id").signed_brl_cents.sum().sort_index()
inventory_sub = i.groupby("business_unit_id").value_delta_brl_cents.sum().sort_index()
require(inventory_gl.equals(inventory_sub),"Inventory subledger reconciles to GL")
require(DATA["20_credit_facilities"].available_brl_cents_as_of_cutoff.ge(0).all(),"Credit commitments cover outstanding debt")
require(int(DATA["20_credit_facilities"].outstanding_brl_cents_as_of_cutoff.sum()) == -int(g.loc[g.account_code=="2400","signed_brl_cents"].sum()),"Debt outstanding reconciles to GL")
for name, account in [("09_payroll","2200"),("10_tax_obligations","2300")]:
    obligations = DATA[name]
    outstanding = (obligations.amount_brl_cents-obligations.paid_brl_cents_as_of_cutoff).sum()
    require(outstanding == -g.loc[g.account_code==account,"signed_brl_cents"].sum(),f"{name} unpaid balance reconciles to GL")
asset_value = DATA["11_capex"].net_book_value_as_of_cutoff_brl_cents.sum()
require(asset_value==g.loc[g.account_code.isin(["1500","1590"]),"signed_brl_cents"].sum(),"Fixed asset net book value reconciles to GL")
inv = DATA["13_financial_investments"]
invested = inv.loc[inv.redemption_date.isna(),"principal_brl_cents"].sum()
require(invested==g.loc[g.account_code=="1400","signed_brl_cents"].sum(),"Outstanding financial investments reconcile to GL")
require(g.loc[g.account_code=="2500","signed_brl_cents"].sum()==0,"Interest payable clears on observed settlement")
daily_cash = t.groupby(["bank_account_id","date"]).amount_brl_cents.sum()
daily_pos = p.set_index(["bank_account_id","date"]).net_movement_brl_cents
require(daily_pos.equals(daily_cash.reindex(daily_pos.index,fill_value=0)),"Bank daily movements reconcile to transaction detail")
require(t.apply(lambda r: r.amount_local_cents*CATEGORIES[r.cash_flow_category][1]>0,axis=1).all(),"Cash movement signs follow direct-method classifications")
require(p.closing_local_cents.ge(0).all(),"No negative closing bank balances in base simulation")
require(g.date.le(END).all(),"No realized journal entries after historical cutoff")
require(DATA["19_budget"].approved_date.lt(DATA["19_budget"].period).all(),"Budget approved before its planned period")
require(i.unfulfilled_quantity.sum()==0,"All modeled inventory demand fulfilled")
# AR/AP foreign-currency outstanding is historical carrying value, not
# closing-rate revalued. This is a simplified management ledger, not IFRS.
report("NOTE: Open foreign-currency AR/AP carrying values are not remeasured at period end.")

# =============================================================================
# 16 - VERSIONED EXPORT AND AUDIT MANIFEST
# =============================================================================
# Write a new immutable run directory, never overwrite previous datasets.
# The manifest records seed, assumptions, row counts and file checksums.
# A run is marked COMPLETE only after every CSV has been written.
report("\n16 - EXPORT")
run_dir = ROOT / "DATA" / "RAW" / f"RUN_{RUN_ID}"
run_dir.mkdir(parents=False,exist_ok=False)
manifest = {"module":"01_SYNTHETIC_DATA_GENERATION","version":"1.0.0",
            "run_id":RUN_ID,"status":"COMPLETE","seed":SEED,
            "historical_start":str(START.date()),"historical_end":str(END.date()),
            "opening_date":str(OPEN_DATE.date()),"budget_end":str(BUDGET_END.date()),
            "reporting_currency":"BRL","monetary_unit":"integer cents",
            "data_source":"100% synthetic","files":[],"checks":CHECKS,
            "limitations":["Management ledger, not statutory accounting",
                           "Open foreign currency AR/AP not remeasured at cutoff",
                           "No withholding or statutory tax calculation",
                           "No intra-account or intercompany transfers",
                           "No forecasts or optimization generated in module 01"]}
for name, frame in DATA.items():
    path = run_dir / f"{name}.csv"
    frame.to_csv(path,index=False,encoding="utf-8",date_format="%Y-%m-%d")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest["files"].append({"file":path.name,"rows":len(frame),"sha256":digest})
    report(f"[SAVED] {path.name}")

(run_dir/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")

# =============================================================================
# 17 - EXECUTION SUMMARY
# =============================================================================
# Present consolidated counts and location for the next pipeline stage.
report("\n"+"="*90)
report("01 - SYNTHETIC DATA GENERATION | COMPLETE")
report(f"Run ID                : {RUN_ID}")
report(f"Datasets              : {len(DATA)}")
report(f"Total records         : {sum(map(len,DATA.values())):,}")
report(f"Companies             : {len(companies)}")
report(f"Business units        : {len(units)}")
report(f"Bank accounts         : {len(banks)}")
report(f"Cash transactions     : {len(t):,}")
report(f"GL lines              : {len(g):,}")
report(f"Validation checks     : {len(CHECKS)} / {len(CHECKS)} passed")
report(f"Closing cash (BRL)    : {closing_position.sum()/100:,.2f}")
report(f"Output directory      : {run_dir}")
report(f"Execution seconds     : {time.perf_counter()-T0:.2f}")
report("="*90)
write_log()

# =============================================================================
# END OF MODULE
# =============================================================================
