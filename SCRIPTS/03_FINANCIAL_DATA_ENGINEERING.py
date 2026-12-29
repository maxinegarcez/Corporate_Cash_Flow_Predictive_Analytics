# -*- coding: utf-8 -*-
# =============================================================================
# PROJECT     : Corporate Cash Flow & Predictive Analytics
# MODULE      : 03_FINANCIAL_DATA_ENGINEERING
# AUTHOR      : Maxine Garcez, MBA
# INSTITUTION : USP/ESALQ
# PROGRAM     : MBA Data Science & Analytics
# VERSION     : 1.0.0
# DATE        : 2026-12-29
# ENVIRONMENT : Windows | Python | Spyder
#
# OBJECTIVE:
# Transform audited synthetic financial data into a reproducible dimensional
# analytical model for treasury, direct cash flow, FP&A and future forecasting.
#
# INPUT:
#   - Twenty immutable Module 01 CSVs and their source manifest.
#   - Module 02 audit report matching the exact source manifest.
#
# OUTPUT:
#   - Conformed dimensions and granular facts (CSV).
#   - Monthly Actual vs Budget comparison at a common grain.
#   - Monthly bank position bridge with separate FX effects.
#   - AR/AP settlement bridge, data dictionary, model relationships,
#     engineering control report, manifest and audit log.
#
# BUSINESS RULES:
#   - BRL reporting; BRL and USD transactional currencies are approved.
#   - FX rates are synthetic. No external or macroeconomic data is introduced.
#   - Actuals remain daily/transactional; Budget remains monthly.
#   - Actuals beyond the observation cutoff are unavailable, never zero.
#   - Within an observed complete period, missing cash activity means zero.
#   - Actual and Budget are comparable in BRL cents, not native currency.
#   - Bank balances are semi-additive (do not sum daily closing balances).
#   - FX remeasurement is distinct from operating/investing/financing flows.
#   - Snapshot fields at cutoff are not historical point-in-time features.
#   - Settlement bridge is an alternative view of a subset of bank movements;
#     never add its amounts to the original cash-transaction fact.
#   - No forecast is invented at the engineering stage.
# =============================================================================

# =============================================================================
# 01 - LIBRARY IMPORTS
# =============================================================================
from pathlib import Path
from datetime import datetime
import os
import json
import hashlib
import time
import traceback
import re

import numpy as np
import pandas as pd

# =============================================================================
# 02 - CENTRALIZED CONFIGURATION
# =============================================================================
# An optional source/audit override accepts exact directory basenames. The
# default follows the latest complete raw run and latest audit for that run.
ROOT = Path(os.environ.get(
    "CASHFLOW_PROJECT_ROOT",
    str(Path(__file__).resolve().parents[1])
))
SOURCE_OVERRIDE = os.environ.get("CASHFLOW_SOURCE_RUN", "").strip()
AUDIT_OVERRIDE = os.environ.get("CASHFLOW_AUDIT_RUN", "").strip()
APPROVED_TRANSACTION_CURRENCIES = {"BRL", "USD"}
# The user explicitly confirmed that the original multicurrency design is
# approved. Accept ONLY the known legacy domestic-only policy warning, not
# arbitrary audit warnings. A recent PASSED audit is preferred if available.
ACCEPT_LEGACY_DOMESTIC_SCOPE_WARNING = True
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
T0 = time.perf_counter()

SOURCES = {
    "01_company_master": "dim_company",
    "02_business_unit_master": "dim_business_unit",
    "03_bank_account_master": "dim_bank_account",
    "04_chart_of_accounts": "dim_gl_account",
    "05_customer_master": "dim_customer",
    "06_supplier_master": "dim_supplier",
    "07_accounts_receivable": "fact_accounts_receivable_snapshot",
    "08_accounts_payable": "fact_accounts_payable_snapshot",
    "09_payroll": "fact_payroll_obligation",
    "10_tax_obligations": "fact_tax_obligation",
    "11_capex": "fact_fixed_asset",
    "12_debt_financing": "fact_debt_event",
    "13_financial_investments": "fact_investment",
    "14_fx_rates": "fact_fx_rate",
    "15_bank_transactions": "fact_bank_transaction",
    "16_bank_balances": "fact_bank_balance_daily",
    "17_general_ledger": "fact_general_ledger",
    "18_inventory": "fact_inventory_movement",
    "19_budget": "fact_budget_monthly",
    "20_credit_facilities": "fact_credit_facility_snapshot",
}

CATEGORIES = {
    "CUSTOMER_RECEIPTS": ("OPERATING", 1, 10),
    "OTHER_OPERATING_RECEIPTS": ("OPERATING", 1, 20),
    "SUPPLIER_PAYMENTS": ("OPERATING", -1, 30),
    "PAYROLL": ("OPERATING", -1, 40),
    "TAXES": ("OPERATING", -1, 50),
    "INTEREST_PAID": ("OPERATING", -1, 60),
    "ASSET_SALE": ("INVESTING", 1, 70),
    "INVESTMENT_REDEMPTION": ("INVESTING", 1, 80),
    "CAPEX": ("INVESTING", -1, 90),
    "INVESTMENT_APPLICATION": ("INVESTING", -1, 100),
    "DEBT_DRAW": ("FINANCING", 1, 110),
    "CAPITAL_CONTRIBUTION": ("FINANCING", 1, 120),
    "DEBT_PRINCIPAL": ("FINANCING", -1, 130),
    "DIVIDENDS": ("FINANCING", -1, 140),
}
KEYS = {
    "dim_company": ["company_id"],
    "dim_business_unit": ["business_unit_id"],
    "dim_bank_account": ["bank_account_id"],
    "dim_gl_account": ["account_code"],
    "dim_customer": ["customer_id"],
    "dim_supplier": ["supplier_id"],
    "fact_accounts_receivable_snapshot": ["invoice_id"],
    "fact_accounts_payable_snapshot": ["invoice_id"],
    "fact_payroll_obligation": ["obligation_id"],
    "fact_tax_obligation": ["obligation_id"],
    "fact_fixed_asset": ["asset_id"],
    "fact_debt_event": ["loan_id","event_date","event_type"],
    "fact_investment": ["investment_id"],
    "fact_fx_rate": ["date","currency"],
    "fact_bank_transaction": ["transaction_id"],
    "fact_bank_balance_daily": ["bank_account_id","date"],
    "fact_general_ledger": ["journal_id","line_number"],
    "fact_inventory_movement": ["movement_id"],
    "fact_budget_monthly": ["budget_id"],
    "fact_credit_facility_snapshot": ["facility_id"],
    "dim_date": ["date_key"],
    "dim_month": ["month_key"],
    "dim_currency": ["currency"],
    "dim_cash_flow_category": ["cash_flow_category"],
    "fact_ar_ap_settlement_bridge": ["transaction_id"],
    "fact_cash_flow_monthly_comparison": ["month_key","bank_account_id","cash_flow_category"],
    "fact_bank_position_monthly": ["month_key","bank_account_id"],
}
INTEGER_FIELDS = {"line_number","payment_terms_days","useful_life_months",
                  "quantity_delta","closing_quantity","unfulfilled_quantity"}
REAL_FIELDS = {"scale","brl_per_unit","invoice_fx_rate","fx_rate","closing_fx_rate",
               "budget_fx_rate","monthly_interest_rate"}
BOOL_FIELDS = {"cash_equivalent","is_business_day"}

# =============================================================================
# 03 - ETL CONTROL AND HASH FUNCTIONS
# =============================================================================
# Controls are explicit. No failed critical control is converted to a success.
LOG = []
CHECKS = []
RAW = {}
TABLES = {}
RELATIONSHIPS = []
DICTIONARY = []
SOURCE_DIR = None
AUDIT_DIR = None
OUTPUT_DIR = None

def report(message=""):
    print(message)
    LOG.append(str(message))

def check(condition, description, section="GENERAL"):
    passed = bool(condition)
    CHECKS.append({"section":section,"control":description,"status":"PASS" if passed else "FAIL"})
    report(f"[{'PASS' if passed else 'FAIL'}] {description}")
    if not passed:
        raise RuntimeError(description)

def sha256(path):
    digest=hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda:handle.read(1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def date_field(c):
    return c in {"date","period","contractual_maturity"} or c.endswith("_date")

def verify_equal(left,right,description,section="RECONCILIATION"):
    """Compare labeled series without silently replacing missing keys."""
    a,b=left.align(right,join="outer")
    check(a.notna().all() and b.notna().all() and a.eq(b).all(),description,section)

def to_date_key(series):
    return pd.to_numeric(series.dt.strftime("%Y%m%d"),errors="coerce").astype("Int64")

def to_month_key(series):
    return pd.to_numeric(series.dt.strftime("%Y%m"),errors="coerce").astype("Int64")

# =============================================================================
# 04 - APPROVED SOURCE AND AUDIT DISCOVERY
# =============================================================================
# Latest complete raw source must be supported by the latest corresponding
# Module 02 audit. A newer failed audit is never ignored for an older pass.
# A source manifest and every CSV are hashed again before loading.
def select_source():
    base=ROOT/"DATA"/"RAW"
    check(base.is_dir(),"Raw data directory exists","SOURCE")
    directories=sorted((p for p in base.glob("RUN_*") if p.is_dir()),reverse=True)
    if SOURCE_OVERRIDE:
        check(bool(re.fullmatch(r"RUN_\d{8}_\d{6}_\d{6}",SOURCE_OVERRIDE)),"Source override format","SOURCE")
        directories=[base/SOURCE_OVERRIDE]
    for directory in directories:
        path=directory/"manifest.json"
        if not path.is_file():
            report(f"[INFO] Ignored incomplete run without manifest: {directory.name}")
            continue
        # A manifest that exists but cannot be parsed is a hard failure.
        manifest=read_json(path)
        if manifest.get("status")=="COMPLETE":
            check(manifest.get("module")=="01_SYNTHETIC_DATA_GENERATION","Correct source module","SOURCE")
            check(directory.name=="RUN_"+manifest.get("run_id",""),"Source run ID matches directory","SOURCE")
            return directory,manifest
        report(f"[INFO] Ignored incomplete run: {directory.name}")
    raise RuntimeError("No completed Module 01 run found.")

def select_audit(source):
    base=ROOT/"OUTPUT"/"REPORTS"/"DATA_QUALITY"
    check(base.is_dir(),"Module 02 report directory exists","AUDIT")
    directories=sorted((p for p in base.glob("AUDIT_*") if p.is_dir()),reverse=True)
    if AUDIT_OVERRIDE:
        check(bool(re.fullmatch(r"AUDIT_\d{8}_\d{6}_\d{6}",AUDIT_OVERRIDE)),"Audit override format","AUDIT")
        directories=[base/AUDIT_OVERRIDE]
    for directory in directories:
        path=directory/"audit_manifest.json"
        if not path.is_file():
            continue
        audit=read_json(path)
        if audit.get("source_run")!=source.name:
            continue
        check(audit.get("module")=="02_DATA_QUALITY_VALIDATION","Correct audit module","AUDIT")
        check(directory.name=="AUDIT_"+audit.get("audit_run_id",""),"Audit ID matches directory","AUDIT")
        check(audit.get("source_manifest_sha256")==sha256(source/"manifest.json"),"Audit matches current source manifest hash","AUDIT")
        check(audit.get("critical_checks_passed") is True and audit.get("counts",{}).get("FAIL",0)==0,
              "Module 02 critical checks passed","AUDIT")
        check(audit.get("datasets_loaded")==20,"Audit covered all twenty datasets","AUDIT")
        audit_status=audit.get("status")
        if audit_status=="PASSED_WITH_REVIEW" and ACCEPT_LEGACY_DOMESTIC_SCOPE_WARNING:
            review_path=directory/"01_validation_checks.csv"
            check(review_path.is_file(),"Legacy audit review evidence exists","AUDIT")
            controls=pd.read_csv(review_path,dtype=str,keep_default_na=False)
            review=controls[controls.status.eq("REVIEW")]
            check(len(review)==1 and review.control.iloc[0]=="Domestic-only currency scope (BRL accounts only)"
                  and audit.get("domestic_only_policy") is True
                  and set(audit.get("currencies_found",[])).issubset(APPROVED_TRANSACTION_CURRENCIES),
                  "Only legacy BRL-only scope warning is present; multicurrency explicitly approved","AUDIT")
            report("[INFO] Approved BRL/USD scope retained; no source regeneration required.")
        else:
            check(audit_status=="PASSED" and audit.get("counts",{}).get("REVIEW",0)==0,
                  "Module 02 passed without outstanding reviews","AUDIT")
        return directory,audit
    raise RuntimeError("No matching Module 02 audit found for the selected source. Run Module 02 first.")

# =============================================================================
# 05 - EXTRACT AND STANDARDIZE DATATYPES
# =============================================================================
# Preserve all source columns. IDs remain strings; monetary amounts are
# nullable integer cents (never floating point currency units).
# Optional dates stay null instead of being filled with artificial dates.
def extract(source,manifest):
    entries=manifest.get("files",[])
    expected={key+".csv" for key in SOURCES}
    names=[entry["file"] for entry in entries]
    check(len(names)==20 and set(names)==expected,"Source contract has exactly twenty expected files","EXTRACT")
    check(manifest.get("reporting_currency")=="BRL" and manifest.get("monetary_unit")=="integer cents",
          "Reporting currency and monetary unit are correct","EXTRACT")
    for entry in entries:
        path=source/entry["file"]
        name=path.stem
        check(path.is_file() and sha256(path)==entry["sha256"],f"{name}: SHA-256 matches","EXTRACT")
        df=pd.read_csv(path,dtype="string",keep_default_na=False)
        for col in df.columns:
            series=df[col].mask(df[col].str.strip().eq(""))
            if date_field(col):
                df[col]=pd.to_datetime(series,format="%Y-%m-%d",errors="raise")
            elif "_cents" in col or col in INTEGER_FIELDS:
                if not series.dropna().str.fullmatch(r"[+-]?\d+(?:\.0+)?").all():
                    raise ValueError(f"{name}.{col} contains noninteger monetary/quantity data")
                df[col]=pd.to_numeric(series,errors="raise").astype("Int64")
            elif col in REAL_FIELDS:
                df[col]=pd.to_numeric(series,errors="raise").astype("Float64")
            elif col in BOOL_FIELDS:
                if not series.dropna().isin(["True","False"]).all():
                    raise ValueError(f"{name}.{col} invalid Boolean")
                df[col]=series.map({"True":True,"False":False}).astype("boolean")
            else:
                df[col]=series
        check(len(df)==int(entry["rows"]),f"{name}: row count preserved","EXTRACT")
        RAW[name]=df
    check(len(RAW)==20,"All twenty raw frames loaded","EXTRACT")
    currencies=set(RAW["03_bank_account_master"].currency.dropna())
    check(currencies.issubset(APPROVED_TRANSACTION_CURRENCIES),"Source bank currencies fit approved BRL/USD scope","EXTRACT")

# =============================================================================
# 06 - BUILD CONFORMED DATE, MONTH AND CLASSIFICATION DIMENSIONS
# =============================================================================
# Calendar covers all referenced dates (including future contractual dates
# and historical budget approval dates). Weekday flag is NOT a Brazilian
# banking holiday calendar; no holiday source or external feed is used.
def build_dimensions(start,end,budget_end):
    all_dates=[]
    for df in RAW.values():
        for col in df.columns:
            if date_field(col) and df[col].notna().any():
                all_dates.extend([df[col].min(),df[col].max()])
    first=min(all_dates+[start])
    last=max(all_dates+[end,budget_end])
    # Include whole boundary months to maintain complete calendar coverage.
    first=first.to_period("M").start_time
    last=last.to_period("M").end_time.normalize()
    d=pd.DataFrame({"date":pd.date_range(first,last)})
    d["date_key"]=to_date_key(d.date)
    d["month_key"]=to_month_key(d.date)
    d["year"]=d.date.dt.year
    d["quarter"]=d.date.dt.quarter
    d["month"]=d.date.dt.month
    d["month_start"]=d.date.dt.to_period("M").dt.start_time
    d["month_end"]=d.date.dt.to_period("M").dt.end_time.dt.normalize()
    iso=d.date.dt.isocalendar()
    d["iso_year"]=iso.year.astype("Int64")
    d["iso_week"]=iso.week.astype("Int64")
    d["day_of_week"]=d.date.dt.dayofweek+1
    d["is_weekday"]=d.day_of_week.le(5)
    d["is_month_end"]=d.date.eq(d.month_end)
    d["is_observed_actual_window"]=d.date.between(start,end)
    TABLES["dim_date"]=d
    m=d[["month_key","month_start","month_end","year","quarter","month"]].drop_duplicates().reset_index(drop=True)
    m["is_complete_actual_month"]=m.month_start.ge(start)&m.month_end.le(end)
    m["is_budget_window"]=m.month_start.ge(start.to_period("M").start_time)&m.month_start.le(budget_end)
    m["month_label"]=m.month_start.dt.strftime("%Y-%m")
    TABLES["dim_month"]=m
    currency_set=sorted(set(RAW["03_bank_account_master"].currency))
    TABLES["dim_currency"]=pd.DataFrame([{"currency":c,
        "currency_name":{"BRL":"Brazilian real","USD":"US dollar"}[c],
        "is_reporting_currency":c=="BRL","minor_units":2} for c in currency_set])
    TABLES["dim_cash_flow_category"]=pd.DataFrame([
        {"cash_flow_category":category,"cash_flow_group":group,
         "natural_cash_sign":sign,"display_order":order,
         "cash_flow_direction":"INFLOW" if sign>0 else "OUTFLOW"}
        for category,(group,sign,order) in CATEGORIES.items()])

# =============================================================================
# 07 - MATERIALIZE SOURCE DIMENSIONS AND GRANULAR FACTS
# =============================================================================
# Retain natural source keys (stable, unique and validated) rather than
# generating surrogate identifiers that could change on reruns.
# Date roles use explicit keys: date_key for primary event date, and
# role-specific keys for other dates. Do not change the original grain.
def materialize_sources():
    for source,target in SOURCES.items():
        df=RAW[source].copy()
        for col in RAW[source].columns:
            if date_field(col):
                key = "month_key" if col=="period" else ("date_key" if col=="date" else col+"_key")
                df[key]=to_month_key(df[col]) if col=="period" else to_date_key(df[col])
        if target in ["fact_bank_transaction","fact_bank_balance_daily","fact_general_ledger","fact_inventory_movement"]:
            df["month_key"]=to_month_key(df.date)
        TABLES[target]=df
        # Exact preservation of all audited business columns, including nulls.
        check(df[RAW[source].columns].equals(RAW[source]),f"{target}: audited source columns preserved","TRANSFORM")

# =============================================================================
# 08 - AR/AP SETTLEMENT BRIDGE
# =============================================================================
# Join historical bank receipt/payments to invoice identity and original
# credit terms. Payment date is observed, not simulated beyond cutoff.
# The bridge is NON-ADDITIVE with fact_bank_transaction.
def build_settlement_bridge():
    t=TABLES["fact_bank_transaction"]
    output=[]
    for kind,table,partner in [
        ("AR","fact_accounts_receivable_snapshot","customer_id"),
        ("AP","fact_accounts_payable_snapshot","supplier_id")]:
        invoice=TABLES[table][["invoice_id",partner,"issue_date","due_date",
                               "invoice_amount_local_cents","invoice_amount_brl_cents"]].copy()
        invoice=invoice.rename(columns={partner:"partner_id"})
        tx=t[t.source.eq(kind)][["transaction_id","journal_id","date","date_key","month_key",
                                  "company_id","business_unit_id","bank_account_id","currency",
                                  "source_id","amount_local_cents","amount_brl_cents"]].copy()
        bridge=tx.merge(invoice,left_on="source_id",right_on="invoice_id",
                        how="left",validate="many_to_one",indicator=True)
        check(bridge._merge.eq("both").all(),f"{kind} settlement joins to one invoice","SETTLEMENT")
        bridge=bridge.drop(columns="_merge")
        bridge["invoice_type"]=kind
        bridge["payment_delay_days_vs_due"]=(bridge.date-bridge.due_date).dt.days.astype("Int64")
        bridge["days_from_invoice_to_payment"]=(bridge.date-bridge.issue_date).dt.days.astype("Int64")
        bridge["is_late_payment"]=bridge.payment_delay_days_vs_due.gt(0)
        bridge["issue_date_key"]=to_date_key(bridge.issue_date)
        bridge["due_date_key"]=to_date_key(bridge.due_date)
        output.append(bridge)
    result=pd.concat(output,ignore_index=True)
    TABLES["fact_ar_ap_settlement_bridge"]=result
    check(result.transaction_id.is_unique,"Each settlement cash transaction appears once in the bridge","SETTLEMENT")
    verify_equal(t[t.source.isin(["AR","AP"])].set_index("transaction_id").amount_brl_cents,
                 result.set_index("transaction_id").amount_brl_cents,
                 "Settlement bridge matches source cash transaction values","SETTLEMENT")

# =============================================================================
# 09 - MONTHLY ACTUAL VS BUDGET AT A COMMON GRAIN
# =============================================================================
# Build month x bank account x direct cash flow category.
# The historical BANK position data proves observation coverage. Absence of
# actual activity during an observed month becomes zero. Future Actuals are
# NULL, not zero. No daily budget is invented. Budget is in reporting BRL.
# Variance is signed Actual minus Budget: positive means more cash retained
# relative to plan, not automatically favorable operational performance.
def build_monthly_comparison(start,end,budget_end):
    tx=TABLES["fact_bank_transaction"]
    bd=TABLES["fact_budget_monthly"]
    bank=TABLES["dim_bank_account"]
    categories=TABLES["dim_cash_flow_category"]
    months=TABLES["dim_month"]
    months=months[months.month_start.between(start.to_period("M").start_time,budget_end.to_period("M").start_time)]
    mesh=pd.MultiIndex.from_product([months.month_key.astype(int),bank.bank_account_id,
                                     categories.cash_flow_category],
                                     names=["month_key","bank_account_id","cash_flow_category"]).to_frame(index=False)
    keys=["month_key","bank_account_id","cash_flow_category"]
    actual=tx.groupby(keys,as_index=False).amount_brl_cents.sum().rename(columns={"amount_brl_cents":"actual_brl_cents"})
    budget=bd.groupby(keys,as_index=False).amount_brl_cents.sum().rename(columns={"amount_brl_cents":"budget_brl_cents"})
    data=mesh.merge(bank[["bank_account_id","company_id","business_unit_id","currency"]],on="bank_account_id",validate="many_to_one")
    data=data.merge(categories[["cash_flow_category","cash_flow_group","natural_cash_sign","display_order"]],on="cash_flow_category",validate="many_to_one")
    data=data.merge(months[["month_key","month_start","is_complete_actual_month","is_budget_window"]],on="month_key",validate="many_to_one")
    data=data.merge(actual,on=keys,how="left",validate="one_to_one")
    data=data.merge(budget,on=keys,how="left",validate="one_to_one")
    data["actual_available"]=data.is_complete_actual_month
    data["budget_available"]=data.is_budget_window
    data["actual_brl_cents"]=data.actual_brl_cents.fillna(0).where(data.actual_available).astype("Int64")
    data["budget_brl_cents"]=data.budget_brl_cents.fillna(0).where(data.budget_available).astype("Int64")
    comparable=data.actual_available&data.budget_available
    data["variance_brl_cents"]=(data.actual_brl_cents-data.budget_brl_cents).where(comparable).astype("Int64")
    denom=data.budget_brl_cents.abs().astype("Float64")
    data["variance_pct_of_absolute_budget"]=(100*data.variance_brl_cents.astype("Float64")/denom.mask(denom.eq(0))).where(comparable)
    data["comparison_available"]=comparable
    data["reporting_currency"]="BRL"
    data=data.drop(columns=["is_complete_actual_month","is_budget_window"])
    TABLES["fact_cash_flow_monthly_comparison"]=data.sort_values(keys).reset_index(drop=True)
    observed=data[data.actual_available]
    av=observed.groupby(keys).actual_brl_cents.sum()
    bp=data[data.budget_available].groupby(keys).budget_brl_cents.sum()
    check(actual.set_index(keys).index.difference(av.index).empty and budget.set_index(keys).index.difference(bp.index).empty,
          "All observed Actual and budget monthly keys included in common grid","MONTHLY")
    verify_equal(actual.set_index(keys).actual_brl_cents.reindex(av.index,fill_value=0),av,
                 "Monthly actual cash amounts reconcile to transaction source","MONTHLY")
    verify_equal(budget.set_index(keys).budget_brl_cents.reindex(bp.index,fill_value=0),bp,
                 "Monthly budget amounts reconcile to budget source","MONTHLY")
    check(data.loc[~data.actual_available,"actual_brl_cents"].isna().all() and
          data.loc[~data.actual_available,"variance_brl_cents"].isna().all(),
          "Unobserved actuals and variances remain null","MONTHLY")
    check(data.loc[data.actual_available,"actual_brl_cents"].notna().all(),
          "Complete historical months include explicit zero-activity values","MONTHLY")

# =============================================================================
# 10 - MONTHLY BANK POSITION BRIDGE
# =============================================================================
# Group daily positions using first opening, last closing, and sum of flow
# movements. Closing balances are semi-additive over time. Native currency
# is never aggregated across different currency accounts.
def build_monthly_positions():
    p=TABLES["fact_bank_balance_daily"].sort_values(["bank_account_id","date"])
    keys=["month_key","bank_account_id","company_id","business_unit_id","currency"]
    data=p.groupby(keys,as_index=False).agg(
        first_date=("date","min"),last_date=("date","max"),
        observed_days=("date","size"),
        opening_local_cents=("opening_local_cents","first"),
        net_movement_local_cents=("net_movement_local_cents","sum"),
        closing_local_cents=("closing_local_cents","last"),
        opening_brl_cents=("opening_brl_cents","first"),
        net_movement_brl_cents=("net_movement_brl_cents","sum"),
        fx_effect_brl_cents=("fx_effect_brl_cents","sum"),
        closing_brl_cents=("closing_brl_cents","last"))
    data["first_date_key"]=to_date_key(data.first_date)
    data["last_date_key"]=to_date_key(data.last_date)
    data["version"]="ACTUAL"
    check(data.opening_local_cents.add(data.net_movement_local_cents).eq(data.closing_local_cents).all(),
          "Monthly native-currency cash bridge balances","POSITION")
    check((data.opening_brl_cents+data.net_movement_brl_cents+data.fx_effect_brl_cents).eq(data.closing_brl_cents).all(),
          "Monthly BRL cash bridge balances with separate FX","POSITION")
    check(data.observed_days.eq(data.first_date.dt.days_in_month).all(),
          "Monthly cash position has complete daily history","POSITION")
    comp=TABLES["fact_cash_flow_monthly_comparison"]
    actual=comp[comp.actual_available].groupby(["month_key","bank_account_id"]).actual_brl_cents.sum()
    verify_equal(actual,data.set_index(["month_key","bank_account_id"]).net_movement_brl_cents,
                 "Monthly direct cash flow matches bank net movements (FX excluded)","POSITION")
    TABLES["fact_bank_position_monthly"]=data

# =============================================================================
# 11 - MODEL RELATIONSHIPS AND DATA DICTIONARY
# =============================================================================
# Facts carry conformed keys. Recommended active relationships are one-to-many
# dimension -> fact. Alternate date roles are inactive. Monthly facts use
# dim_month only; daily facts use dim_date only. No fact-to-fact relationship
# or double counting of alternative aggregate tables is recommended.
def build_metadata():
    dims={"company_id":"dim_company","business_unit_id":"dim_business_unit",
          "bank_account_id":"dim_bank_account","account_code":"dim_gl_account",
          "customer_id":"dim_customer","supplier_id":"dim_supplier",
          "currency":"dim_currency","cash_flow_category":"dim_cash_flow_category"}
    primary_dates={
        "fact_accounts_receivable_snapshot":"issue_date_key",
        "fact_accounts_payable_snapshot":"issue_date_key",
        "fact_payroll_obligation":"accrual_date_key",
        "fact_tax_obligation":"accrual_date_key",
        "fact_fixed_asset":"acquisition_date_key",
        "fact_debt_event":"event_date_key",
        "fact_investment":"application_date_key",
        "fact_credit_facility_snapshot":"snapshot_date_key",
    }
    monthly={"fact_budget_monthly","fact_cash_flow_monthly_comparison","fact_bank_position_monthly"}
    for name,df in TABLES.items():
        if not name.startswith("fact_"):
            continue
        for col,dimension in dims.items():
            if col in df:
                RELATIONSHIPS.append({"dimension":dimension,"dimension_key":col,"fact":name,"fact_key":col,"active":True,"cardinality":"ONE_TO_MANY","filter_direction":"SINGLE"})
        if name in monthly:
            RELATIONSHIPS.append({"dimension":"dim_month","dimension_key":"month_key","fact":name,"fact_key":"month_key","active":True,"cardinality":"ONE_TO_MANY","filter_direction":"SINGLE"})
        else:
            primary=primary_dates.get(name,"date_key")
            for col in df:
                if col=="date_key" or col.endswith("_date_key") or col=="contractual_maturity_key":
                    RELATIONSHIPS.append({"dimension":"dim_date","dimension_key":"date_key","fact":name,"fact_key":col,
                                          "active":col==primary,"cardinality":"ONE_TO_MANY","filter_direction":"SINGLE"})
    for name,df in TABLES.items():
        for col in df:
            if "as_of_cutoff" in col or col in {"last_observed_payment_date","status_as_of_cutoff"}:
                semantic="Snapshot/observed at historical cutoff; not a point-in-time predictor at earlier dates"
            elif "_cents" in col:
                semantic="Integer monetary minor units; divide by 100 for display; native currency if local, BRL if brl"
                if "balance" in name or "position" in name:
                    if "opening" in col or "closing" in col:
                        semantic+="; semi-additive across time"
            elif col.endswith("_date_key") or col in {"date_key","contractual_maturity_key"}:
                semantic="Calendar key YYYYMMDD; null when event not observed"
            elif col=="month_key":
                semantic="Calendar month key YYYYMM"
            elif col in ["payment_delay_days_vs_due","days_from_invoice_to_payment","is_late_payment"]:
                semantic="Observed settlement outcome; no use as ex-ante feature"
            else:
                semantic="Source/derived analytical attribute"
            DICTIONARY.append({"table":name,"column":col,"dtype":str(df[col].dtype),
                               "key_column":col in KEYS[name],"nullable_observed":bool(df[col].isna().any()),
                               "semantic_rule":semantic})

# =============================================================================
# 12 - FINAL MODEL QUALITY AND PRESERVATION CONTROLS
# =============================================================================
# Every data table must have its contracted grain; dimension foreign keys must
# match exactly. Monetary source rows and amounts remain unchanged.
def validate_model():
    check(set(TABLES)==set(KEYS),"Exactly the contracted analytical tables produced","MODEL")
    check({(r["table"],r["column"]) for r in DICTIONARY}=={(name,c) for name,df in TABLES.items() for c in df.columns},"Data dictionary covers every output field","MODEL")
    for name,df in TABLES.items():
        key=KEYS[name]
        check(df[key].notna().all().all() and not df.duplicated(key).any(),f"{name}: primary grain unique and nonnull","MODEL")
    for rel in RELATIONSHIPS:
        parent=TABLES[rel["dimension"]][rel["dimension_key"]]
        child=TABLES[rel["fact"]][rel["fact_key"]].dropna()
        check(child.isin(parent).all(),f"{rel['fact']}.{rel['fact_key']} -> {rel['dimension']}","RELATIONSHIPS")
    for source,target in SOURCES.items():
        check(len(RAW[source])==len(TABLES[target]) and TABLES[target][RAW[source].columns].equals(RAW[source]),
              f"{target}: final original rows and values preserved","PRESERVATION")
    g=TABLES["fact_general_ledger"]
    check(g.groupby("journal_id").signed_brl_cents.sum().eq(0).all(),"General ledger double entries still balance","PRESERVATION")
    transactions=TABLES["fact_bank_transaction"]
    balances=TABLES["fact_bank_balance_daily"]
    gl_cash=g[g.account_code.eq("1100")].groupby("bank_account_id").signed_brl_cents.sum()
    final=balances[balances.date.eq(balances.date.max())].set_index("bank_account_id").closing_brl_cents
    verify_equal(gl_cash,final,"Closing daily bank balance still matches GL cash","PRESERVATION")
    # Daily net movements vs original cash fact, with missing groups treated
    # as zero only inside the fully observed daily position grid.
    idx=balances.set_index(["bank_account_id","date"])
    flow=transactions.groupby(["bank_account_id","date"]).amount_brl_cents.sum()
    verify_equal(flow.reindex(idx.index,fill_value=0),idx.net_movement_brl_cents,
                 "Daily bank movements still reconcile to cash fact","PRESERVATION")
    check(all("FORECAST" not in set(df.version.dropna()) for df in TABLES.values() if "version" in df),
          "No forecast data invented in engineering module","PRESERVATION")

# =============================================================================
# 13 - VERSIONED EXPORT, MODEL CONTRACT AND AUDIT LOG
# =============================================================================
# Export to a new PROCESS_<timestamp> directory. A manifest is marked COMPLETE
# only after all files and their hashes are recorded. Downstream modules use
# the manifest, not hard-coded run IDs or variables in memory.
def export_model(source_manifest,audit):
    global OUTPUT_DIR
    OUTPUT_DIR=ROOT/"DATA"/"PROCESSED"/f"PROCESS_{RUN_ID}"
    OUTPUT_DIR.mkdir(parents=True,exist_ok=False)
    manifest={"module":"03_FINANCIAL_DATA_ENGINEERING","version":"1.0.0",
              "process_run_id":RUN_ID,"status":"COMPLETE",
              "source_run":SOURCE_DIR.name,"source_manifest_sha256":sha256(SOURCE_DIR/"manifest.json"),
              "audit_run":AUDIT_DIR.name,"audit_manifest_sha256":sha256(AUDIT_DIR/"audit_manifest.json"),
              "audit_status":audit["status"],
              "legacy_domestic_warning_approved":audit["status"]=="PASSED_WITH_REVIEW",
              "historical_start":source_manifest["historical_start"],
              "historical_end":source_manifest["historical_end"],
              "budget_end":source_manifest["budget_end"],"reporting_currency":"BRL",
              "transaction_currencies":sorted(set(TABLES["dim_currency"].currency)),
              "monetary_unit":"integer cents",
              "files":[],"controls_passed":len(CHECKS),
              "semantic_rules":[
                  "Use fact_bank_transaction for additive actual cash movements.",
                  "Use fact_bank_balance_daily for as-of bank positions; never sum across dates.",
                  "Use fact_budget_monthly for approved monthly budget.",
                  "Use fact_cash_flow_monthly_comparison as alternative monthly view; do not append to source facts.",
                  "Use fact_bank_position_monthly as alternative monthly view; closing balances are semi-additive.",
                  "Use fact_ar_ap_settlement_bridge as non-additive analytical view of bank transactions.",
                  "Future actuals and comparison variances remain null.",
                  "FX is separate from direct cash flows; no external macroeconomic data.",
                  "Historical invoice snapshots cannot be used as ex-ante features before snapshot date."
              ]}
    for name,df in TABLES.items():
        path=OUTPUT_DIR/f"{name}.csv"
        df.to_csv(path,index=False,encoding="utf-8",date_format="%Y-%m-%d")
        manifest["files"].append({"file":path.name,"role":"DIMENSION" if name.startswith("dim_") else "FACT",
                                  "rows":len(df),"primary_key":KEYS[name],"sha256":sha256(path)})
        report(f"[SAVED] {path.name:<45} {len(df):>10,} rows")
    metadata={
        "model_relationships":pd.DataFrame(RELATIONSHIPS),
        "data_dictionary":pd.DataFrame(DICTIONARY),
        "engineering_checks":pd.DataFrame(CHECKS),
    }
    for name,df in metadata.items():
        path=OUTPUT_DIR/f"{name}.csv"
        df.to_csv(path,index=False,encoding="utf-8")
        manifest["files"].append({"file":path.name,"role":"METADATA","rows":len(df),"sha256":sha256(path)})
    (OUTPUT_DIR/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    return manifest

def write_log():
    (ROOT/"LOGS").mkdir(parents=True,exist_ok=True)
    (ROOT/"LOGS"/f"03_FINANCIAL_DATA_ENGINEERING_{RUN_ID}.txt").write_text("\n".join(LOG),encoding="utf-8")

# =============================================================================
# 14 - EXECUTION SUMMARY AND MAIN PIPELINE
# =============================================================================
# Independent execution; no reliance on variables left over from module 01/02.
def main():
    global SOURCE_DIR,AUDIT_DIR
    if not ROOT.is_dir():
        raise FileNotFoundError(f"Project root does not exist: {ROOT}")
    report("="*90)
    report("CORPORATE CASH FLOW & PREDICTIVE ANALYTICS")
    report("03 - FINANCIAL DATA ENGINEERING")
    report("="*90)
    try:
        SOURCE_DIR,source_manifest=select_source()
        AUDIT_DIR,audit=select_audit(SOURCE_DIR)
        report(f"Source: {SOURCE_DIR.name}")
        report(f"Audit : {AUDIT_DIR.name}")
        start=pd.Timestamp(source_manifest["historical_start"])
        end=pd.Timestamp(source_manifest["historical_end"])
        budget_end=pd.Timestamp(source_manifest["budget_end"])
        check(start<=end<=budget_end and start.day==1 and end.is_month_end and budget_end.is_month_end,
              "Historical and budget periods use complete months","SOURCE")
        extract(SOURCE_DIR,source_manifest)
        check(sum(map(len,RAW.values()))==int(audit["records_loaded"]),"Extracted records match audited record count","AUDIT")
        build_dimensions(start,end,budget_end)
        materialize_sources()
        build_settlement_bridge()
        build_monthly_comparison(start,end,budget_end)
        build_monthly_positions()
        build_metadata()
        validate_model()
        manifest=export_model(source_manifest,audit)
        comp=TABLES["fact_cash_flow_monthly_comparison"]
        actual=comp.actual_brl_cents.sum()
        position=TABLES["fact_bank_position_monthly"]
        closing=position[position.last_date.eq(end)].closing_brl_cents.sum()
        report("\n"+"="*90)
        report("03 - FINANCIAL DATA ENGINEERING | COMPLETE")
        report(f"Source run              : {SOURCE_DIR.name}")
        report(f"Audit run               : {AUDIT_DIR.name}")
        report(f"Source datasets         : {len(RAW)}")
        report(f"Source records          : {sum(map(len,RAW.values())):,}")
        report(f"Dimension tables        : {sum(k.startswith('dim_') for k in TABLES)}")
        report(f"Fact tables             : {sum(k.startswith('fact_') for k in TABLES)}")
        report(f"Analytical table rows   : {sum(map(len,TABLES.values())):,}")
        report(f"Settlement bridge rows  : {len(TABLES['fact_ar_ap_settlement_bridge']):,}")
        report(f"Monthly comparison rows : {len(comp):,}")
        report(f"Future actual null rows : {int((~comp.actual_available).sum()):,}")
        report(f"Actual net flow (BRL)   : {actual/100:,.2f}")
        report(f"Closing bank cash (BRL) : {closing/100:,.2f}")
        report(f"Passed controls         : {len(CHECKS)}")
        report(f"Critical failures       : 0")
        report(f"Output directory        : {OUTPUT_DIR}")
        report(f"Execution seconds       : {time.perf_counter()-T0:.2f}")
        report("="*90)
        write_log()
        return manifest
    except Exception as error:
        report(traceback.format_exc())
        report(f"03 - FINANCIAL DATA ENGINEERING | FAILED: {error}")
        write_log()
        raise

if __name__=="__main__":
    ENGINEERING_MANIFEST=main()

# =============================================================================
# END OF MODULE
# =============================================================================
