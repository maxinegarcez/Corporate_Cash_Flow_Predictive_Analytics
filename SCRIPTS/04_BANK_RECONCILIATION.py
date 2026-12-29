# -*- coding: utf-8 -*-
# =============================================================================
# PROJECT     : Corporate Cash Flow & Predictive Analytics
# MODULE      : 04_BANK_RECONCILIATION
# AUTHOR      : Maxine Garcez, MBA
# INSTITUTION : USP/ESALQ
# PROGRAM     : MBA Data Science & Analytics
# VERSION     : 1.0.0
# DATE        : 2026-12-29
# ENVIRONMENT : Windows | Python | Spyder
#
# OBJECTIVE:
# Reconcile synthetic bank transactions and daily bank balances against
# accounting cash postings and operational subledgers. Produce auditable
# transaction-, invoice-, account- and day-level reconciliation evidence.
#
# INPUT:
#     - Module 03 approved processed financial model and manifest.
# OUTPUT:
#     - Transaction matching, daily cash/GL reconciliation, invoice and
#       operational settlement evidence, bank KPIs, exception register,
#       reconciliation dashboard, report manifest and execution logs.
#
# BUSINESS RULES:
#     - One bank transaction must match one accounting cash journal.
#     - Exact IDs, dates, accounts, sources and BRL cents are required.
#     - All differences are represented in integer cents; tolerance = zero.
#     - Local balances are never aggregated across different currencies.
#     - Bank FX remeasurement is separate from cash settlement.
#     - Opening cash and subsequent cash/FX GL entries reconstruct D-1 / D0.
#     - Unpaid or future scheduled invoices are not reconciliation failures.
#     - Outstanding subledger carrying values use the declared management
#       accounting basis; no external rates or statutory FX revaluation.
#     - Never correct, delete, or fabricate financial source records.
#     - This is a synthetic bank-vs-GL reconciliation, not confirmation from
#       an independently imported real bank statement. No fuzzy match needed.
# =============================================================================

# =============================================================================
# 01 - LIBRARY IMPORTS
# =============================================================================
from pathlib import Path
from datetime import datetime
import hashlib
import json
import os
import re
import time
import traceback

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =============================================================================
# 02 - PROJECT CONFIGURATION
# =============================================================================
ROOT = Path(os.environ.get(
    "CASHFLOW_PROJECT_ROOT",
    str(Path(__file__).resolve().parents[1])
))
PROCESS_OVERRIDE = os.environ.get("CASHFLOW_PROCESS_RUN","").strip()
SHOW_PLOTS = True
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
T0 = time.perf_counter()
ALLOWED_CURRENCIES = {"BRL","USD"}

# Direct-method classification and declared managerial interest treatment.
CATEGORIES = {
    "CUSTOMER_RECEIPTS": ("OPERATING",1),
    "OTHER_OPERATING_RECEIPTS": ("OPERATING",1),
    "SUPPLIER_PAYMENTS": ("OPERATING",-1),
    "PAYROLL": ("OPERATING",-1),
    "TAXES": ("OPERATING",-1),
    "INTEREST_PAID": ("OPERATING",-1),
    "ASSET_SALE": ("INVESTING",1),
    "CAPEX": ("INVESTING",-1),
    "INVESTMENT_APPLICATION": ("INVESTING",-1),
    "INVESTMENT_REDEMPTION": ("INVESTING",1),
    "DEBT_DRAW": ("FINANCING",1),
    "DEBT_PRINCIPAL": ("FINANCING",-1),
    "CAPITAL_CONTRIBUTION": ("FINANCING",1),
    "DIVIDENDS": ("FINANCING",-1),
}

REQUIRED_TABLES = [
    "dim_company","dim_business_unit","dim_bank_account","dim_gl_account",
    "fact_bank_transaction","fact_bank_balance_daily","fact_general_ledger",
    "fact_accounts_receivable_snapshot","fact_accounts_payable_snapshot",
    "fact_ar_ap_settlement_bridge","fact_payroll_obligation","fact_tax_obligation",
    "fact_fixed_asset","fact_debt_event","fact_investment","fact_fx_rate",
    "fact_credit_facility_snapshot","fact_bank_position_monthly",
]
LOG = []
CHECKS = []
EXCEPTIONS = []
TABLES = {}
REPORTS = {}
PROCESS_DIR = None
OUTPUT_DIR = None

# =============================================================================
# 03 - CONTROL, HASH AND EXCEPTION FUNCTIONS
# =============================================================================
def report(message=""):
    print(message)
    LOG.append(str(message))

def control(condition,name,section,detail="",fatal=False):
    """Record a control, optionally stop when a structural prerequisite fails."""
    ok=bool(condition)
    CHECKS.append({"section":section,"control":name,"status":"PASS" if ok else "FAIL","detail":str(detail)})
    report(f"[{'PASS' if ok else 'FAIL'}] {name}"+(f" | {detail}" if detail else ""))
    if not ok and fatal:
        raise RuntimeError(name)
    return ok

def hash_file(path):
    digest=hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda:file.read(1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()

def checked_unique(df,keys,label):
    control(df[keys].notna().all().all() and not df.duplicated(keys).any(),
            f"{label}: primary keys unique and nonnull","STRUCTURE",fatal=True)

def add_exceptions(df,failed,section,key,reason,diff_col=None):
    """Preserve a row-level exception; never net unrelated differences."""
    for _,row in df.loc[failed.fillna(True)].iterrows():
        value=row.get(diff_col,pd.NA) if diff_col else pd.NA
        EXCEPTIONS.append({"section":section,"record_key":str(row.get(key,"")),
                           "bank_account_id":row.get("bank_account_id",pd.NA),
                           "date":row.get("date",pd.NaT),
                           "currency":row.get("currency",pd.NA),
                           "reason":reason,"difference_brl_cents":value})

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def date_column(name):
    return name in {"date","period","contractual_maturity"} or name.endswith("_date")

def load_csv(path):
    """Preserve IDs as text, dates as dates and monetary values as integer cents."""
    df=pd.read_csv(path,dtype="string",keep_default_na=False)
    for c in df:
        s=df[c].mask(df[c].str.strip().eq(""))
        if date_column(c):
            df[c]=pd.to_datetime(s,format="%Y-%m-%d",errors="raise")
        elif "_cents" in c:
            if not s.dropna().str.fullmatch(r"[+-]?\d+(?:\.0+)?").all():
                raise ValueError(f"Noninteger monetary value: {path.name}.{c}")
            df[c]=pd.to_numeric(s,errors="raise").astype("Int64")
        elif c in {"fx_rate","closing_fx_rate","brl_per_unit","invoice_fx_rate"}:
            df[c]=pd.to_numeric(s,errors="raise").astype("Float64")
        else:
            df[c]=s
    return df

# =============================================================================
# 04 - SOURCE DISCOVERY, LINEAGE AND INTEGRITY
# =============================================================================
# Select the latest complete processed run, or an explicit run override.
# Check every exported file hash, including data dictionary and controls.
# Verify source/audit manifest lineage to protect reproducibility.
def load_model():
    base=ROOT/"DATA"/"PROCESSED"
    control(base.is_dir(),"Processed directory exists","SOURCE",fatal=True)
    candidates=sorted((p for p in base.glob("PROCESS_*") if p.is_dir()),reverse=True)
    if PROCESS_OVERRIDE:
        control(bool(re.fullmatch(r"PROCESS_\d{8}_\d{6}_\d{6}",PROCESS_OVERRIDE)),
                "Processed run override is valid","SOURCE",fatal=True)
        candidates=[base/PROCESS_OVERRIDE]
    for directory in candidates:
        path=directory/"manifest.json"
        if not path.is_file():
            report(f"[INFO] Incomplete processed run excluded: {directory.name}")
            continue
        manifest=read_json(path)
        if manifest.get("status")!="COMPLETE":
            continue
        control(manifest.get("module")=="03_FINANCIAL_DATA_ENGINEERING" and
                directory.name=="PROCESS_"+manifest.get("process_run_id",""),
                "Source is a completed Module 03 run","SOURCE",fatal=True)
        control(manifest.get("reporting_currency")=="BRL" and manifest.get("monetary_unit")=="integer cents" and
                set(manifest.get("transaction_currencies",[])).issubset(ALLOWED_CURRENCIES),
                "Approved BRL/USD financial scope","SOURCE",fatal=True)
        control(manifest.get("audit_status")=="PASSED" or
                (manifest.get("audit_status")=="PASSED_WITH_REVIEW" and manifest.get("legacy_domestic_warning_approved") is True),
                "Upstream audit accepted","SOURCE",fatal=True)
        raw_manifest=ROOT/"DATA"/"RAW"/manifest["source_run"]/"manifest.json"
        audit_manifest=ROOT/"OUTPUT"/"REPORTS"/"DATA_QUALITY"/manifest["audit_run"]/"audit_manifest.json"
        control(raw_manifest.is_file() and hash_file(raw_manifest)==manifest.get("source_manifest_sha256"),
                "Raw source manifest lineage verified","SOURCE",fatal=True)
        control(audit_manifest.is_file() and hash_file(audit_manifest)==manifest.get("audit_manifest_sha256"),
                "Module 02 audit manifest lineage verified","SOURCE",fatal=True)
        files=manifest.get("files",[])
        names=[entry["file"] for entry in files]
        expect={name+".csv" for name in REQUIRED_TABLES}
        control(len(names)==len(set(names)) and expect.issubset(names),
                "Required model files exist in contract","SOURCE",fatal=True)
        for entry in files:
            name=entry["file"]
            control(Path(name).name==name and name.endswith(".csv"),"Safe manifest filename","SOURCE",fatal=True)
            file=directory/name
            control(file.is_file() and hash_file(file)==entry["sha256"],f"{name}: checksum verified","SOURCE",fatal=True)
            if file.stem in REQUIRED_TABLES:
                df=load_csv(file)
                control(len(df)==entry["rows"],f"{name}: row count matches","SOURCE",fatal=True)
                TABLES[file.stem]=df
        control(set(TABLES)==set(REQUIRED_TABLES),"All required reconciliation tables loaded","SOURCE",fatal=True)
        return directory,manifest
    raise RuntimeError("No completed Module 03 run found.")

# =============================================================================
# 05 - STRUCTURAL VALIDATION
# =============================================================================
# Ensure key uniqueness and complete bank/day grid before matching.
# Structural problems invalidate report readiness and block processing.
def validate_structure(start,end):
    t=TABLES["fact_bank_transaction"]
    g=TABLES["fact_general_ledger"]
    p=TABLES["fact_bank_balance_daily"]
    b=TABLES["dim_bank_account"]
    checked_unique(t,["transaction_id"],"Bank transaction")
    checked_unique(t,["journal_id"],"Bank journal reference")
    checked_unique(g,["journal_id","line_number"],"GL line")
    checked_unique(p,["bank_account_id","date"],"Daily position")
    checked_unique(b,["bank_account_id"],"Bank account")
    checked_unique(TABLES["fact_accounts_receivable_snapshot"],["invoice_id"],"AR invoice")
    checked_unique(TABLES["fact_accounts_payable_snapshot"],["invoice_id"],"AP invoice")
    checked_unique(TABLES["fact_fx_rate"],["date","currency"],"FX rate")
    expected=pd.MultiIndex.from_product([b.bank_account_id,pd.date_range(start,end)],names=["bank_account_id","date"])
    actual=p.set_index(["bank_account_id","date"]).index
    control(expected.difference(actual).empty and actual.difference(expected).empty,
            "Daily bank-position grid complete and unique","STRUCTURE",fatal=True)
    control(t.date.between(start,end).all() and g.date.between(start-pd.Timedelta(days=1),end).all(),
            "Bank transaction and GL dates inside observed window","STRUCTURE",fatal=True)
    control(t.version.eq("ACTUAL").all() and p.version.eq("ACTUAL").all(),"Bank data contains only realized actuals","STRUCTURE",fatal=True)
    for name,df in [("transactions",t),("daily balances",p)]:
        for c in ["company_id","business_unit_id","currency"]:
            expected_value=df.bank_account_id.map(b.set_index("bank_account_id")[c])
            control(expected_value.eq(df[c]).fillna(False).all(),f"{name}: bank matches {c}","STRUCTURE",fatal=True)
    control(g.signed_brl_cents.eq(g.debit_brl_cents-g.credit_brl_cents).all(),
            "GL signed amount equals debit minus credit","STRUCTURE",fatal=True)
    control(g.groupby("journal_id").signed_brl_cents.sum().eq(0).all(),
            "All accounting journals balance","STRUCTURE",fatal=True)
    control(g.bank_account_id.notna().eq(g.account_code.eq("1100")).all(),
            "Only cash GL lines reference bank account","STRUCTURE",fatal=True)
    control(g.loc[g.account_code.eq("1100"),"bank_account_id"].isin(b.bank_account_id).all(),
            "GL cash accounts exist in bank master","STRUCTURE",fatal=True)
    expected_group=t.cash_flow_category.map({k:v[0] for k,v in CATEGORIES.items()})
    expected_sign=t.cash_flow_category.map({k:v[1] for k,v in CATEGORIES.items()})
    control(expected_group.eq(t.cash_flow_group).fillna(False).all() and
            t.amount_local_cents.mul(expected_sign).gt(0).fillna(False).all(),
            "Cash categories, direction and group valid","STRUCTURE",fatal=True)

# =============================================================================
# 06 - EXACT TRANSACTION-TO-JOURNAL RECONCILIATION
# =============================================================================
# Opening cash and bank FX are not cash settlements. Keep them out of the
# transaction match. Use an outer join to find unmatched bank or GL entries.
# Preserve exact journal reference; do not approximate matching.
def reconcile_transactions():
    t=TABLES["fact_bank_transaction"]
    g=TABLES["fact_general_ledger"]
    cash_gl=g[g.account_code.eq("1100") & ~g.source.isin(["OPENING_BALANCE","BANK_FX_REMEASUREMENT"])].copy()
    checked_unique(cash_gl,["journal_id"],"Realized GL cash journal")
    cols=["journal_id","date","bank_account_id","company_id","business_unit_id","source","source_id","signed_brl_cents"]
    m=t.merge(cash_gl[cols],on="journal_id",how="outer",suffixes=("","_gl"),indicator=True,validate="one_to_one")
    m["match_presence"]=m["_merge"].astype(str)
    m["bank_record_exists"]=m._merge.ne("right_only")
    m["gl_record_exists"]=m._merge.ne("left_only")
    m["difference_brl_cents"]=(m.amount_brl_cents-m.signed_brl_cents).astype("Int64")
    same=m._merge.eq("both")
    for col in ["date","bank_account_id","company_id","business_unit_id","source","source_id"]:
        same&=m[col].eq(m[col+"_gl"]).fillna(False)
    m["references_match"]=same
    m["amount_matches"]=m.difference_brl_cents.eq(0).fillna(False)
    m["status"]=np.select([
        m._merge.eq("left_only"),m._merge.eq("right_only"),
        (~m.references_match).to_numpy(dtype=bool),(~m.amount_matches).to_numpy(dtype=bool)],
        ["BANK_ONLY","GL_ONLY","REFERENCE_MISMATCH","AMOUNT_MISMATCH"],default="MATCHED")
    m["match_key"]=m.transaction_id.fillna(m.journal_id)
    m["bank_account_id"]=m.bank_account_id.fillna(m.bank_account_id_gl)
    m["date"]=m.date.fillna(m.date_gl)
    m=m.drop(columns="_merge")
    bad=m.status.ne("MATCHED")
    add_exceptions(m,bad,"TRANSACTION","match_key","Bank/GL transaction mismatch","difference_brl_cents")
    control(not bad.any(),"Every bank and GL cash settlement matches exactly","TRANSACTION",f"matched={(~bad).sum():,}; exceptions={bad.sum():,}")
    currency_rates=TABLES["fact_fx_rate"][["date","currency","brl_per_unit"]]
    rate_match=t.merge(currency_rates,on=["date","currency"],how="left",validate="many_to_one")
    rate_valid=rate_match.brl_per_unit.notna() & rate_match.fx_rate.notna()
    valid_calc=rate_valid & np.isclose(rate_match.fx_rate.to_numpy(dtype=float,na_value=np.nan),
                                     rate_match.brl_per_unit.to_numpy(dtype=float,na_value=np.nan),
                                     rtol=0,atol=1e-10)
    calculated=pd.Series(np.rint(rate_match.amount_local_cents.to_numpy(dtype=float,na_value=np.nan)
                                 *rate_match.fx_rate.to_numpy(dtype=float,na_value=np.nan)),index=rate_match.index)
    valid_calc &= calculated.eq(rate_match.amount_brl_cents).fillna(False)
    control(valid_calc.all(),"Transaction native-to-BRL amounts and synthetic rates agree","TRANSACTION",
            f"exceptions={int((~valid_calc).sum())}")
    add_exceptions(rate_match,~valid_calc,"TRANSACTION","transaction_id","Native-to-BRL conversion or rate mismatch")
    REPORTS["01_transaction_reconciliation"]=m
    return m

# =============================================================================
# 07 - D-1 / D0 BANK POSITION AND GL RECONSTRUCTION
# =============================================================================
# Independently reconstruct GL cash balance from opening entries and daily
# cash plus FX postings. Compare against synthetic bank statement positions.
# Reconcile all days including no-activity weekends; don't use a day count
# as evidence of an independently received live bank statement.
def reconcile_daily(start,end):
    p=TABLES["fact_bank_balance_daily"].sort_values(["bank_account_id","date"]).copy()
    t=TABLES["fact_bank_transaction"]
    g=TABLES["fact_general_ledger"]
    b=TABLES["dim_bank_account"]
    rates=TABLES["fact_fx_rate"]
    idx=["bank_account_id","date"]
    cash=g[g.account_code.eq("1100")]
    realized=cash[~cash.source.isin(["OPENING_BALANCE","BANK_FX_REMEASUREMENT"])]
    fx_gl=cash[cash.source.eq("BANK_FX_REMEASUREMENT")]
    opening=cash[cash.source.eq("OPENING_BALANCE")]
    control(opening.date.eq(start-pd.Timedelta(days=1)).all() and opening.bank_account_id.is_unique and
            set(opening.bank_account_id)==set(b.bank_account_id),
            "One opening GL entry per bank before historical start","DAILY",fatal=True)
    control(realized.date.between(start,end).all() and fx_gl.date.between(start,end).all(),
            "Realized and FX GL movements within bank daily grid","DAILY",fatal=True)
    for name,source,val in [
        ("transaction_net_local_cents",t,"amount_local_cents"),
        ("transaction_net_brl_cents",t,"amount_brl_cents"),
        ("gl_cash_net_brl_cents",realized,"signed_brl_cents"),
        ("gl_fx_effect_brl_cents",fx_gl,"signed_brl_cents")]:
        grouped=source.groupby(idx,as_index=False)[val].sum().rename(columns={val:name})
        p=p.merge(grouped,on=idx,how="left",validate="one_to_one")
        p[name]=p[name].fillna(0).astype("Int64")
    counts=t.groupby(idx).size().rename("bank_transaction_count").reset_index()
    p=p.merge(counts,on=idx,how="left",validate="one_to_one")
    p["bank_transaction_count"]=p.bank_transaction_count.fillna(0).astype("Int64")
    p=p.sort_values(idx).reset_index(drop=True)
    initial_gl=opening.set_index("bank_account_id").signed_brl_cents
    initial_local=b.set_index("bank_account_id").opening_balance_cents
    p["initial_gl_brl_cents"]=p.bank_account_id.map(initial_gl).astype("Int64")
    p["initial_local_cents"]=p.bank_account_id.map(initial_local).astype("Int64")
    p["gl_net_including_fx_brl_cents"]=p.gl_cash_net_brl_cents+p.gl_fx_effect_brl_cents
    p["reconstructed_gl_closing_brl_cents"]=p.initial_gl_brl_cents+p.groupby("bank_account_id").gl_net_including_fx_brl_cents.cumsum()
    p["reconstructed_gl_opening_brl_cents"]=p.reconstructed_gl_closing_brl_cents-p.gl_net_including_fx_brl_cents
    p["reconstructed_local_closing_cents"]=p.initial_local_cents+p.groupby("bank_account_id").transaction_net_local_cents.cumsum()
    p["reconstructed_local_opening_cents"]=p.reconstructed_local_closing_cents-p.transaction_net_local_cents
    p["opening_difference_brl_cents"]=p.opening_brl_cents-p.reconstructed_gl_opening_brl_cents
    p["closing_difference_brl_cents"]=p.closing_brl_cents-p.reconstructed_gl_closing_brl_cents
    p["opening_difference_local_cents"]=p.opening_local_cents-p.reconstructed_local_opening_cents
    p["closing_difference_local_cents"]=p.closing_local_cents-p.reconstructed_local_closing_cents
    p["movement_difference_local_cents"]=p.net_movement_local_cents-p.transaction_net_local_cents
    p["movement_difference_brl_cents"]=p.net_movement_brl_cents-p.transaction_net_brl_cents
    p["transaction_gl_difference_brl_cents"]=p.transaction_net_brl_cents-p.gl_cash_net_brl_cents
    p["fx_difference_brl_cents"]=p.fx_effect_brl_cents-p.gl_fx_effect_brl_cents
    p["rollforward_difference_brl_cents"]=p.closing_brl_cents-(p.opening_brl_cents+p.net_movement_brl_cents+p.fx_effect_brl_cents)
    p["rollforward_difference_local_cents"]=p.closing_local_cents-(p.opening_local_cents+p.net_movement_local_cents)
    r=rates[["date","currency","brl_per_unit"]]
    p=p.merge(r,on=["date","currency"],how="left",validate="many_to_one")
    if p.brl_per_unit.isna().any():
        raise RuntimeError("Missing FX rate in approved daily grid")
    p["rate_matches"]=np.isclose(p.closing_fx_rate.to_numpy(dtype=float),p.brl_per_unit.to_numpy(dtype=float),rtol=0,atol=1e-10)
    expected=np.rint(p.closing_local_cents.to_numpy(dtype=float)*p.brl_per_unit.to_numpy(dtype=float)).astype("int64")
    p["translation_difference_brl_cents"]=p.closing_brl_cents-pd.Series(expected,index=p.index,dtype="Int64")
    diffs=[c for c in p if "difference_" in c]
    ok=p[diffs].notna().all(axis=1)&p[diffs].eq(0).all(axis=1)&p.rate_matches
    p["status"]=np.where(ok,"MATCHED","EXCEPTION")
    p["position_key"]=p.bank_account_id+"|"+p.date.dt.strftime("%Y-%m-%d")
    for c in diffs:
        bad=p[c].ne(0)|p[c].isna()
        control(not bad.any(),f"Daily {c} is zero","DAILY",f"exceptions={int(bad.sum())}")
        add_exceptions(p,bad,"DAILY","position_key",c,c if c.endswith("_brl_cents") else None)
    control(p.rate_matches.all(),"Existing synthetic closing rates match source","DAILY")
    add_exceptions(p,~p.rate_matches,"DAILY","position_key","FX rate mismatch")
    control(ok.all(),"All bank account-days reconcile in both currencies","DAILY",f"matched={ok.sum():,}; exceptions={(~ok).sum():,}")
    REPORTS["02_daily_bank_reconciliation"]=p
    return p

# =============================================================================
# 08 - ACCOUNTS RECEIVABLE AND PAYABLE RECONCILIATION
# =============================================================================
# Reconstruct settlement history from actual bank movements. Full outer
# join detects orphan payments, but unpaid invoices correctly receive zero
# observed settlement. Outstanding invoices are operational exposures, not
# unmatched bank transactions. Preserve invoice-level carrying amounts.
def reconcile_invoices():
    t=TABLES["fact_bank_transaction"]
    g=TABLES["fact_general_ledger"]
    result=[]
    for kind,table,account,sign,counterparty,category in [
        ("AR","fact_accounts_receivable_snapshot","1200",1,"customer_id","CUSTOMER_RECEIPTS"),
        ("AP","fact_accounts_payable_snapshot","2100",-1,"supplier_id","SUPPLIER_PAYMENTS")]:
        d=TABLES[table].copy()
        s=t[t.source.eq(kind)].copy()
        d=d.rename(columns={counterparty:"partner_id"})
        # Match individual transaction relationships to invoice.
        linked=s.merge(d[["invoice_id","bank_account_id","currency","issue_date"]],left_on="source_id",right_on="invoice_id",
                       how="left",validate="many_to_one",suffixes=("","_invoice"),indicator=True)
        valid=linked._merge.eq("both")&linked.bank_account_id.eq(linked.bank_account_id_invoice).fillna(False)&linked.currency.eq(linked.currency_invoice).fillna(False)&linked.date.ge(linked.issue_date).fillna(False)&linked.cash_flow_category.eq(category)
        control(valid.all(),f"{kind}: each settlement references correct invoice, bank, currency and category","SUBLEDGER")
        add_exceptions(linked,~valid,"SUBLEDGER","transaction_id",f"{kind} invalid settlement reference")
        by=s.groupby("source_id",as_index=False).agg(bank_local=("amount_local_cents","sum"),bank_brl=("amount_brl_cents","sum"),
                                                     observed_settlements=("transaction_id","size"),bank_last_payment=("date","max"))
        by["bank_local"]*=sign
        by["bank_brl"]*=sign
        m=d.merge(by,left_on="invoice_id",right_on="source_id",how="outer",validate="one_to_one",indicator=True)
        for c in ["bank_local","bank_brl","observed_settlements"]:
            m[c]=m[c].fillna(0).astype("Int64")
        m["local_difference_cents"]=(m.paid_local_cents_as_of_cutoff-m.bank_local).astype("Int64")
        m["difference_brl_cents"]=(m.paid_brl_cents_as_of_cutoff-m.bank_brl).astype("Int64")
        m["outstanding_identity_difference_local_cents"]=m.invoice_amount_local_cents-m.paid_local_cents_as_of_cutoff-m.outstanding_local_cents_as_of_cutoff
        m["last_payment_matches"]=m.last_observed_payment_date.eq(m.bank_last_payment)|(m.last_observed_payment_date.isna()&m.bank_last_payment.isna())
        # GL subledger by invoice, excluding realized FX gain/loss.
        # Each AR/AP accrual and settlement uses the same source reference.
        ledger=g[g.account_code.eq(account)].groupby("source_id").signed_brl_cents.sum()*sign
        m["gl_outstanding_brl_cents"]=m.invoice_id.map(ledger).astype("Int64")
        m["outstanding_difference_brl_cents"]=m.outstanding_carrying_brl_cents_as_of_cutoff-m.gl_outstanding_brl_cents
        ok=m._merge.ne("right_only")&m.local_difference_cents.eq(0).fillna(False)&m.difference_brl_cents.eq(0).fillna(False)&m.outstanding_identity_difference_local_cents.eq(0).fillna(False)&m.outstanding_difference_brl_cents.eq(0).fillna(False)&m.last_payment_matches
        m["status"]=np.where(ok,"MATCHED","EXCEPTION")
        m["invoice_type"]=kind
        m["invoice_key"]=m.invoice_id.fillna(m.source_id)
        control(ok.all(),f"{kind}: invoice-level settlement and outstanding carrying amounts reconcile","SUBLEDGER",
                f"invoices={len(m):,}; exceptions={(~ok).sum():,}")
        control(ledger.index.isin(d.invoice_id).all(),f"{kind}: no orphan invoice GL carrying balance","SUBLEDGER")
        add_exceptions(m,~ok,"SUBLEDGER","invoice_key",f"{kind} invoice reconciliation exception","difference_brl_cents")
        result.append(m.drop(columns="_merge"))
    output=pd.concat(result,ignore_index=True)
    REPORTS["03_ar_ap_invoice_reconciliation"]=output
    # Check the derived bridge is the exact alternative view of original
    # settlement transactions. Never add these values to the main cash fact.
    bridge=TABLES["fact_ar_ap_settlement_bridge"]
    cash=t[t.source.isin(["AR","AP"])].set_index("transaction_id").amount_brl_cents
    alternate=bridge.set_index("transaction_id").amount_brl_cents
    a,b=cash.align(alternate,join="outer")
    control(bridge.transaction_id.is_unique and a.notna().all() and b.notna().all() and a.eq(b).all(),
            "Module 03 settlement bridge matches bank transaction subset","SUBLEDGER")
    return output

# =============================================================================
# 09 - OTHER OPERATIONAL AND FINANCING SETTLEMENTS
# =============================================================================
# Construct expected observed cash events from subledger facts. Match bank,
# source reference, category and payment date at integer-cent precision.
# Future contractual installments and unmatured instruments are not actuals.
# Equity and other operating income have no independent subledger in module
# 01; they are covered by exact bank/GL reconciliation, not fabricated here.
def reconcile_other_events():
    expected=[]
    def event(bank,source,ref,category,d,value):
        if pd.isna(d) or pd.isna(value) or int(value)==0:
            return
        expected.append({"bank_account_id":bank,"source":source,"source_id":ref,
                         "cash_flow_category":category,"date":d,"expected_brl_cents":int(value)})
    for table,source,cat in [("fact_payroll_obligation","PAYROLL","PAYROLL"),("fact_tax_obligation","TAX","TAXES")]:
        for r in TABLES[table].itertuples():
            event(r.bank_account_id,source,r.obligation_id,cat,r.payment_date,-r.paid_brl_cents_as_of_cutoff)
    for r in TABLES["fact_fixed_asset"].itertuples():
        event(r.bank_account_id,"CAPEX",r.asset_id,"CAPEX",r.acquisition_date,-r.acquisition_brl_cents)
        event(r.bank_account_id,"CAPEX",r.asset_id,"ASSET_SALE",r.disposal_date,r.disposal_proceeds_brl_cents)
    for r in TABLES["fact_investment"].itertuples():
        event(r.bank_account_id,"INVESTMENT",r.investment_id,"INVESTMENT_APPLICATION",r.application_date,-r.principal_brl_cents)
        event(r.bank_account_id,"INVESTMENT",r.investment_id,"INVESTMENT_REDEMPTION",r.redemption_date,r.redemption_brl_cents_as_of_cutoff)
    for r in TABLES["fact_debt_event"].itertuples():
        if r.status!="REALIZED":
            continue
        event(r.bank_account_id,"DEBT",r.loan_id,"DEBT_DRAW",r.event_date,r.principal_draw_brl_cents)
        event(r.bank_account_id,"DEBT",r.loan_id,"DEBT_PRINCIPAL",r.event_date,-r.principal_paid_brl_cents)
        event(r.bank_account_id,"DEBT",r.loan_id,"INTEREST_PAID",r.event_date,-r.interest_paid_brl_cents)
    exp=pd.DataFrame(expected)
    keys=["bank_account_id","source","source_id","cash_flow_category","date"]
    checked_unique(exp,keys,"Expected operational settlement")
    t=TABLES["fact_bank_transaction"]
    scope=t.source.isin(["PAYROLL","TAX","CAPEX","INVESTMENT","DEBT"])
    obs=t.loc[scope,keys+["transaction_id","amount_brl_cents"]].copy()
    checked_unique(obs,keys,"Observed operational settlement")
    a=exp.merge(obs,on=keys,how="outer",validate="one_to_one",indicator=True)
    a["difference_brl_cents"]=(a.amount_brl_cents-a.expected_brl_cents).astype("Int64")
    ok=a._merge.eq("both")&a.difference_brl_cents.eq(0).fillna(False)
    a["status"]=np.where(ok,"MATCHED","EXCEPTION")
    a["event_key"]=a.source_id+"|"+a.cash_flow_category+"|"+a.date.dt.strftime("%Y-%m-%d")
    add_exceptions(a,~ok,"OPERATIONAL","event_key","Nontrade subledger settlement mismatch","difference_brl_cents")
    control(ok.all(),"Payroll, taxes, CAPEX, investments and debt settlements match bank","OPERATIONAL",
            f"events={len(a):,}; exceptions={(~ok).sum():,}")
    REPORTS["04_other_settlement_reconciliation"]=a.drop(columns="_merge")
    other=t[~t.source.isin(["AR","AP","PAYROLL","TAX","CAPEX","INVESTMENT","DEBT"])].copy()
    control(other.source.isin(["EQUITY","OTHER_INCOME"]).all(),"Unlinked operational sources limited to declared GL-only categories","OPERATIONAL")
    report(f"[INFO] {len(other):,} equity/other-income transactions covered by bank-to-GL controls only.")
    REPORTS["05_gl_only_source_transactions"]=other
    return a

# =============================================================================
# 10 - BANK, COMPANY AND MONTHLY RECONCILIATION KPIs
# =============================================================================
# Sum reporting-currency flows, but never sum balances over dates.
# Ratios use counts of records, not financially netted differences.
def build_kpis(t,p,invoice,other,end):
    banks=TABLES["dim_bank_account"]
    tx=t[t.bank_record_exists].copy()
    tx["is_matched"]=tx.status.eq("MATCHED")
    tx["abs_brl_cents"]=tx.amount_brl_cents.abs()
    tx["matched_brl_cents"]=tx.abs_brl_cents.where(tx.is_matched,0)
    daily=p.copy()
    daily["is_matched"]=daily.status.eq("MATCHED")
    daily["abs_closing_difference_brl_cents"]=daily.closing_difference_brl_cents.abs()
    bank_tx=tx.groupby("bank_account_id",as_index=False).agg(
        bank_transactions=("transaction_id","size"),matched_transactions=("is_matched","sum"),
        gross_activity_brl_cents=("abs_brl_cents","sum"),
        matched_gross_activity_brl_cents=("matched_brl_cents","sum"))
    bank_day=daily.groupby("bank_account_id",as_index=False).agg(
        account_days=("date","size"),matched_account_days=("is_matched","sum"),
        max_abs_closing_difference_brl_cents=("abs_closing_difference_brl_cents","max"))
    close=daily[daily.date.eq(end)][["bank_account_id","closing_local_cents","closing_brl_cents","reconstructed_gl_closing_brl_cents","closing_difference_brl_cents"]]
    bank=banks[["bank_account_id","company_id","business_unit_id","bank_name","currency"]].merge(bank_tx,on="bank_account_id",how="left",validate="one_to_one")
    for c in ["bank_transactions","matched_transactions","gross_activity_brl_cents","matched_gross_activity_brl_cents"]:
        bank[c]=bank[c].fillna(0).astype("Int64")
    bank=bank.merge(bank_day,on="bank_account_id",validate="one_to_one").merge(close,on="bank_account_id",validate="one_to_one")
    bank["transaction_match_pct"]=100*bank.matched_transactions/bank.bank_transactions.mask(bank.bank_transactions.eq(0))
    bank["daily_match_pct"]=100*bank.matched_account_days/bank.account_days
    bank["gross_value_match_pct"]=100*bank.matched_gross_activity_brl_cents/bank.gross_activity_brl_cents.mask(bank.gross_activity_brl_cents.eq(0))
    REPORTS["06_bank_reconciliation_kpis"]=bank
    company=bank.groupby("company_id",as_index=False).agg(
        bank_accounts=("bank_account_id","size"),bank_transactions=("bank_transactions","sum"),
        matched_transactions=("matched_transactions","sum"),account_days=("account_days","sum"),
        matched_account_days=("matched_account_days","sum"),gross_activity_brl_cents=("gross_activity_brl_cents","sum"),
        closing_brl_cents=("closing_brl_cents","sum"),gl_closing_brl_cents=("reconstructed_gl_closing_brl_cents","sum"),
        max_abs_closing_difference_brl_cents=("max_abs_closing_difference_brl_cents","max"))
    company["transaction_match_pct"]=100*company.matched_transactions/company.bank_transactions
    company["daily_match_pct"]=100*company.matched_account_days/company.account_days
    REPORTS["07_company_reconciliation_kpis"]=company
    # Monthly control uses first opening and last closing per individual bank.
    daily["month"]=daily.date.dt.to_period("M").dt.start_time
    monthly=daily.sort_values(["bank_account_id","date"]).groupby(["bank_account_id","month","company_id","currency"],as_index=False).agg(
        account_days=("date","size"),matched_account_days=("is_matched","sum"),
        opening_brl_cents=("opening_brl_cents","first"),net_movement_brl_cents=("net_movement_brl_cents","sum"),
        fx_effect_brl_cents=("fx_effect_brl_cents","sum"),closing_brl_cents=("closing_brl_cents","last"),
        gl_closing_brl_cents=("reconstructed_gl_closing_brl_cents","last"))
    monthly["daily_match_pct"]=100*monthly.matched_account_days/monthly.account_days
    orig=TABLES["fact_bank_position_monthly"].copy()
    orig["month"]=orig.last_date.dt.to_period("M").dt.start_time
    merge=monthly.merge(orig[["bank_account_id","month","closing_brl_cents","net_movement_brl_cents","fx_effect_brl_cents"]],
                        on=["bank_account_id","month"],how="outer",suffixes=("","_model03"),indicator=True,validate="one_to_one")
    control(merge._merge.eq("both").all() and all(merge[x].eq(merge[x+"_model03"]).fillna(False).all()
                for x in ["closing_brl_cents","net_movement_brl_cents","fx_effect_brl_cents"]),
            "Monthly recomputed bank bridge matches Module 03","KPI")
    REPORTS["08_monthly_reconciliation_kpis"]=monthly
    counts=[
        ("Cash transactions",len(t),int(t.status.eq("MATCHED").sum())),
        ("Bank account-days",len(p),int(p.status.eq("MATCHED").sum())),
        ("AP/AR invoices",len(invoice),int(invoice.status.eq("MATCHED").sum())),
        ("Other subledger events",len(other),int(other.status.eq("MATCHED").sum())),
    ]
    metrics=pd.DataFrame(counts,columns=["control_population","total_records","matched_records"])
    metrics["exception_records"]=metrics.total_records-metrics.matched_records
    metrics["match_pct"]=100*metrics.matched_records/metrics.total_records
    REPORTS["09_reconciliation_summary"]=metrics
    return bank,company,monthly,metrics

# =============================================================================
# 11 - EXECUTIVE BANK RECONCILIATION DASHBOARD
# =============================================================================
# Dark financial visual identity: blue for bank, cyan for GL, purple for
# reconciliation rates. Export PNG before rendering in Spyder Plots.
def dashboard(path,bank,company,monthly,metrics,status):
    with plt.rc_context({"figure.facecolor":"#10141d","axes.facecolor":"#151d2a",
                         "text.color":"#edf2fa","axes.labelcolor":"#d6e1ef",
                         "xtick.color":"#b5c5d9","ytick.color":"#b5c5d9",
                         "axes.edgecolor":"#344158","font.size":10}):
        fig,axes=plt.subplots(2,2,figsize=(14,8.5),layout="constrained")
        y=np.arange(len(bank))
        labels=bank.bank_account_id.tolist()
        ax=axes[0,0]
        ax.barh(y-.19,bank.closing_brl_cents.astype(float)/1e8,height=.36,color="#3c86f4",label="Bank")
        ax.barh(y+.19,bank.reconstructed_gl_closing_brl_cents.astype(float)/1e8,height=.36,color="#16c7db",label="GL")
        ax.set_yticks(y,labels)
        ax.invert_yaxis()
        ax.set_xlabel("Closing cash (BRL millions)")
        ax.set_title("Bank vs accounting closing balance",loc="left")
        ax.legend(facecolor="#151d2a",edgecolor="#344158",labelcolor="#e5edf7")
        ax=axes[0,1]
        rates=metrics.match_pct.to_numpy(dtype=float)
        bars=ax.barh(metrics.control_population,rates,color="#ab85ef")
        ax.bar_label(bars,labels=[f"{v:.2f}%" for v in rates],padding=4,color="#edf2fa")
        ax.set_xlim(0,110)
        ax.set_xlabel("Matching rate (%)")
        ax.set_title("Reconciliation coverage by population",loc="left")
        ax.invert_yaxis()
        ax=axes[1,0]
        timeline=monthly.groupby("month",as_index=False).agg(bank=("closing_brl_cents","sum"),gl=("gl_closing_brl_cents","sum"))
        ax.plot(timeline.month,timeline.bank.astype(float)/1e8,color="#3c86f4",linewidth=3,label="Bank closing")
        ax.plot(timeline.month,timeline.gl.astype(float)/1e8,color="#16c7db",linestyle="--",linewidth=1.6,label="GL closing")
        ax.set_ylabel("BRL millions")
        ax.set_title("Consolidated bank and GL balance",loc="left")
        ax.legend(facecolor="#151d2a",edgecolor="#344158",labelcolor="#e5edf7")
        ax=axes[1,1]
        bars=ax.barh(company.company_id,company.gross_activity_brl_cents.astype(float)/1e8,color=["#347ce0","#56a3ff","#7957cc"][:len(company)] if len(company)<=3 else "#347ce0")
        ax.bar_label(bars,labels=[f"{v/1e8:,.1f}" for v in company.gross_activity_brl_cents],padding=4,color="#edf2fa")
        ax.set_xlim(0,max(float(company.gross_activity_brl_cents.max())/1e8*1.2,1))
        ax.set_xlabel("Gross cash activity (BRL millions)")
        ax.set_title("Gross cash activity by company",loc="left")
        for ax in axes.flat:
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(alpha=.13)
            ax.set_axisbelow(True)
        fig.suptitle(f"Bank Reconciliation | {status}\nSynthetic Treasury & General Ledger",fontsize=17,fontweight="bold")
        fig.savefig(path,dpi=170,bbox_inches="tight")
        if SHOW_PLOTS:
            plt.show()
        else:
            plt.close(fig)

# =============================================================================
# 12 - VERSIONED EXPORT AND RECONCILIATION MANIFEST
# =============================================================================
# Export row-level evidence and exceptions, even when integrity checks fail.
# A failed run is never marked ready for the next cash flow module.
def export(status,manifest=None,error=None):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    REPORTS["10_exception_register"]=pd.DataFrame(EXCEPTIONS,columns=["section","record_key","bank_account_id","date","currency","reason","difference_brl_cents"])
    REPORTS["11_reconciliation_controls"]=pd.DataFrame(CHECKS,columns=["section","control","status","detail"])
    files=[]
    for name,df in REPORTS.items():
        path=OUTPUT_DIR/f"{name}.csv"
        df.to_csv(path,index=False,encoding="utf-8",date_format="%Y-%m-%d")
        files.append({"file":path.name,"rows":len(df),"sha256":hash_file(path)})
    counts=pd.Series([x["status"] for x in CHECKS],dtype="string").value_counts()
    data={"module":"04_BANK_RECONCILIATION","version":"1.0.0","recon_run_id":RUN_ID,"status":status,
          "ready_for_direct_cash_flow":status=="PASSED","process_run":PROCESS_DIR.name if PROCESS_DIR else None,
          "process_manifest_sha256":hash_file(PROCESS_DIR/"manifest.json") if PROCESS_DIR else None,
          "source_run":manifest.get("source_run") if manifest else None,
          "reporting_currency":"BRL","monetary_unit":"integer cents","checks_passed":int(counts.get("PASS",0)),
          "critical_failures":int(counts.get("FAIL",0)),"exception_rows":len(EXCEPTIONS),
          "source_limitations":"Synthetic bank and accounting feeds share a generator; no external bank confirmation or fuzzy matching.",
          "error":str(error) if error else None,"files":files}
    if "09_reconciliation_summary" in REPORTS:
        data["populations"]=REPORTS["09_reconciliation_summary"].to_dict(orient="records")
    report("\n"+"="*90)
    report(f"04 - BANK RECONCILIATION | {status}")
    report(f"Processed source        : {data['process_run']}")
    report(f"Passed controls         : {data['checks_passed']}")
    report(f"Critical failures       : {data['critical_failures']}")
    report(f"Row-level exceptions    : {len(EXCEPTIONS)}")
    if "09_reconciliation_summary" in REPORTS:
        for r in REPORTS["09_reconciliation_summary"].itertuples():
            report(f"{r.control_population:<24}: {r.matched_records:,} / {r.total_records:,} ({r.match_pct:.2f}%)")
        bank=REPORTS["06_bank_reconciliation_kpis"]
        report(f"Accounts reconciled     : {len(bank):,}")
        report(f"Bank closing cash (BRL) : {bank.closing_brl_cents.sum()/100:,.2f}")
        report(f"GL closing cash (BRL)   : {bank.reconstructed_gl_closing_brl_cents.sum()/100:,.2f}")
        report(f"Maximum daily closing difference (cents): {bank.max_abs_closing_difference_brl_cents.max():,}")
        chart=OUTPUT_DIR/"12_bank_reconciliation_dashboard.png"
        dashboard(chart,bank,REPORTS["07_company_reconciliation_kpis"],REPORTS["08_monthly_reconciliation_kpis"],REPORTS["09_reconciliation_summary"],status)
        files.append({"file":chart.name,"sha256":hash_file(chart),"type":"CHART"})
    data["execution_seconds"]=round(time.perf_counter()-T0,2)
    (OUTPUT_DIR/"reconciliation_manifest.json").write_text(json.dumps(data,indent=2,default=str),encoding="utf-8")
    report(f"Execution seconds       : {data['execution_seconds']:.2f}")
    report(f"Report directory        : {OUTPUT_DIR}")
    report("="*90)
    write_log()
    return data

def write_log():
    (ROOT/"LOGS").mkdir(parents=True,exist_ok=True)
    (ROOT/"LOGS"/f"04_BANK_RECONCILIATION_{RUN_ID}.txt").write_text("\n".join(LOG),encoding="utf-8")

# =============================================================================
# 13 - INDEPENDENT EXECUTION PIPELINE
# =============================================================================
# No dependency on Python variables left by previous scripts. Critical
# structural failures produce failed reports and stop the next stage.
def main():
    global PROCESS_DIR,OUTPUT_DIR
    if not ROOT.is_dir():
        raise FileNotFoundError(f"Project root does not exist: {ROOT}")
    OUTPUT_DIR=ROOT/"OUTPUT"/"REPORTS"/"BANK_RECONCILIATION"/f"RECON_{RUN_ID}"
    report("="*90)
    report("CORPORATE CASH FLOW & PREDICTIVE ANALYTICS")
    report("04 - BANK RECONCILIATION")
    report("="*90)
    manifest=None
    try:
        PROCESS_DIR,manifest=load_model()
        start=pd.Timestamp(manifest["historical_start"])
        end=pd.Timestamp(manifest["historical_end"])
        validate_structure(start,end)
        t=reconcile_transactions()
        p=reconcile_daily(start,end)
        invoice=reconcile_invoices()
        other=reconcile_other_events()
        build_kpis(t,p,invoice,other,end)
        status="FAILED" if any(c["status"]=="FAIL" for c in CHECKS) or EXCEPTIONS else "PASSED"
    except Exception as error:
        report(traceback.format_exc())
        if not any(c["status"]=="FAIL" for c in CHECKS):
            control(False,"Execution completed without exception","EXECUTION",str(error))
        export("FAILED",manifest,error)
        raise
    result=export(status,manifest)
    if status=="FAILED":
        raise RuntimeError("Reconciliation failed. Review exceptions before Module 05.")
    return result

if __name__=="__main__":
    RECONCILIATION_MANIFEST=main()

# =============================================================================
# END OF MODULE
# =============================================================================
