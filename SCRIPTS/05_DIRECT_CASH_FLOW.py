# -*- coding: utf-8 -*-
# =============================================================================
# PROJECT     : Corporate Cash Flow & Predictive Analytics
# MODULE      : 05_DIRECT_CASH_FLOW
# AUTHOR      : Maxine Garcez, MBA
# INSTITUTION : USP/ESALQ
# PROGRAM     : MBA Data Science & Analytics
# VERSION     : 1.0.0
# DATE        : 2026-12-29
# ENVIRONMENT : Windows | Python | Spyder
#
# OBJECTIVE:
# Construct the managerial DIRECT cash flow statement from reconciled,
# observed bank transactions and bank balances. Produce multi-entity views,
# actual-versus-budget comparisons, and executive visualizations.
#
# INPUT:
#   - Module 03 processed financial model and manifest.
#   - Module 04 passed bank reconciliation and manifest for the same model.
# OUTPUT:
#   - Daily bank detail (native and BRL), consolidated reporting statements
#     for daily / weekly / monthly / quarterly / annual frequencies.
#   - Actual vs Budget at monthly, quarterly and annual frequencies.
#   - Annual consolidated statement, dashboard, waterfall, controls, manifest.
#
# BUSINESS RULES:
#   - Direct method: actual cash settlement, not accrual revenue or expense.
#   - BRL reporting, BRL/USD bank accounts; FX is a separate noncash bridge.
#   - Opening/closing balances are semi-additive: first/last in each period.
#   - Operating cash includes interest paid per declared managerial policy.
#   - Acquisitions and redemptions of non-cash-equivalent investments are
#     investing flows; loan drawdowns and principal are financing flows.
#   - No external data, statutory cash flow compliance claim, or forecast.
#   - Budget is a signed monthly cash-flow plan in BRL. No daily/weekly
#     allocation or planned opening/closing cash or FX is invented.
#   - Future actual and variance values are NULL, not zero.
#   - Reporting scopes overlap. Filter ONE scope_type before aggregation.
#   - Individual categories and totals are alternative reporting levels;
#     never sum detail and subtotal rows in the statement/variance displays.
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
try:
    import plotly.graph_objects as go
except ImportError:
    go=None  # Optional interactive export; static plots always generated.

# =============================================================================
# 02 - PROJECT CONFIGURATION AND CASH FLOW CLASSIFICATION
# =============================================================================
ROOT = Path(os.environ.get(
    "CASHFLOW_PROJECT_ROOT",
    str(Path(__file__).resolve().parents[1])
))
PROCESS_OVERRIDE = os.environ.get("CASHFLOW_PROCESS_RUN","").strip()
RECON_OVERRIDE = os.environ.get("CASHFLOW_RECON_RUN","").strip()
SHOW_PLOTS = True
RUN_ID=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
T0=time.perf_counter()
LOG=[]
CHECKS=[]
TABLES={}
OUTPUTS={}
PROCESS_DIR=None
RECON_DIR=None
OUTPUT_DIR=None

# Order follows the managerial statement. Amounts for outflows are negative.
CATEGORIES={
    "CUSTOMER_RECEIPTS":("OPERATING",1,"Customer receipts"),
    "OTHER_OPERATING_RECEIPTS":("OPERATING",1,"Other operating receipts"),
    "SUPPLIER_PAYMENTS":("OPERATING",-1,"Supplier payments"),
    "PAYROLL":("OPERATING",-1,"Payroll"),
    "TAXES":("OPERATING",-1,"Taxes"),
    "INTEREST_PAID":("OPERATING",-1,"Interest paid"),
    "ASSET_SALE":("INVESTING",1,"Asset sales"),
    "INVESTMENT_REDEMPTION":("INVESTING",1,"Investment redemptions"),
    "CAPEX":("INVESTING",-1,"Capital expenditures"),
    "INVESTMENT_APPLICATION":("INVESTING",-1,"Investment applications"),
    "DEBT_DRAW":("FINANCING",1,"Debt proceeds"),
    "CAPITAL_CONTRIBUTION":("FINANCING",1,"Capital contributions"),
    "DEBT_PRINCIPAL":("FINANCING",-1,"Debt principal repayment"),
    "DIVIDENDS":("FINANCING",-1,"Dividends paid"),
}

def category_col(category):
    return category.lower()+"_brl_cents"

CATEGORY_COLS=[category_col(c) for c in CATEGORIES]
TOTAL_COLS=[
    "operating_inflows_brl_cents","operating_outflows_brl_cents","operating_cash_flow_brl_cents",
    "investing_inflows_brl_cents","investing_outflows_brl_cents","investing_cash_flow_brl_cents",
    "financing_inflows_brl_cents","financing_outflows_brl_cents","financing_cash_flow_brl_cents",
    "net_cash_flow_before_fx_brl_cents",
]
FLOW_COLS=CATEGORY_COLS+TOTAL_COLS
SCOPES=["CONSOLIDATED","COMPANY","BUSINESS_UNIT","BANK","BANK_ACCOUNT","CURRENCY"]
REQUIRED=[
    "dim_company","dim_business_unit","dim_bank_account","dim_cash_flow_category",
    "fact_bank_transaction","fact_bank_balance_daily","fact_budget_monthly",
    "fact_cash_flow_monthly_comparison",
]

# =============================================================================
# 03 - LOGGING, INTEGRITY AND RECONCILIATION CONTROLS
# =============================================================================
def report(message=""):
    print(message)
    LOG.append(str(message))

def check(condition,name,section):
    passed=bool(condition)
    CHECKS.append({"section":section,"control":name,"status":"PASS" if passed else "FAIL"})
    report(f"[{'PASS' if passed else 'FAIL'}] {name}")
    if not passed:
        raise RuntimeError(name)

def same(left,right,name,section):
    """Exact comparison of monetary series and complete key populations."""
    a,b=left.align(right,join="outer")
    check(a.notna().all() and b.notna().all() and a.eq(b).all(),name,section)

def sha(path):
    digest=hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda:file.read(1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def load_csv(path):
    """Read audited source data without losing string identifiers or cents."""
    df=pd.read_csv(path,dtype="string",keep_default_na=False)
    for col in df:
        v=df[col].mask(df[col].str.strip().eq(""))
        if col in {"date","period","month_start","month_end","period_start","period_end"} or col.endswith("_date"):
            df[col]=pd.to_datetime(v,format="%Y-%m-%d",errors="raise")
        elif "_cents" in col:
            if not v.dropna().str.fullmatch(r"[+-]?\d+(?:\.0+)?").all():
                raise ValueError(f"Invalid integer cents: {path.name}.{col}")
            df[col]=pd.to_numeric(v,errors="raise").astype("Int64")
        elif col in {"month_key","date_key"}:
            df[col]=pd.to_numeric(v,errors="raise").astype("Int64")
        elif col in {"actual_available","budget_available","comparison_available"}:
            if not v.dropna().isin(["True","False"]).all():
                raise ValueError(f"Invalid availability flag: {path.name}.{col}")
            df[col]=v.map({"True":True,"False":False}).astype("boolean")
        else:
            df[col]=v
    return df

# =============================================================================
# 04 - VERIFY PROCESSED SOURCE AND PASSED BANK RECONCILIATION
# =============================================================================
# Select the latest complete process; require the latest matching bank
# reconciliation to pass. Do not use a previous passed report instead of a
# later matching failed report. Verify all manifest-listed hashes.
def discover():
    global PROCESS_DIR,RECON_DIR
    base=ROOT/"DATA"/"PROCESSED"
    check(base.is_dir(),"Processed source directory exists","SOURCE")
    choices=sorted((p for p in base.glob("PROCESS_*") if p.is_dir()),reverse=True)
    if PROCESS_OVERRIDE:
        check(bool(re.fullmatch(r"PROCESS_\d{8}_\d{6}_\d{6}",PROCESS_OVERRIDE)),"Explicit process run name valid","SOURCE")
        choices=[base/PROCESS_OVERRIDE]
    for folder in choices:
        path=folder/"manifest.json"
        if not path.is_file():
            report(f"[INFO] Incomplete process excluded: {folder.name}")
            continue
        m=read_json(path)
        if m.get("status")=="COMPLETE":
            PROCESS_DIR=folder
            break
    else:
        raise RuntimeError("No completed Module 03 process found")
    check(m.get("module")=="03_FINANCIAL_DATA_ENGINEERING" and
          folder.name=="PROCESS_"+m.get("process_run_id",""),"Module 03 identity and completion verified","SOURCE")
    check(m.get("reporting_currency")=="BRL" and m.get("monetary_unit")=="integer cents" and
          set(m.get("transaction_currencies",[])).issubset({"BRL","USD"}),"Approved currency scope and monetary units","SOURCE")
    entries=m.get("files",[])
    names=[x["file"] for x in entries]
    check(len(names)==len(set(names)) and {n+".csv" for n in REQUIRED}.issubset(names),
          "All required cash flow sources included in manifest","SOURCE")
    for item in entries:
        name=item["file"]
        check(Path(name).name==name and name.endswith(".csv"),f"Safe source name: {name}","SOURCE")
        path=folder/name
        check(path.is_file() and sha(path)==item["sha256"],f"{name}: source checksum valid","SOURCE")
        if path.stem in REQUIRED:
            df=load_csv(path)
            check(len(df)==item["rows"],f"{name}: source row count valid","SOURCE")
            TABLES[path.stem]=df
    reconbase=ROOT/"OUTPUT"/"REPORTS"/"BANK_RECONCILIATION"
    check(reconbase.is_dir(),"Module 04 reconciliation directory exists","SOURCE")
    choices=sorted((p for p in reconbase.glob("RECON_*") if p.is_dir()),reverse=True)
    if RECON_OVERRIDE:
        check(bool(re.fullmatch(r"RECON_\d{8}_\d{6}_\d{6}",RECON_OVERRIDE)),"Explicit reconciliation run name valid","SOURCE")
        choices=[reconbase/RECON_OVERRIDE]
    for folder in choices:
        path=folder/"reconciliation_manifest.json"
        if not path.is_file():
            continue
        r=read_json(path)
        if r.get("process_run")!=PROCESS_DIR.name:
            continue
        RECON_DIR=folder
        break
    else:
        raise RuntimeError("No matching Module 04 reconciliation found; run Module 04 first.")
    check(r.get("module")=="04_BANK_RECONCILIATION" and
          RECON_DIR.name=="RECON_"+r.get("recon_run_id",""),"Module 04 identity verified","SOURCE")
    check(r.get("status")=="PASSED" and r.get("ready_for_direct_cash_flow") is True and
          r.get("critical_failures")==0 and r.get("exception_rows")==0,"Bank reconciliation passed without exceptions","SOURCE")
    check(r.get("process_manifest_sha256")==sha(PROCESS_DIR/"manifest.json"),"Reconciliation refers to exact processed manifest","SOURCE")
    entries=r.get("files",[])
    names=[x["file"] for x in entries]
    check(len(names)==len(set(names)) and "02_daily_bank_reconciliation.csv" in names,
          "Reconciliation evidence manifest is complete for required daily evidence","SOURCE")
    for item in entries:
        name=item["file"]
        check(Path(name).name==name,f"Safe reconciliation name: {name}","SOURCE")
        path=RECON_DIR/name
        check(path.is_file() and sha(path)==item["sha256"],f"{name}: reconciliation checksum valid","SOURCE")
        if path.name=="02_daily_bank_reconciliation.csv":
            evidence=load_csv(path)
            check(len(evidence)==item["rows"] and evidence.status.eq("MATCHED").all(),
                  "All daily reconciliation evidence rows matched","SOURCE")
            TABLES["reconciliation_daily"]=evidence
    return m,r

# =============================================================================
# 05 - SIGNED CASH FLOW FORMULAS
# =============================================================================
# Gross inflow and outflow are sums of category-level cash receipts/payments.
# Outflow stays negative. Net flow excludes FX exactly. No abs() of signed
# values is applied to the core financial statement.
def compute_totals(df):
    for group in ["OPERATING","INVESTING","FINANCING"]:
        g=group.lower()
        positive=[category_col(c) for c,(grp,sign,_) in CATEGORIES.items() if grp==group and sign==1]
        negative=[category_col(c) for c,(grp,sign,_) in CATEGORIES.items() if grp==group and sign==-1]
        df[g+"_inflows_brl_cents"]=df[positive].sum(axis=1,min_count=len(positive)).astype("Int64")
        df[g+"_outflows_brl_cents"]=df[negative].sum(axis=1,min_count=len(negative)).astype("Int64")
        df[g+"_cash_flow_brl_cents"]=df[g+"_inflows_brl_cents"]+df[g+"_outflows_brl_cents"]
    df["net_cash_flow_before_fx_brl_cents"]=df[["operating_cash_flow_brl_cents",
        "investing_cash_flow_brl_cents","financing_cash_flow_brl_cents"]].sum(axis=1,min_count=3).astype("Int64")
    return df

# =============================================================================
# 06 - DAILY DIRECT CASH FLOW BY BANK ACCOUNT
# =============================================================================
# Use reconciled daily positions as complete bank/day spine. Pivot bank
# settlements by category; zero activity within observed dates is valid.
# Native-currency amounts stay only in the bank-account detail table.
def build_daily_bank(start,end):
    p=TABLES["fact_bank_balance_daily"].copy()
    t=TABLES["fact_bank_transaction"]
    bank=TABLES["dim_bank_account"]
    keys=["bank_account_id","date"]
    grid=pd.MultiIndex.from_product([bank.bank_account_id,pd.date_range(start,end)],names=keys)
    actual=p.set_index(keys).index
    check(not p.duplicated(keys).any() and grid.difference(actual).empty and actual.difference(grid).empty,
          "Bank daily spine covers every account/date","DAILY")
    check(t.transaction_id.is_unique and t.date.between(start,end).all() and t.version.eq("ACTUAL").all(),
          "Observed bank transactions are uniquely identified","DAILY")
    check(t.cash_flow_category.isin(CATEGORIES).all(),"Every cash movement is classified","DAILY")
    signs=t.cash_flow_category.map({c:v[1] for c,v in CATEGORIES.items()})
    groups=t.cash_flow_category.map({c:v[0] for c,v in CATEGORIES.items()})
    check(t.cash_flow_group.eq(groups).all() and (t.amount_brl_cents*signs).gt(0).all(),
          "Transaction group and signed amount follow managerial policy","DAILY")
    check(set(TABLES["dim_cash_flow_category"].cash_flow_category)==set(CATEGORIES),
          "Cash flow category dictionary matches approved model","DAILY")
    e=TABLES["reconciliation_daily"].set_index(keys)
    for c in ["opening_brl_cents","closing_brl_cents","net_movement_brl_cents","fx_effect_brl_cents",
              "opening_local_cents","closing_local_cents","net_movement_local_cents"]:
        same(p.set_index(keys)[c],e[c],f"Daily {c} agrees with passed bank reconciliation","DAILY")
    same(e.closing_brl_cents,e.reconstructed_gl_closing_brl_cents,
         "Module 04 bank closing balances match reconstructed GL","DAILY")
    for ccy,amount in [("brl","amount_brl_cents"),("local","amount_local_cents")]:
        pivot=t.groupby(keys+["cash_flow_category"])[amount].sum().unstack("cash_flow_category")
        pivot=pivot.reindex(index=p.set_index(keys).index,columns=list(CATEGORIES)).fillna(0).astype("Int64")
        pivot.columns=[cat.lower()+f"_{ccy}_cents" for cat in pivot.columns]
        p=p.merge(pivot.reset_index(),on=keys,how="left",validate="one_to_one")
    p=compute_totals(p)
    p["net_cash_variation_brl_cents"]=p.net_cash_flow_before_fx_brl_cents+p.fx_effect_brl_cents
    p["cash_bridge_difference_brl_cents"]=p.opening_brl_cents+p.net_cash_variation_brl_cents-p.closing_brl_cents
    local_cols=[c.lower()+"_local_cents" for c in CATEGORIES]
    p["classified_net_local_cents"]=p[local_cols].sum(axis=1).astype("Int64")
    check(p.net_cash_flow_before_fx_brl_cents.eq(p.net_movement_brl_cents).all() and
          p.classified_net_local_cents.eq(p.net_movement_local_cents).all(),
          "Classified direct flows equal net bank movements in BRL and native currency","DAILY")
    check(p.cash_bridge_difference_brl_cents.eq(0).all() and
          (p.opening_local_cents+p.classified_net_local_cents).eq(p.closing_local_cents).all(),
          "Daily direct cash flow bridges opening to closing exactly","DAILY")
    p=p.merge(bank[["bank_account_id","bank_name"]],on="bank_account_id",validate="many_to_one")
    OUTPUTS["01_direct_cash_flow_daily_bank_account"]=p.sort_values(keys).reset_index(drop=True)
    return p

# =============================================================================
# 07 - REPORTING SCOPES (MULTI-ENTITY / MULTI-BANK / MULTI-CURRENCY)
# =============================================================================
# Each scope is an independent rollup of the bank-account facts.
# Consolidation uses BRL only. Currency scope groups by transaction currency
# but still displays BRL value, unlike the native detail table.
def add_scope(df,kind):
    x=df.copy()
    x["scope_type"]=kind
    if kind=="CONSOLIDATED":
        x["scope_id"]="GROUP"
        x["scope_label"]="Consolidated group"
    elif kind=="COMPANY":
        x["scope_id"]=x.company_id
        x["scope_label"]=x.company_id
    elif kind=="BUSINESS_UNIT":
        x["scope_id"]=x.business_unit_id
        x["scope_label"]=x.business_unit_id
    elif kind=="BANK":
        # Synthetic bank name is the bank-level stable business key.
        x["scope_id"]=x.bank_name
        x["scope_label"]=x.bank_name
    elif kind=="BANK_ACCOUNT":
        x["scope_id"]=x.bank_account_id
        x["scope_label"]=x.bank_account_id
    elif kind=="CURRENCY":
        x["scope_id"]=x.currency
        x["scope_label"]=x.currency+" accounts (BRL equivalent)"
    else:
        raise ValueError(kind)
    return x

def build_daily_scopes(bank_daily):
    money=CATEGORY_COLS+["opening_brl_cents","closing_brl_cents","fx_effect_brl_cents"]
    keys=["scope_type","scope_id","scope_label","date"]
    needed=money+["date","company_id","business_unit_id","bank_account_id","bank_name","currency"]
    parts=[]
    for scope in SCOPES:
        scoped=add_scope(bank_daily[needed],scope)
        parts.append(scoped.groupby(keys,as_index=False)[money].sum())
    result=pd.concat(parts,ignore_index=True)
    result=compute_totals(result)
    result["net_cash_variation_brl_cents"]=result.net_cash_flow_before_fx_brl_cents+result.fx_effect_brl_cents
    check((result.opening_brl_cents+result.net_cash_variation_brl_cents).eq(result.closing_brl_cents).all(),
          "All daily reporting scopes bridge opening to closing","SCOPE")
    for kind in SCOPES:
        sub=result[result.scope_type.eq(kind)]
        for c in ["opening_brl_cents","closing_brl_cents","net_cash_flow_before_fx_brl_cents","fx_effect_brl_cents"]:
            same(bank_daily.groupby("date")[c].sum(),sub.groupby("date")[c].sum(),
                 f"{kind}: daily {c} reconciles to all bank accounts","SCOPE")
    return result

# =============================================================================
# 08 - DAILY, WEEKLY, MONTHLY, QUARTERLY AND ANNUAL ACTUAL VIEWS
# =============================================================================
# Weekly periods use Monday-Sunday; first/last historical weeks may be
# partial. Period balance = opening on first observed day and closing on
# final observed day, never a sum of opening/closing across dates.
FREQUENCIES={"DAILY":"D","WEEKLY":"W-SUN","MONTHLY":"M","QUARTERLY":"Q-DEC","ANNUAL":"Y-DEC"}

def period_dates(series,freq):
    # Calendar frequencies are used for Period, not deprecated date offsets.
    period=series.dt.to_period(FREQUENCIES[freq])
    return period.dt.start_time,period.dt.end_time.dt.normalize()

def aggregate_actual(daily,freq):
    x=daily.sort_values(["scope_type","scope_id","date"]).copy()
    x["period_start"],x["period_end"]=period_dates(x.date,freq)
    keys=["scope_type","scope_id","scope_label","period_start","period_end"]
    rules={c:(c,"sum") for c in CATEGORY_COLS+["fx_effect_brl_cents"]}
    rules.update({"observed_start":("date","min"),"observed_end":("date","max"),
        "observed_days":("date","size"),"opening_brl_cents":("opening_brl_cents","first"),
        "closing_brl_cents":("closing_brl_cents","last")})
    out=x.groupby(keys,as_index=False).agg(**rules)
    out=compute_totals(out)
    out["frequency"]=freq
    out["reporting_currency"]="BRL"
    out["version"]="ACTUAL"
    out["is_complete_period"]=out.observed_start.eq(out.period_start)&out.observed_end.eq(out.period_end)
    out["net_cash_variation_brl_cents"]=out.net_cash_flow_before_fx_brl_cents+out.fx_effect_brl_cents
    out["cash_bridge_difference_brl_cents"]=out.opening_brl_cents+out.net_cash_variation_brl_cents-out.closing_brl_cents
    check(out.cash_bridge_difference_brl_cents.eq(0).all(),f"{freq}: all period/scope cash bridges reconcile","AGGREGATION")
    check(out.observed_days.eq((out.observed_end-out.observed_start).dt.days+1).all(),f"{freq}: observed period dates contiguous","AGGREGATION")
    ordered=out.sort_values(["scope_type","scope_id","period_start"])
    prior=ordered.groupby(["scope_type","scope_id"]).closing_brl_cents.shift()
    check(ordered.loc[prior.notna(),"opening_brl_cents"].eq(prior.dropna()).all(),f"{freq}: prior close equals next opening","AGGREGATION")
    same(daily.groupby(["scope_type","scope_id"]).net_cash_flow_before_fx_brl_cents.sum(),
         out.groupby(["scope_type","scope_id"]).net_cash_flow_before_fx_brl_cents.sum(),
         f"{freq}: aggregate cash flows preserve daily totals","AGGREGATION")
    return ordered.reset_index(drop=True)

# =============================================================================
# 09 - DISTINCT MONTHLY BUDGET AND COMMON-PERIOD ACTUAL COMPARISON
# =============================================================================
# Budget is non-overlapping with Actual and has no cash balance/FX fields.
# Zero budget for absent category rows is valid within the documented
# complete plan horizon. Comparison only exists when Actual and plan are
# both available for the entire period.
def build_budget_scopes(start,budget_end):
    b=TABLES["fact_budget_monthly"].copy()
    bank=TABLES["dim_bank_account"]
    check(b.budget_id.is_unique and b.version.eq("BUDGET").all() and b.period.between(start,budget_end).all(),
          "Budget rows are monthly and inside approved planning horizon","BUDGET")
    check(b.period.dt.day.eq(1).all() and b.approved_date.lt(b.period).all(),
          "Budget approved before its month; no daily allocation","BUDGET")
    check(b.cash_flow_category.isin(CATEGORIES).all(),"Budget categories valid","BUDGET")
    group=b.cash_flow_category.map({c:v[0] for c,v in CATEGORIES.items()})
    signs=b.cash_flow_category.map({c:v[1] for c,v in CATEGORIES.items()})
    check(b.cash_flow_group.eq(group).all() and (b.amount_brl_cents*signs).gt(0).all(),
          "Budget category signs and groups match direct method","BUDGET")
    months=pd.date_range(start.to_period("M").start_time,budget_end,freq="MS")
    # Validate that every planned month exists before filling absent categories.
    check(set(months)==set(b.period.unique()),"All budget months covered","BUDGET")
    grid=pd.MultiIndex.from_product([bank.bank_account_id,months],names=["bank_account_id","period"])
    pivot=b.groupby(["bank_account_id","period","cash_flow_category"]).amount_brl_cents.sum().unstack("cash_flow_category")
    check(pivot.index.difference(grid).empty,"All approved plan rows belong to bank/month grid","BUDGET")
    pivot=pivot.reindex(index=grid,columns=list(CATEGORIES)).fillna(0).astype("Int64")
    pivot.columns=CATEGORY_COLS
    detail=pivot.reset_index().merge(bank[["bank_account_id","company_id","business_unit_id","bank_name","currency"]],
                                     on="bank_account_id",validate="many_to_one")
    # Independent reconciliation to the Module 03 monthly view.
    m=TABLES["fact_cash_flow_monthly_comparison"]
    old=m[m.budget_available].pivot(index=["bank_account_id","month_start"],columns="cash_flow_category",values="budget_brl_cents")
    old.index=old.index.set_names(["bank_account_id","period"])
    for c in CATEGORIES:
        same(pivot[category_col(c)],old[c],f"Budget category {c} matches Module 03","BUDGET")
    parts=[]
    for scope in SCOPES:
        x=add_scope(detail,scope)
        parts.append(x.groupby(["scope_type","scope_id","scope_label","period"],as_index=False)[CATEGORY_COLS].sum())
    return compute_totals(pd.concat(parts,ignore_index=True))

def compare_budget(budget_scope,actual,freq):
    x=budget_scope.copy()
    x["period_start"],x["period_end"]=period_dates(x.period,freq)
    keys=["scope_type","scope_id","scope_label","period_start","period_end"]
    b=x.groupby(keys,as_index=False)[CATEGORY_COLS].sum()
    b=compute_totals(b)
    # Source is full calendar months; quarters and years are complete in
    # this project, but check before comparing if horizon is changed.
    coverage=x.groupby(keys,as_index=False).period.nunique().rename(columns={"period":"budget_months"})
    b=b.merge(coverage,on=keys,validate="one_to_one")
    expected={"MONTHLY":1,"QUARTERLY":3,"ANNUAL":12}[freq]
    b["budget_available"]=b.budget_months.eq(expected)
    a=actual[keys+FLOW_COLS+["is_complete_period"]].copy()
    a=a.rename(columns={c:"actual_"+c for c in FLOW_COLS})
    b=b.rename(columns={c:"budget_"+c for c in FLOW_COLS})
    data=b.merge(a,on=keys,how="outer",validate="one_to_one")
    data["actual_available"] = data.is_complete_period.astype("boolean").fillna(False).astype(bool)
    data["budget_available"] = data.budget_available.astype("boolean").fillna(False).astype(bool)
    data["comparison_available"]=data.actual_available&data.budget_available
    data["frequency"]=freq
    data["reporting_currency"]="BRL"
    # No FX or opening/closing comparisons: no budget baseline exists.
    parts=[]
    for order,col in enumerate(FLOW_COLS,1):
        row=data[keys+["frequency","reporting_currency","actual_available","budget_available","comparison_available"]].copy()
        row["line_code"]=col.removesuffix("_brl_cents").upper()
        row["line_type"]="DETAIL" if col in CATEGORY_COLS else "SUBTOTAL"
        row["line_order"]=order
        row["actual_brl_cents"]=data["actual_"+col].where(data.actual_available).astype("Int64")
        row["budget_brl_cents"]=data["budget_"+col].where(data.budget_available).astype("Int64")
        row["variance_brl_cents"]=(row.actual_brl_cents-row.budget_brl_cents).where(row.comparison_available).astype("Int64")
        denom=row.budget_brl_cents.abs().astype("Float64")
        row["variance_pct_of_absolute_budget"]=(100*row.variance_brl_cents.astype("Float64")/denom.mask(denom.eq(0))).where(row.comparison_available)
        parts.append(row)
    out=pd.concat(parts,ignore_index=True)
    check(out.loc[~out.actual_available,"actual_brl_cents"].isna().all() and
          out.loc[~out.actual_available,"variance_brl_cents"].isna().all(),
          f"{freq}: future actual and variance remain null","COMPARISON")
    check(out.loc[out.comparison_available,["actual_brl_cents","budget_brl_cents","variance_brl_cents"]].notna().all().all(),
          f"{freq}: all comparable lines have data","COMPARISON")
    comparable=out[(out.line_code=="NET_CASH_FLOW_BEFORE_FX")&out.actual_available]
    same(actual.set_index(keys).net_cash_flow_before_fx_brl_cents,
         comparable.set_index(keys).actual_brl_cents,
         f"{freq}: Actual-control net flow agrees with direct statement","COMPARISON")
    return out.sort_values(keys+["line_order"]).reset_index(drop=True)

# =============================================================================
# 10 - PRESENTATION STATEMENT AND CASH FLOW LINE DICTIONARY
# =============================================================================
# Ordered long-form presentation table for the consolidated annual view.
# Line roles explicitly distinguish balance, detail, subtotal and FX bridge.
def statement_lines():
    rows=[("opening_brl_cents","Opening cash balance","BALANCE","CASH")]
    for group in ["OPERATING","INVESTING","FINANCING"]:
        g=group.lower()
        for sign in [1,-1]:
            for category,(grp,natural,label) in CATEGORIES.items():
                if grp==group and natural==sign:
                    rows.append((category_col(category),label,"DETAIL",group))
            rows.append((g+("_inflows_brl_cents" if sign==1 else "_outflows_brl_cents"),
                         f"{group.title()} {'inflows' if sign==1 else 'outflows'}","SUBTOTAL",group))
        rows.append((g+"_cash_flow_brl_cents",group.title()+" cash flow","SUBTOTAL",group))
    rows += [("net_cash_flow_before_fx_brl_cents","Net cash flow before FX","SUBTOTAL","CASH"),
             ("fx_effect_brl_cents","FX effect on cash","FX_BRIDGE","CASH"),
             ("net_cash_variation_brl_cents","Net cash variation including FX","SUBTOTAL","CASH"),
             ("closing_brl_cents","Closing cash balance","BALANCE","CASH")]
    return pd.DataFrame([{"line_column":col,"label":label,"line_type":role,"cash_flow_group":grp,"line_order":i}
                         for i,(col,label,role,grp) in enumerate(rows,1)])

def annual_statement(annual,lines):
    a=annual[annual.scope_type.eq("CONSOLIDATED")].copy()
    base=a[["period_start","period_end","scope_id"]]
    result=[]
    for row in lines.itertuples():
        x=base.copy()
        x["line_order"]=row.line_order
        x["line_code"]=row.line_column.removesuffix("_brl_cents").upper()
        x["label"]=row.label
        x["line_type"]=row.line_type
        x["cash_flow_group"]=row.cash_flow_group
        x["amount_brl_cents"]=a[row.line_column].to_numpy()
        x["reporting_currency"]="BRL"
        x["version"]="ACTUAL"
        result.append(x)
    return pd.concat(result,ignore_index=True).sort_values(["period_start","line_order"]).reset_index(drop=True)

# =============================================================================
# 11 - VALIDATE AGAINST MODULE 03 AND FULL HISTORICAL BRIDGE
# =============================================================================
def validate_full(daily,views,comparisons,start,end):
    source=TABLES["fact_bank_transaction"]
    monthly=views["MONTHLY"]
    sub=monthly[monthly.scope_type.eq("BANK_ACCOUNT")].copy()
    sub["month_key"]=pd.to_numeric(sub.period_start.dt.strftime("%Y%m")).astype("Int64")
    old=TABLES["fact_cash_flow_monthly_comparison"]
    old=old[old.actual_available].pivot(index=["bank_account_id","month_key"],columns="cash_flow_category",values="actual_brl_cents")
    ix=sub.set_index(["scope_id","month_key"])
    ix.index=ix.index.set_names(["bank_account_id","month_key"])
    for cat in CATEGORIES:
        same(ix[category_col(cat)],old[cat],f"Monthly Actual {cat} matches Module 03","VALIDATE")
    check(daily.net_cash_flow_before_fx_brl_cents.sum()==source.amount_brl_cents.sum(),
          "All historical direct cash movements equal bank transaction source","VALIDATE")
    total=views["DAILY"]
    group=total[total.scope_type.eq("CONSOLIDATED")].sort_values("period_start")
    opening=int(group.opening_brl_cents.iloc[0])
    closing=int(group.closing_brl_cents.iloc[-1])
    op=int(group.operating_cash_flow_brl_cents.sum())
    inv=int(group.investing_cash_flow_brl_cents.sum())
    fin=int(group.financing_cash_flow_brl_cents.sum())
    fx=int(group.fx_effect_brl_cents.sum())
    check(opening+op+inv+fin+fx==closing,"Full historical consolidated cash bridge reconciles","VALIDATE")
    bank=TABLES["fact_bank_balance_daily"]
    check(closing==int(bank.loc[bank.date.eq(end),"closing_brl_cents"].sum()),"Final consolidated cash equals original bank balance","VALIDATE")
    # No netting across different reporting scopes or balance dates.
    return {"opening_brl_cents":opening,"operating_brl_cents":op,"investing_brl_cents":inv,
            "financing_brl_cents":fin,"net_before_fx_brl_cents":op+inv+fin,"fx_brl_cents":fx,
            "net_variation_brl_cents":op+inv+fin+fx,"closing_brl_cents":closing}

# =============================================================================
# 12 - EXECUTIVE VISUALIZATIONS
# =============================================================================
# BRL millions for presentation; all calculations remain integer cents.
# Budget is shown only for its actual approved horizon; future actuals are
# gaps, not zero bars. Waterfall includes FX separately from real cash flows.
def visuals(folder,views,comp,summary):
    annual=views["ANNUAL"]
    annual=annual[annual.scope_type.eq("CONSOLIDATED")]
    monthly=views["MONTHLY"]
    monthly=monthly[monthly.scope_type.eq("CONSOLIDATED")]
    ab=comp[(comp.scope_type=="CONSOLIDATED")&(comp.line_code=="NET_CASH_FLOW_BEFORE_FX")].sort_values("period_start")
    scale=1e8
    bg="#10141d"
    panel="#151d2a"
    with plt.rc_context({"figure.facecolor":bg,"axes.facecolor":panel,"text.color":"#e5edf7",
                         "axes.labelcolor":"#dce6f3","xtick.color":"#b7c6da","ytick.color":"#b7c6da",
                         "axes.edgecolor":"#435167","font.size":10}):
        fig,axes=plt.subplots(2,2,figsize=(15,9),layout="constrained")
        ax=axes[0,0]
        x=np.arange(len(annual))
        for j,(col,label,color) in enumerate([
            ("operating_cash_flow_brl_cents","Operating","#4289ef"),
            ("investing_cash_flow_brl_cents","Investing","#13c4d8"),
            ("financing_cash_flow_brl_cents","Financing","#ad86f4")]):
            ax.bar(x+(j-1)*.24,annual[col].astype(float)/scale,.23,label=label,color=color)
        ax.set_xticks(x,annual.period_start.dt.year.astype(str))
        ax.set_ylabel("BRL millions")
        ax.set_title("Annual cash flow by activity",loc="left")
        ax.axhline(0,color="#b7c6da",linewidth=.7)
        ax.legend(facecolor=panel,edgecolor="#435167",labelcolor="#e5edf7",fontsize=9)
        ax=axes[0,1]
        ax.plot(monthly.period_end,monthly.closing_brl_cents.astype(float)/scale,color="#4289ef",linewidth=2.6,label="Closing cash")
        ax.set_ylabel("BRL millions")
        ax.set_title("Historical cash balance",loc="left")
        ax=axes[1,0]
        ax.plot(ab.period_start,ab.actual_brl_cents.astype(float)/scale,color="#4289ef",linewidth=1.8,label="Actual")
        ax.plot(ab.period_start,ab.budget_brl_cents.astype(float)/scale,color="#ad86f4",linewidth=1.5,label="Budget")
        ax.axhline(0,color="#b7c6da",linewidth=.7)
        ax.set_ylabel("BRL millions")
        ax.set_title("Monthly net cash flow before FX: Actual vs Budget",loc="left")
        ax.legend(facecolor=panel,edgecolor="#435167",labelcolor="#e5edf7")
        ax=axes[1,1]
        x=np.arange(len(monthly))
        ax.bar(monthly.period_end,monthly.fx_effect_brl_cents.astype(float)/scale,width=19,
               color=np.where(monthly.fx_effect_brl_cents.ge(0),"#12c5d8","#a47cec"))
        ax.axhline(0,color="#b7c6da",linewidth=.7)
        ax.set_ylabel("BRL millions")
        ax.set_title("Monthly FX effect on available cash (noncash bridge)",loc="left")
        for ax in axes.flat:
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(alpha=.12)
            ax.set_axisbelow(True)
        fig.suptitle("Direct Cash Flow | Treasury & FP&A\nSynthetic financial operations • Reporting currency BRL",fontsize=18,fontweight="bold")
        fig.savefig(folder/"dashboard_direct_cash_flow.png",dpi=170,bbox_inches="tight")
        # Distinct and readable opening-to-closing waterfall.
        waterfall,ax=plt.subplots(figsize=(12,6),layout="constrained")
        vals=np.array([summary["opening_brl_cents"],summary["operating_brl_cents"],
                       summary["investing_brl_cents"],summary["financing_brl_cents"],
                       summary["fx_brl_cents"],summary["closing_brl_cents"]],dtype=float)/scale
        labels=["Opening\ncash","Operating","Investing","Financing","FX\neffect","Closing\ncash"]
        running=vals[0]
        bottom=[0.0]
        for value in vals[1:-1]:
            bottom.append(min(running,running+value))
            running+=value
        bottom.append(0.0)
        colors=["#3179d5"]+["#16c7db" if v>=0 else "#ae84ef" for v in vals[1:-1]]+["#3179d5"]
        ax.bar(np.arange(len(vals)),np.abs(vals),bottom=bottom,color=colors,width=.65)
        for i,value in enumerate(vals):
            top=bottom[i]+abs(value)
            ax.text(i,top+max(abs(vals))*0.025,f"{value:+,.2f}" if 0<i<len(vals)-1 else f"{value:,.2f}",ha="center",va="bottom",fontweight="bold")
        for i in range(len(vals)-1):
            level=vals[0]+sum(vals[1:i+1])
            ax.plot([i+.325,i+1-.325],[level,level],color="#a3b4c8",linestyle="--",linewidth=.8)
        ax.set_xticks(np.arange(len(vals)),labels)
        ax.set_ylabel("BRL millions")
        ax.set_ylim(min(0,min(bottom))*1.1,max(np.array(bottom)+np.abs(vals))*1.15)
        ax.set_title(f"Consolidated cash waterfall | {annual.period_start.min():%Y}–{annual.period_end.max():%Y}",loc="left",fontsize=17,fontweight="bold")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.14)
        ax.set_axisbelow(True)
        waterfall.savefig(folder/"cash_flow_waterfall.png",dpi=170,bbox_inches="tight")
        # Offline interactive Plotly export (no CDN, one HTML file).
        if go is not None:
            w=go.Figure(go.Waterfall(
                x=["Opening cash","Operating","Investing","Financing","FX effect","Closing cash"],
                measure=["absolute","relative","relative","relative","relative","total"],
                y=[*vals[:-1],0],text=[f"{v:+,.2f}" if 0<i<len(vals)-1 else f"{v:,.2f}" for i,v in enumerate(vals)],
                textposition="outside",increasing={"marker":{"color":"#16c7db"}},
                decreasing={"marker":{"color":"#ae84ef"}},totals={"marker":{"color":"#3179d5"}},
                connector={"line":{"color":"#a3b4c8"}},hovertemplate="%{x}<br>%{y:,.2f} BRL millions<extra></extra>"))
            w.update_layout(template="plotly_dark",paper_bgcolor=bg,plot_bgcolor=panel,
                            title="Consolidated direct cash flow | Opening to closing",
                            yaxis_title="BRL millions",showlegend=False,height=600,margin=dict(t=70,b=60,l=65,r=45))
            w.write_html(folder/"cash_flow_waterfall_interactive.html",include_plotlyjs=True,full_html=True)
        else:
            report("[INFO] Plotly unavailable; interactive waterfall skipped. Static charts saved.")
        if SHOW_PLOTS:
            plt.show()
        else:
            plt.close(fig)
            plt.close(waterfall)

# =============================================================================
# 13 - VERSIONED EXPORT AND MANIFEST
# =============================================================================
# Reports are independent views for later modules. Never overwrite earlier
# runs. Mark COMPLETE only after all output files and hashes are recorded.
def export(summary,source_manifest,views,comparisons):
    global OUTPUT_DIR
    OUTPUT_DIR=ROOT/"OUTPUT"/"REPORTS"/"DIRECT_CASH_FLOW"/f"CASHFLOW_{RUN_ID}"
    OUTPUT_DIR.mkdir(parents=True,exist_ok=False)
    for freq,data in views.items():
        OUTPUTS["actual_"+freq.lower()]=data
    for freq,data in comparisons.items():
        OUTPUTS["actual_budget_"+freq.lower()]=data
    lines=statement_lines()
    OUTPUTS["cash_flow_line_dictionary"]=lines
    OUTPUTS["annual_consolidated_statement"]=annual_statement(views["ANNUAL"],lines)
    OUTPUTS["consolidated_historical_bridge"]=pd.DataFrame([summary])
    OUTPUTS["direct_cash_flow_controls"]=pd.DataFrame(CHECKS)
    files=[]
    for name,df in OUTPUTS.items():
        path=OUTPUT_DIR/f"{name}.csv"
        df.to_csv(path,index=False,encoding="utf-8",date_format="%Y-%m-%d")
        files.append({"file":path.name,"rows":len(df),"sha256":sha(path)})
        report(f"[SAVED] {path.name:<45} {len(df):>10,} rows")
    visuals(OUTPUT_DIR,views,comparisons["MONTHLY"],summary)
    for name in ["dashboard_direct_cash_flow.png","cash_flow_waterfall.png","cash_flow_waterfall_interactive.html"]:
        path=OUTPUT_DIR/name
        if path.is_file():
            files.append({"file":name,"sha256":sha(path),"type":"VISUAL"})
    m={"module":"05_DIRECT_CASH_FLOW","version":"1.0.0","cashflow_run_id":RUN_ID,"status":"COMPLETE",
       "process_run":PROCESS_DIR.name,"process_manifest_sha256":sha(PROCESS_DIR/"manifest.json"),
       "reconciliation_run":RECON_DIR.name,"reconciliation_manifest_sha256":sha(RECON_DIR/"reconciliation_manifest.json"),
       "source_run":source_manifest["source_run"],"historical_start":source_manifest["historical_start"],
       "historical_end":source_manifest["historical_end"],"budget_end":source_manifest["budget_end"],
       "reporting_currency":"BRL","monetary_unit":"integer cents","controls_passed":len(CHECKS),
       "historical_bridge":summary,"files":files,
       "semantic_rules":["Select only one scope_type before aggregation; scopes overlap.",
                         "Use detail OR subtotal measures, never sum both.",
                         "Opening/closing cash balances are semi-additive over dates.",
                         "Native currencies only in bank-account daily table.",
                         "FX is separate from actual cash movements.",
                         "Weekly periods Monday-Sunday; boundary partial periods are flagged.",
                         "Budget comparison is monthly, quarterly, annual; future actuals null.",
                         "No forecast or budget cash balance/FX baseline in this module."]}
    (OUTPUT_DIR/"cashflow_manifest.json").write_text(json.dumps(m,indent=2),encoding="utf-8")
    return m

def write_log():
    (ROOT/"LOGS").mkdir(parents=True,exist_ok=True)
    (ROOT/"LOGS"/f"05_DIRECT_CASH_FLOW_{RUN_ID}.txt").write_text("\n".join(LOG),encoding="utf-8")

# =============================================================================
# 14 - EXECUTION PIPELINE AND CONSOLIDATED SUMMARY
# =============================================================================
def main():
    if not ROOT.is_dir():
        raise FileNotFoundError(f"Project root does not exist: {ROOT}")
    report("="*90)
    report("CORPORATE CASH FLOW & PREDICTIVE ANALYTICS")
    report("05 - DIRECT CASH FLOW")
    report("="*90)
    try:
        manifest,_=discover()
        start=pd.Timestamp(manifest["historical_start"])
        end=pd.Timestamp(manifest["historical_end"])
        budget_end=pd.Timestamp(manifest["budget_end"])
        check(start.day==1 and end.is_month_end and budget_end.is_month_end and start<=end<=budget_end,
              "Actual/budget window uses complete months","SOURCE")
        bank=build_daily_bank(start,end)
        daily=build_daily_scopes(bank)
        views={freq:aggregate_actual(daily,freq) for freq in FREQUENCIES}
        budget=build_budget_scopes(start,budget_end)
        comparisons={freq:compare_budget(budget,views[freq],freq) for freq in ["MONTHLY","QUARTERLY","ANNUAL"]}
        summary=validate_full(bank,views,comparisons,start,end)
        result=export(summary,manifest,views,comparisons)
        report("\n"+"="*90)
        report("05 - DIRECT CASH FLOW | COMPLETE")
        report(f"Processed source        : {PROCESS_DIR.name}")
        report(f"Reconciliation source   : {RECON_DIR.name}")
        report(f"Bank account-days       : {len(bank):,}")
        report(f"Scope instances         : {daily[['scope_type','scope_id']].drop_duplicates().shape[0]}")
        for freq,data in views.items():
            report(f"{freq.title()+' statement rows':<24}: {len(data):,}")
        report(f"Monthly comparison rows : {len(comparisons['MONTHLY']):,}")
        report("-"*90)
        for label,key in [("Opening cash","opening_brl_cents"),
                          ("Operating cash flow","operating_brl_cents"),
                          ("Investing cash flow","investing_brl_cents"),
                          ("Financing cash flow","financing_brl_cents"),
                          ("Net cash flow before FX","net_before_fx_brl_cents"),
                          ("FX effect","fx_brl_cents"),
                          ("Net cash variation","net_variation_brl_cents"),
                          ("Closing cash","closing_brl_cents")]:
            report(f"{label:<25}: BRL {summary[key]/100:>18,.2f}")
        report("-"*90)
        report(f"Passed controls         : {len(CHECKS)}")
        report("Critical failures       : 0")
        report(f"Output directory        : {OUTPUT_DIR}")
        report(f"Execution seconds       : {time.perf_counter()-T0:.2f}")
        report("="*90)
        write_log()
        return result
    except Exception as error:
        report(traceback.format_exc())
        report(f"05 - DIRECT CASH FLOW | FAILED: {error}")
        write_log()
        raise

if __name__=="__main__":
    CASHFLOW_MANIFEST=main()

# =============================================================================
# END OF MODULE
# =============================================================================
