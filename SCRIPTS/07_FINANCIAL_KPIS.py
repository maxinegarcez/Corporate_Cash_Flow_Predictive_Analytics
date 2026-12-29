# -*- coding: utf-8 -*-
# =============================================================================
# PROJECT     : Corporate Cash Flow & Predictive Analytics
# MODULE      : 07_FINANCIAL_KPIS
# AUTHOR      : Maxine Garcez, MBA
# INSTITUTION : USP/ESALQ
# PROGRAM     : MBA Data Science & Analytics
# VERSION     : 1.0.0
# DATE        : 2026-12-29
# ENVIRONMENT : Windows | Python | Spyder
#
# OBJECTIVE:
# Compute reconciled treasury, profitability, liquidity and working-capital
# indicators using the synthetic GL, direct cash flow and daily cash position.
#
# INPUT:
#   - Passed Module 06 daily positions and exact Module 05/03/04 lineage.
# OUTPUT:
#   - Daily management accounting foundation, monthly/quarterly/annual KPIs,
#     latest annual entity scorecard, metric dictionary, dashboard and manifest.
#
# BUSINESS RULES:
#   - Cash flow metrics use realized settlements; profitability metrics use
#     accrual accounting. Neither replaces the other.
#   - DSO = sum of daily closing AR / period credit sales.
#   - DPO (all trade) = sum of daily AP / credit purchases (inventory + OPEX).
#   - DPO (inventory) uses inventory supplier AP and purchases only.
#   - DIO = sum of daily closing inventory / period COGS.
#   - CCC = DSO + DIO - DPO (inventory); blended all-trade version also exported.
#   - Ratios are recalculated at each aggregation level, not averaged.
#   - FCF managerial proxy = OCF less gross paid CAPEX; not FCFF/FCFE.
#   - Operating EBITDA proxy includes modeled revenue-based operating taxes;
#     excludes interest, investment income, FX, asset disposal and depreciation.
#   - Debt current portion uses contractual principal due in next 12 months
#     from loans already originated on the measurement date; no future draws.
#   - Current ratio includes modeled short-term financial investments;
#     instruments are not cash equivalents. Credit capacity is not cash.
#   - AR/AP carrying values are unrevalued management ledger values.
#   - Undefined ratios are null; no fabricated forecast or forecast accuracy.
#   - Actual/Budget variance is not forecast accuracy.
# =============================================================================

# =============================================================================
# 01 - IMPORTS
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
# 02 - CONFIGURATION
# =============================================================================
ROOT=Path(os.environ.get("CASHFLOW_PROJECT_ROOT",
    str(Path(__file__).resolve().parents[1])))
POSITION_OVERRIDE=os.environ.get("CASHFLOW_POSITION_RUN","").strip()
SHOW_PLOTS=True
RUN_ID=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
T0=time.perf_counter()
SCOPES=["CONSOLIDATED","COMPANY","BUSINESS_UNIT"]
FREQS={"MONTHLY":"M","QUARTERLY":"Q-DEC","ANNUAL":"Y-DEC"}

# Validated management chart of accounts from Module 01.
BALANCE_CODES=["1100","1200","1300","1400","1500","1590","2100","2200","2300","2400","2500","3100"]
PNL_CODES=["4100","4200","5100","5200","5300","5400","5500","5600","5700","5800","5900"]
FLOW_CODES=BALANCE_CODES+PNL_CODES
CASH_COLS=["operating_cash_flow_brl_cents","investing_cash_flow_brl_cents","financing_cash_flow_brl_cents",
           "net_cash_flow_before_fx_brl_cents","fx_effect_brl_cents","net_cash_variation_brl_cents",
           "capex_brl_cents","customer_receipts_brl_cents","supplier_payments_brl_cents"]
STOCK_COLS=["cash_brl_cents","ar_brl_cents","inventory_brl_cents","investments_brl_cents",
            "net_ppe_brl_cents","ap_brl_cents","inventory_ap_brl_cents","payroll_payable_brl_cents",
            "tax_payable_brl_cents","interest_payable_brl_cents","gross_debt_brl_cents",
            "total_assets_brl_cents","total_liabilities_brl_cents","equity_brl_cents"]
LOG=[]
CHECKS=[]
DATA={}
OUTPUTS={}
POSITION_DIR=None
CASHFLOW_DIR=None
PROCESS_DIR=None
RECON_DIR=None
OUTPUT_DIR=None

# =============================================================================
# 03 - REPRODUCIBILITY AND AUDIT HELPERS
# =============================================================================
def report(msg=""):
    print(msg)
    LOG.append(str(msg))

def check(condition,name,section):
    passed=bool(condition)
    CHECKS.append({"section":section,"control":name,"status":"PASS" if passed else "FAIL"})
    report(f"[{'PASS' if passed else 'FAIL'}] {name}")
    if not passed:
        raise RuntimeError(name)

def same(a,b,name,section):
    x,y=a.align(b,join="outer")
    check(x.notna().all() and y.notna().all() and x.eq(y).all(),name,section)

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def load_csv(path):
    df=pd.read_csv(path,dtype="string",keep_default_na=False)
    for c in df:
        s=df[c].mask(df[c].str.strip().eq(""))
        if c in {"date","period","period_start","period_end","month_start","month_end","observed_start","observed_end"} or c.endswith("_date"):
            df[c]=pd.to_datetime(s,format="%Y-%m-%d",errors="raise")
        elif "_cents" in c:
            if not s.dropna().str.fullmatch(r"[+-]?\d+(?:\.0+)?").all():
                raise ValueError(f"Noninteger monetary value: {path.name}.{c}")
            df[c]=pd.to_numeric(s,errors="raise").astype("Int64")
        elif c in {"actual_available","budget_available","comparison_available"}:
            if not s.dropna().isin(["True","False"]).all():
                raise ValueError(f"Invalid Boolean: {path.name}.{c}")
            df[c]=s.map({"True":True,"False":False}).astype("boolean")
        elif c.endswith("_pct") or c in {"hhi","cash_to_floor_ratio","operating_cash_coverage_days"}:
            df[c]=pd.to_numeric(s,errors="raise").astype("Float64")
        else:
            df[c]=s
    return df

def ratio(num,den,mult=1):
    """Ratio is undefined when denominator is nonpositive or missing."""
    d=den.astype("Float64")
    return (mult*num.astype("Float64")/d.mask(d.le(0))).round(4)

def scope(df,kind):
    x=df.copy()
    x["scope_type"]=kind
    x["scope_id"]="GROUP" if kind=="CONSOLIDATED" else (x.company_id if kind=="COMPANY" else x.business_unit_id)
    return x

# =============================================================================
# 04 - VERIFY MODULE 06, 05, 04 AND 03 LINEAGE
# =============================================================================
# Latest completed position run includes the full historical series even if
# its executive as-of snapshot was requested at an earlier date.
def verify_files(directory,manifest,required,label):
    entries=manifest.get("files",[])
    names=[x["file"] for x in entries]
    check(len(names)==len(set(names)) and set(required).issubset(names),f"{label}: required artifacts contracted","SOURCE")
    for item in entries:
        name=item["file"]
        check(Path(name).name==name,f"{label}: safe filename {name}","SOURCE")
        p=directory/name
        check(p.is_file() and sha(p)==item["sha256"],f"{label}: {name} SHA-256 verified","SOURCE")
        if name in required:
            df=load_csv(p)
            check(len(df)==item["rows"],f"{label}: {name} row count verified","SOURCE")
            DATA[p.stem]=df

def discover():
    global POSITION_DIR,CASHFLOW_DIR,PROCESS_DIR,RECON_DIR
    base=ROOT/"OUTPUT"/"REPORTS"/"DAILY_CASH_POSITION"
    check(base.is_dir(),"Module 06 report directory exists","SOURCE")
    candidates=sorted((p for p in base.glob("POSITION_*") if p.is_dir()),reverse=True)
    if POSITION_OVERRIDE:
        check(bool(re.fullmatch(r"POSITION_\d{8}_\d{6}_\d{6}",POSITION_OVERRIDE)),"Position override format valid","SOURCE")
        candidates=[base/POSITION_OVERRIDE]
    for directory in candidates:
        path=directory/"position_manifest.json"
        if not path.is_file(): continue
        m=read_json(path)
        if m.get("status")=="COMPLETE":
            POSITION_DIR=directory
            break
    else:
        raise RuntimeError("No completed Module 06 run found.")
    check(m.get("module")=="06_DAILY_CASH_POSITION" and POSITION_DIR.name=="POSITION_"+m.get("position_run_id",""),
          "Completed Module 06 identity verified","SOURCE")
    for key,prefix in [("cashflow_run","CASHFLOW"),("process_run","PROCESS"),("reconciliation_run","RECON")]:
        check(bool(re.fullmatch(prefix+r"_\d{8}_\d{6}_\d{6}",m[key])),f"{key} lineage ID valid","SOURCE")
    CASHFLOW_DIR=ROOT/"OUTPUT"/"REPORTS"/"DIRECT_CASH_FLOW"/m["cashflow_run"]
    PROCESS_DIR=ROOT/"DATA"/"PROCESSED"/m["process_run"]
    RECON_DIR=ROOT/"OUTPUT"/"REPORTS"/"BANK_RECONCILIATION"/m["reconciliation_run"]
    paths=[(CASHFLOW_DIR/"cashflow_manifest.json","cashflow_manifest_sha256"),
           (PROCESS_DIR/"manifest.json","process_manifest_sha256"),
           (RECON_DIR/"reconciliation_manifest.json","reconciliation_manifest_sha256")]
    for p,key in paths:
        check(p.is_file() and sha(p)==m[key],f"Exact upstream {key} verified","SOURCE")
    cm,pm,rm=[read_json(p) for p,_ in paths]
    check(cm.get("module")=="05_DIRECT_CASH_FLOW" and cm.get("status")=="COMPLETE" and
          pm.get("module")=="03_FINANCIAL_DATA_ENGINEERING" and pm.get("status")=="COMPLETE" and
          rm.get("module")=="04_BANK_RECONCILIATION" and rm.get("status")=="PASSED" and rm.get("critical_failures")==0,
          "All upstream stages approved","SOURCE")
    check(cm["process_run"]==m["process_run"] and cm["reconciliation_run"]==m["reconciliation_run"] and
          cm["process_manifest_sha256"]==m["process_manifest_sha256"] and
          cm["reconciliation_manifest_sha256"]==m["reconciliation_manifest_sha256"] and
          rm["process_manifest_sha256"]==m["process_manifest_sha256"],
          "Cross-manifest source lineage consistent","SOURCE")
    check(all(x.get("reporting_currency")=="BRL" and x.get("monetary_unit")=="integer cents"
              for x in [m,cm,pm,rm]),"All sources report BRL integer cents","SOURCE")
    verify_files(POSITION_DIR,m,["04_liquidity_policy_daily.csv","06_bank_concentration_daily.csv",
                                            "07_currency_cash_exposure_daily.csv"],"Module 06")
    verify_files(CASHFLOW_DIR,cm,["actual_daily.csv","actual_monthly.csv","actual_quarterly.csv","actual_annual.csv",
                                           "actual_budget_monthly.csv","actual_budget_quarterly.csv","actual_budget_annual.csv"],"Module 05")
    verify_files(PROCESS_DIR,pm,["dim_business_unit.csv","dim_gl_account.csv","fact_general_ledger.csv",
                                           "fact_accounts_receivable_snapshot.csv","fact_accounts_payable_snapshot.csv",
                                           "fact_debt_event.csv"],"Module 03")
    return m,cm

# =============================================================================
# 05 - BUILD DAILY GENERAL LEDGER FOUNDATION
# =============================================================================
# Opening accounting entries on start-1 feed cumulative stocks. P&L flows
# during actual history follow accrual dates. Cash from GL must reconcile to
# Module 05, not be replaced by an independently fabricated balance.
def daily_gl(start,end):
    g=DATA["fact_general_ledger"]
    units=DATA["dim_business_unit"]
    coa=DATA["dim_gl_account"]
    check(set(coa.account_code)==set(FLOW_CODES) and set(g.account_code).issubset(FLOW_CODES),"Management GL account contract matches","GL")
    check(g.groupby("journal_id").signed_brl_cents.sum().eq(0).all(),"All source journals balanced","GL")
    check(g.date.between(start-pd.Timedelta(days=1),end).all(),"GL dates within historical range","GL")
    check(g.business_unit_id.map(units.set_index("business_unit_id").company_id).eq(g.company_id).all(),
          "GL company/business unit mapping correct","GL")
    opening_date=start-pd.Timedelta(days=1)
    keys=["business_unit_id","date"]
    idx=pd.MultiIndex.from_product([units.business_unit_id,pd.date_range(opening_date,end)],names=keys)
    raw=g.groupby(keys+["account_code"]).signed_brl_cents.sum().unstack("account_code")
    raw=raw.reindex(idx,columns=FLOW_CODES).fillna(0).astype("Int64")
    daily=raw.add_prefix("movement_").reset_index().sort_values(keys).reset_index(drop=True)
    daily=daily.merge(units[["business_unit_id","company_id"]],on="business_unit_id",validate="many_to_one")
    for code in FLOW_CODES:
        daily["balance_"+code]=daily.groupby("business_unit_id")["movement_"+code].cumsum().astype("Int64")
    for target,code,sign in [
        ("cash","1100",1),("ar","1200",1),("inventory","1300",1),("investments","1400",1),
        ("ap","2100",-1),("payroll_payable","2200",-1),("tax_payable","2300",-1),
        ("interest_payable","2500",-1),("gross_debt","2400",-1)]:
        daily[target+"_brl_cents"]=daily["balance_"+code]*sign
    daily["net_ppe_brl_cents"]=daily.balance_1500+daily.balance_1590
    daily["total_assets_brl_cents"]=daily[["cash_brl_cents","ar_brl_cents","inventory_brl_cents","investments_brl_cents","net_ppe_brl_cents"]].sum(axis=1).astype("Int64")
    daily["total_liabilities_brl_cents"]=daily[["ap_brl_cents","payroll_payable_brl_cents","tax_payable_brl_cents","interest_payable_brl_cents","gross_debt_brl_cents"]].sum(axis=1).astype("Int64")
    daily["equity_brl_cents"]=-(daily.balance_3100+daily[["balance_"+c for c in PNL_CODES]].sum(axis=1)).astype("Int64")
    check((daily.total_assets_brl_cents-daily.total_liabilities_brl_cents-daily.equity_brl_cents).eq(0).all(),
          "Daily management balance sheet balances including accumulated result","GL")
    for target,code,sign in [
        ("revenue","4100",-1),("other_operating_income","4200",-1),("cogs","5100",1),
        ("operating_expense","5200",1),("payroll_expense","5300",1),("operating_tax_expense","5400",1),
        ("interest_expense","5500",1),("fx_gain_loss","5600",-1),("depreciation","5700",1),
        ("disposal_gain_loss","5800",-1),("investment_income","5900",-1)]:
        daily[target+"_brl_cents"]=daily["movement_"+code]*sign
    daily["net_income_brl_cents"]=-daily[["movement_"+c for c in PNL_CODES]].sum(axis=1).astype("Int64")
    daily["ebitda_proxy_brl_cents"]=(daily.revenue_brl_cents+daily.other_operating_income_brl_cents-daily.cogs_brl_cents-
        daily.operating_expense_brl_cents-daily.payroll_expense_brl_cents-daily.operating_tax_expense_brl_cents)
    daily["ebit_proxy_brl_cents"]=daily.ebitda_proxy_brl_cents-daily.depreciation_brl_cents
    derived=(daily.ebit_proxy_brl_cents-daily.interest_expense_brl_cents+daily.fx_gain_loss_brl_cents+
             daily.disposal_gain_loss_brl_cents+daily.investment_income_brl_cents)
    check(derived.eq(daily.net_income_brl_cents).all(),"Managerial operating income bridge reconciles to net result","GL")
    check(daily.loc[daily.date.eq(opening_date),["revenue_brl_cents","cogs_brl_cents","net_income_brl_cents"]].eq(0).all().all(),
          "Opening accounting balances do not create historical earnings","GL")
    return daily

# =============================================================================
# 06 - CREDIT SALES, PURCHASES AND INVENTORY-TRADE AP
# =============================================================================
# DSO uses credit sales (AR invoices); DPO denominators use matched trade
# purchases, not cash supplier payments. Inventory-specific AP is traced
# by invoice identifier through GL recognition and settlement entries.
def add_trade(daily,start,end):
    g=DATA["fact_general_ledger"]
    ar=DATA["fact_accounts_receivable_snapshot"]
    ap=DATA["fact_accounts_payable_snapshot"]
    keys=["business_unit_id","date"]
    for table,df in [("AR",ar),("AP",ap)]:
        check(df.invoice_id.is_unique and df.issue_date.between(start,end).all(),f"{table}: invoice keys and issue dates valid","TRADE")
    inv_ap=ap[ap.purchase_type.eq("INVENTORY")]
    check(ap.purchase_type.isin(["INVENTORY","OPEX"]).all(),"AP purchases classified as inventory or OPEX","TRADE")
    trade_sources=[("credit_sales_brl_cents",ar),("credit_purchases_brl_cents",ap),("inventory_credit_purchases_brl_cents",inv_ap)]
    d=daily.copy()
    for col,source in trade_sources:
        series=source.groupby(["business_unit_id","issue_date"]).invoice_amount_brl_cents.sum()
        series.index=series.index.set_names(keys)
        d[col]=series.reindex(d.set_index(keys).index,fill_value=0).to_numpy(dtype="int64")
        d[col]=d[col].astype("Int64")
    check(d.credit_sales_brl_cents.eq(d.revenue_brl_cents).all(),"Accrual credit sales reconcile to revenue GL by day and unit","TRADE")
    inv_gl=g[g.account_code.eq("2100") & g.source_id.isin(inv_ap.invoice_id)]
    series=-inv_gl.groupby(keys).signed_brl_cents.sum()
    d["inventory_ap_movement_brl_cents"]=series.reindex(d.set_index(keys).index,fill_value=0).to_numpy(dtype="int64")
    d["inventory_ap_brl_cents"]=d.groupby("business_unit_id").inventory_ap_movement_brl_cents.cumsum().astype("Int64")
    check(d.inventory_ap_brl_cents.ge(0).all() and d.inventory_ap_brl_cents.le(d.ap_brl_cents).all(),
          "Inventory supplier payable is nonnegative and a subset of trade AP","TRADE")
    cutoff=d[d.date.eq(end)].set_index("business_unit_id")
    same(cutoff.ar_brl_cents,ar.groupby("business_unit_id").outstanding_carrying_brl_cents_as_of_cutoff.sum(),
         "Closing AR carrying value matches source subledger","TRADE")
    same(cutoff.ap_brl_cents,ap.groupby("business_unit_id").outstanding_carrying_brl_cents_as_of_cutoff.sum(),
         "Closing AP carrying value matches source subledger","TRADE")
    same(cutoff.inventory_ap_brl_cents,inv_ap.groupby("business_unit_id").outstanding_carrying_brl_cents_as_of_cutoff.sum(),
         "Closing inventory AP matches inventory supplier subledger","TRADE")
    # Independently compare all invoice recognition with payable GL credit.
    recognized=g[g.account_code.eq("2100")&g.source.eq("AP")&g.credit_brl_cents.gt(0)].groupby(keys).credit_brl_cents.sum()
    check(d.credit_purchases_brl_cents.eq(pd.Series(recognized.reindex(d.set_index(keys).index,fill_value=0).to_numpy(),index=d.index)).all(),
          "Credit purchases reconcile to recognized AP GL","TRADE")
    return d

# =============================================================================
# 07 - RECONSTRUCT CURRENT DEBT FROM CONTRACTUAL SCHEDULE
# =============================================================================
# Each loan's known installment schedule is eligible only once the loan
# was drawn. At a historical measurement date, next 12 calendar months of
# contractual principal become current debt; future originations excluded.
# Scheduled amounts are contractual, not future realized outcomes.
def current_debt(daily,start,end):
    debt=DATA["fact_debt_event"]
    draws=debt[debt.event_type.eq("DRAW")].copy()
    schedule=debt[debt.event_type.eq("INSTALLMENT")].copy()
    check(draws.loan_id.is_unique and draws.status.eq("REALIZED").all() and draws.event_date.between(start,end).all(),
          "Each modeled loan has one observed origination","DEBT")
    check(schedule.loan_id.isin(draws.loan_id).all() and schedule.scheduled_principal_brl_cents.ge(0).all(),
          "Contractual installments refer to originated loan identifiers","DEBT")
    origins=draws.set_index("loan_id").event_date
    schedule["origination_date"]=schedule.loan_id.map(origins)
    check(schedule.event_date.gt(schedule.origination_date).all(),"Installments occur after origination","DEBT")
    totals=schedule.groupby("loan_id").scheduled_principal_brl_cents.sum()
    same(draws.set_index("loan_id").principal_draw_brl_cents,totals,"Contractual principal schedules sum to drawn amount","DEBT")
    # No direct use of dates/status of future actual payments: take only
    # contractual dates and scheduled principal amounts.
    # Vectorize by unit: calendar-day x contractual installment matrix.
    # Six units, at most dozens of installments each; small enough for 8GB.
    frames=[]
    dates=pd.date_range(start-pd.Timedelta(days=1),end)
    measurement=dates.to_numpy(dtype="datetime64[D]")[:,None]
    next_year=(dates+pd.DateOffset(months=12)).to_numpy(dtype="datetime64[D]")[:,None]
    for unit,group in schedule.groupby("business_unit_id"):
        originated=group.origination_date.to_numpy(dtype="datetime64[D]")[None,:]
        maturity=group.event_date.to_numpy(dtype="datetime64[D]")[None,:]
        amount=group.scheduled_principal_brl_cents.to_numpy(dtype="int64")[None,:]
        future_known=(originated<=measurement)&(maturity>measurement)
        current=future_known&(maturity<=next_year)
        frames.append(pd.DataFrame({"business_unit_id":unit,"date":dates,
                                    "contractual_remaining_brl_cents":(future_known*amount).sum(axis=1,dtype="int64"),
                                    "current_debt_brl_cents":(current*amount).sum(axis=1,dtype="int64")}))
    c=pd.concat(frames,ignore_index=True)
    daily=daily.merge(c,on=["business_unit_id","date"],how="left",validate="one_to_one")
    check(daily[["current_debt_brl_cents","contractual_remaining_brl_cents"]].notna().all().all(),
          "Current-debt classification covers every unit/date","DEBT")
    for col in ["current_debt_brl_cents","contractual_remaining_brl_cents"]:
        daily[col]=daily[col].astype("Int64")
    # In this simulation there are no prepayments or missed debt installments.
    check(daily.contractual_remaining_brl_cents.eq(daily.gross_debt_brl_cents).all(),
          "Remaining contractual principal equals actual GL debt (on-schedule simulation)","DEBT")
    daily["noncurrent_debt_brl_cents"]=daily.gross_debt_brl_cents-daily.current_debt_brl_cents
    daily["current_assets_brl_cents"]=daily.cash_brl_cents+daily.ar_brl_cents+daily.inventory_brl_cents+daily.investments_brl_cents
    daily["current_liabilities_brl_cents"]=(daily.ap_brl_cents+daily.payroll_payable_brl_cents+
           daily.tax_payable_brl_cents+daily.interest_payable_brl_cents+daily.current_debt_brl_cents)
    daily["working_capital_brl_cents"]=daily.current_assets_brl_cents-daily.current_liabilities_brl_cents
    daily["operating_working_capital_brl_cents"]=daily.ar_brl_cents+daily.inventory_brl_cents-daily.ap_brl_cents
    daily["net_debt_brl_cents"]=daily.gross_debt_brl_cents-daily.cash_brl_cents
    check(daily.noncurrent_debt_brl_cents.ge(0).all(),"Current debt is subset of outstanding debt","DEBT")
    return daily

# =============================================================================
# 08 - CONFORMED DAILY FINANCIAL SCOPES AND CASH RECONCILIATION
# =============================================================================
# Sum stock balances across entities on the SAME date only. Daily flows
# are additive; ratios are calculated only after period aggregation.
def build_daily(d,start,end):
    pnl=["revenue","other_operating_income","cogs","operating_expense","payroll_expense","operating_tax_expense",
         "interest_expense","fx_gain_loss","depreciation","disposal_gain_loss","investment_income","net_income",
         "ebitda_proxy","ebit_proxy","credit_sales","credit_purchases","inventory_credit_purchases"]
    pnl=[x+"_brl_cents" for x in pnl]
    balance=STOCK_COLS+["current_debt_brl_cents","noncurrent_debt_brl_cents","current_assets_brl_cents",
                       "current_liabilities_brl_cents","working_capital_brl_cents","operating_working_capital_brl_cents","net_debt_brl_cents"]
    d=d[d.date.between(start,end)]
    keys=["scope_type","scope_id","date"]
    parts=[scope(d,kind).groupby(keys,as_index=False)[pnl+balance].sum() for kind in SCOPES]
    daily=pd.concat(parts,ignore_index=True)
    cf=DATA["actual_daily"].rename(columns={"period_start":"date"})
    cf=cf[cf.scope_type.isin(SCOPES)][keys+CASH_COLS+["closing_brl_cents"]]
    daily=daily.merge(cf,on=keys,how="outer",validate="one_to_one",indicator=True)
    check(daily._merge.eq("both").all(),"GL and direct cash flow daily scopes align exactly","DAILY")
    daily=daily.drop(columns="_merge")
    check(daily.cash_brl_cents.eq(daily.closing_brl_cents).all(),"Daily GL cash matches direct cash flow closing cash","DAILY")
    policy=DATA["04_liquidity_policy_daily"]
    policy_cols=["minimum_cash_floor_brl_cents","operating_cash_coverage_days","cash_buffer_above_floor_brl_cents",
                 "estimated_unused_credit_brl_cents","reconstructed_outstanding_brl_cents","assumed_commitment_brl_cents",
                 "credit_utilization_pct","liquidity_status"]
    daily=daily.merge(policy[keys+policy_cols],on=keys,how="left",validate="one_to_one")
    check(daily.reconstructed_outstanding_brl_cents.eq(daily.gross_debt_brl_cents).all(),
          "Historical GL debt matches Module 06 reconstructed credit utilization","DAILY")
    con=DATA["06_bank_concentration_daily"]
    daily=daily.merge(con[keys+["highest_bank_share_pct","hhi"]],on=keys,how="left",validate="one_to_one")
    exposure=DATA["07_currency_cash_exposure_daily"]
    expo=exposure[exposure.currency.eq("USD")][keys+["gross_cash_share_pct"]].rename(columns={"gross_cash_share_pct":"usd_gross_cash_share_pct"})
    daily=daily.merge(expo,on=keys,how="left",validate="one_to_one")
    check(daily[["highest_bank_share_pct","hhi","usd_gross_cash_share_pct"]].notna().all().all(),
          "Daily bank concentration and USD cash indicators available","DAILY")
    daily["free_cash_flow_proxy_brl_cents"]=daily.operating_cash_flow_brl_cents+daily.capex_brl_cents
    daily["reporting_currency"]="BRL"
    OUTPUTS["01_daily_financial_foundation"]=daily
    return daily,pnl,balance

# =============================================================================
# 09 - MONTHLY, QUARTERLY AND ANNUAL FINANCIAL KPI CALCULATION
# =============================================================================
# Use average daily closing balance via sum(balance)/number of days.
# DSO/DPO/DIO numerator = sum of daily stock values (cent-days), exactly
# equivalent to average daily balance * observed days.
# Ratios at group level are recomputed from consolidated amounts.
def period_kpis(daily,pnl,balance,freq):
    x=daily.sort_values(["scope_type","scope_id","date"]).copy()
    period=x.date.dt.to_period(FREQS[freq])
    x["period_start"]=period.dt.start_time
    x["period_end"]=period.dt.end_time.dt.normalize()
    keys=["scope_type","scope_id","period_start","period_end"]
    flows=pnl+CASH_COLS+["free_cash_flow_proxy_brl_cents"]
    rules={c:(c,"sum") for c in flows}
    rules.update({c:(c,"last") for c in balance})
    for c in ["ar","ap","inventory_ap","inventory"]:
        rules[c+"_cent_days"]=(c+"_brl_cents","sum")
    for c in ["minimum_cash_floor_brl_cents","cash_buffer_above_floor_brl_cents","estimated_unused_credit_brl_cents",
              "assumed_commitment_brl_cents","operating_cash_coverage_days","credit_utilization_pct",
              "highest_bank_share_pct","hhi","usd_gross_cash_share_pct","liquidity_status"]:
        rules[c]=(c,lambda values:values.iloc[-1])
    rules.update({"observed_days":("date","size"),"observed_start":("date","min"),"observed_end":("date","max")})
    d=x.groupby(keys,as_index=False).agg(**rules)
    d["frequency"]=freq
    check(d.observed_start.eq(d.period_start).all() and d.observed_end.eq(d.period_end).all() and
          d.observed_days.eq((d.period_end-d.period_start).dt.days+1).all(),f"{freq}: complete historical accounting periods","KPI")
    for key in ["ar","ap","inventory_ap","inventory"]:
        # The average of cent balances can be fractional; round only for
        # display and keep exact cent-day numerators for day metrics.
        d["average_"+key+"_brl_cents"]=(d[key+"_cent_days"].astype("Float64")/d.observed_days).round().astype("Int64")
    d["dso_days"]=ratio(d.ar_cent_days,d.credit_sales_brl_cents)
    d["dpo_all_trade_days"]=ratio(d.ap_cent_days,d.credit_purchases_brl_cents)
    d["dpo_inventory_days"]=ratio(d.inventory_ap_cent_days,d.inventory_credit_purchases_brl_cents)
    d["dio_days"]=ratio(d.inventory_cent_days,d.cogs_brl_cents)
    d["ccc_inventory_basis_days"]=(d.dso_days+d.dio_days-d.dpo_inventory_days).round(4)
    d["ccc_all_trade_basis_days"]=(d.dso_days+d.dio_days-d.dpo_all_trade_days).round(4)
    d["current_ratio"]=ratio(d.current_assets_brl_cents,d.current_liabilities_brl_cents)
    d["quick_ratio"]=ratio(d.current_assets_brl_cents-d.inventory_brl_cents,d.current_liabilities_brl_cents)
    d["cash_ratio"]=ratio(d.cash_brl_cents,d.current_liabilities_brl_cents)
    d["gross_margin_pct"]=ratio(d.revenue_brl_cents-d.cogs_brl_cents,d.revenue_brl_cents,100)
    d["ebitda_proxy_margin_pct"]=ratio(d.ebitda_proxy_brl_cents,d.revenue_brl_cents,100)
    d["ebit_proxy_margin_pct"]=ratio(d.ebit_proxy_brl_cents,d.revenue_brl_cents,100)
    d["net_margin_pct"]=ratio(d.net_income_brl_cents,d.revenue_brl_cents,100)
    d["ocf_margin_pct"]=ratio(d.operating_cash_flow_brl_cents,d.revenue_brl_cents,100)
    d["fcf_proxy_margin_pct"]=ratio(d.free_cash_flow_proxy_brl_cents,d.revenue_brl_cents,100)
    d["ocf_to_ebitda_pct"]=ratio(d.operating_cash_flow_brl_cents,d.ebitda_proxy_brl_cents,100)
    d["interest_coverage_ebit"]=ratio(d.ebit_proxy_brl_cents,d.interest_expense_brl_cents)
    d["debt_to_equity"]=ratio(d.gross_debt_brl_cents,d.equity_brl_cents)
    # Period EBITDA is not annual EBITDA. Only annual ratio is meaningful
    # as a conventional full-year denominator; monthly/quarterly remain null.
    d["gross_debt_to_annual_ebitda"]=ratio(d.gross_debt_brl_cents,d.ebitda_proxy_brl_cents) if freq=="ANNUAL" else pd.Series(pd.NA,index=d.index,dtype="Float64")
    d["net_debt_to_annual_ebitda"]=ratio(d.net_debt_brl_cents,d.ebitda_proxy_brl_cents) if freq=="ANNUAL" else pd.Series(pd.NA,index=d.index,dtype="Float64")
    d["reporting_currency"]="BRL"
    check(d.loc[d.credit_sales_brl_cents.le(0),"dso_days"].isna().all() and d.loc[d.cogs_brl_cents.le(0),"dio_days"].isna().all(),
          f"{freq}: invalid denominators produce null rather than infinite ratio","KPI")
    # Compare OCF and capex to the separate direct statement by period.
    cf=DATA["actual_"+freq.lower()]
    cf=cf[cf.scope_type.isin(SCOPES)]
    for c in ["operating_cash_flow_brl_cents","capex_brl_cents","net_cash_flow_before_fx_brl_cents","fx_effect_brl_cents"]:
        same(d.set_index(keys)[c],cf.set_index(keys)[c],f"{freq}: {c} reconciles to direct statement","KPI")
    # Budget variance: compare net cash before FX only. Forecast accuracy not
    # calculated before a forecast exists. No budget FX or cash balance.
    budget=DATA["actual_budget_"+freq.lower()]
    budget=budget[(budget.scope_type.isin(SCOPES))&budget.line_code.eq("NET_CASH_FLOW_BEFORE_FX")&budget.actual_available]
    d=d.merge(budget[keys+["actual_brl_cents","budget_brl_cents","variance_brl_cents"]],on=keys,how="left",validate="one_to_one")
    check(d.actual_brl_cents.eq(d.net_cash_flow_before_fx_brl_cents).fillna(False).all(),f"{freq}: Actual/Budget comparison agrees with cash flow","KPI")
    d=d.rename(columns={"budget_brl_cents":"budget_net_cash_before_fx_brl_cents","variance_brl_cents":"actual_budget_variance_brl_cents"}).drop(columns="actual_brl_cents")
    d["actual_budget_variance_pct"]=ratio(d.actual_budget_variance_brl_cents,d.budget_net_cash_before_fx_brl_cents.abs(),100)
    check((d.total_assets_brl_cents-d.total_liabilities_brl_cents-d.equity_brl_cents).eq(0).all(),f"{freq}: ending balance sheet balances","KPI")
    check(d.free_cash_flow_proxy_brl_cents.eq(d.operating_cash_flow_brl_cents+d.capex_brl_cents).all(),f"{freq}: FCF proxy identity valid","KPI")
    check(d.ccc_inventory_basis_days.eq((d.dso_days+d.dio_days-d.dpo_inventory_days).round(4)).fillna(True).all(),
          f"{freq}: CCC components reconcile","KPI")
    OUTPUTS["financial_kpis_"+freq.lower()]=d
    return d

# =============================================================================
# 10 - KPI DICTIONARY AND LATEST ANNUAL SCORECARD
# =============================================================================
# Document precise denominators so users cannot confuse margin ratios, stock
# balances, budget deviations and forecast performance.
def dictionary():
    specs=[
        ("Operating Cash Flow","BRL","Receipts/payments in operating group","Direct settlement; interest paid operating"),
        ("FCF proxy","BRL","OCF + signed gross paid CAPEX","Not FCFF or FCFE; no asset-sale offsets"),
        ("DSO","days","Sum daily closing trade AR / credit sales","Historical carrying values"),
        ("DPO all trade","days","Sum daily closing all trade AP / all credit purchases","Includes inventory and OPEX"),
        ("DPO inventory","days","Sum daily closing inventory AP / inventory credit purchases","Matches inventory supplier basis"),
        ("DIO","days","Sum daily closing inventory / COGS","Weighted historical period basis"),
        ("CCC inventory basis","days","DSO + DIO - DPO inventory","Preferred for inventory cycle"),
        ("CCC all trade basis","days","DSO + DIO - DPO all trade","Alternative blended managerial measure"),
        ("Working capital","BRL","Current assets - current liabilities","Current debt from next 12 months scheduled principal"),
        ("Operating working capital","BRL","Trade AR + inventory - trade AP","Excludes cash, investment and financing debt"),
        ("Current ratio","x","Current assets / current liabilities","Short-term noncash-equivalent investments are current assets"),
        ("Quick ratio","x","(Current assets - inventory) / current liabilities","Includes short-term investments"),
        ("Cash ratio","x","Cash / current liabilities","Excludes unused credit and noncash equivalents"),
        ("EBITDA proxy","BRL","Revenue + other operating income - COGS - OPEX - payroll - operating taxes","Synthetic expense map; no statutory EBITDA assertion"),
        ("EBIT proxy","BRL","EBITDA proxy - depreciation","Excludes financing, FX and nonoperating disposal/investment result"),
        ("Gross margin","%","(Revenue - COGS) / revenue","Accrual revenue"),
        ("EBITDA margin","%","EBITDA proxy / revenue","Accrual basis"),
        ("EBIT margin","%","EBIT proxy / revenue","Accrual basis"),
        ("Net margin","%","Net result / revenue","Synthetic management ledger"),
        ("OCF margin","%","OCF / accrual revenue","Mixed cash/accrual measure"),
        ("FCF proxy margin","%","FCF proxy / accrual revenue","Mixed cash/accrual measure"),
        ("OCF conversion","%","OCF / EBITDA proxy","Undefined when EBITDA nonpositive"),
        ("Interest coverage","x","EBIT proxy / accrued interest expense","Undefined if zero interest"),
        ("Debt to equity","x","Gross borrowings / book equity","Undefined if equity nonpositive"),
        ("Net debt","BRL","Gross borrowings - cash","Excludes noncash-equivalent investments"),
        ("Debt / annual EBITDA","x","Gross or net debt / full-year EBITDA proxy","Annual only"),
        ("Actual vs Budget variance","BRL / %","Actual net before FX - approved budget; % over absolute budget","Not forecast accuracy"),
        ("Cash coverage days","days","Cash / trailing 30-day average operating payments","Illustrative Module 06 policy"),
        ("Largest bank exposure","%","Largest bank positive cash share","Gross cash, not netted overdrafts"),
        ("HHI","0-10000","Sum squared bank shares (%)","Concentration of positive cash"),
        ("USD cash share","%","USD positive cash BRL equivalent / total positive cash","Gross cash exposure, not net FX exposure"),
        ("Unused credit","BRL","Assumed constant synthetic limit - reconstructed borrowing balance","Contingent capacity; not cash"),
    ]
    return pd.DataFrame(specs,columns=["metric","unit","formula","qualification"])

# =============================================================================
# 11 - FINANCIAL PERFORMANCE AND WORKING CAPITAL DASHBOARD
# =============================================================================
# Time series of ratio components, balance sheet indicators and cash
# conversion. Consolidated KPI ratios are not averages of subsidiary ratios.
def dashboard(folder,annual,monthly):
    a=annual[annual.scope_type.eq("CONSOLIDATED")].sort_values("period_start")
    m=monthly[monthly.scope_type.eq("CONSOLIDATED")].sort_values("period_start")
    year=a.period_start.dt.year.astype(str)
    scale=1e8
    with plt.rc_context({"figure.facecolor":"#10141d","axes.facecolor":"#151d2a",
                         "text.color":"#e5edf7","axes.labelcolor":"#dce6f3","xtick.color":"#b7c6da",
                         "ytick.color":"#b7c6da","axes.edgecolor":"#435167","font.size":10}):
        fig,axes=plt.subplots(2,3,figsize=(17,9),layout="constrained")
        x=np.arange(len(a))
        ax=axes[0,0]
        for j,(col,label,color) in enumerate([("operating_cash_flow_brl_cents","OCF","#4289ef"),
                                             ("free_cash_flow_proxy_brl_cents","FCF proxy","#16c7db")]):
            ax.bar(x+(j-.5)*.36,a[col].astype(float)/scale,.34,label=label,color=color)
        ax.set_xticks(x,year)
        ax.set_title("Cash generation",loc="left")
        ax.set_ylabel("BRL millions")
        ax.legend(facecolor="#151d2a",labelcolor="#e5edf7",fontsize=8)
        ax=axes[0,1]
        for col,label,color in [("dso_days","DSO","#4289ef"),("dio_days","DIO","#16c7db"),("dpo_inventory_days","DPO inventory","#aa84ef"),
                                ("ccc_inventory_basis_days","CCC","#e2e8f0")]:
            ax.plot(m.period_end,m[col].astype(float),color=color,linewidth=1.6,label=label)
        ax.set_title("Monthly working-capital cycle",loc="left")
        ax.set_ylabel("Days")
        ax.legend(facecolor="#151d2a",labelcolor="#e5edf7",fontsize=8,ncol=2)
        ax=axes[0,2]
        for col,label,color in [("current_ratio","Current","#4289ef"),("quick_ratio","Quick","#16c7db"),("cash_ratio","Cash","#aa84ef")]:
            ax.plot(m.period_end,m[col].astype(float),color=color,linewidth=1.6,label=label)
        ax.set_title("Liquidity ratios",loc="left")
        ax.set_ylabel("Times (x)")
        ax.legend(facecolor="#151d2a",labelcolor="#e5edf7",fontsize=8)
        ax=axes[1,0]
        for col,label,color in [("gross_margin_pct","Gross","#4289ef"),("ebitda_proxy_margin_pct","EBITDA proxy","#16c7db"),("net_margin_pct","Net","#aa84ef")]:
            ax.plot(a.period_end,a[col].astype(float),marker="o",color=color,linewidth=1.7,label=label)
        ax.set_xticks(a.period_end,year)
        ax.set_title("Annual accrual margins",loc="left")
        ax.set_ylabel("Percent (%)")
        ax.legend(facecolor="#151d2a",labelcolor="#e5edf7",fontsize=8)
        ax=axes[1,1]
        ax.plot(m.period_end,m.gross_debt_brl_cents.astype(float)/scale,color="#aa84ef",label="Gross debt")
        ax.plot(m.period_end,m.cash_brl_cents.astype(float)/scale,color="#4289ef",label="Cash")
        ax.set_ylabel("BRL millions")
        ax.set_title("Outstanding debt vs cash",loc="left")
        ax.legend(facecolor="#151d2a",labelcolor="#e5edf7",fontsize=8)
        ax=axes[1,2]
        ax.bar(m.period_end,m.actual_budget_variance_brl_cents.astype(float)/scale,width=20,
               color=np.where(m.actual_budget_variance_brl_cents.ge(0),"#16c7db","#aa84ef"))
        ax.axhline(0,color="#b7c6da",linewidth=.7)
        ax.set_ylabel("BRL millions")
        ax.set_title("Net cash Actual minus Budget (before FX)",loc="left")
        for ax in axes.flat:
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(alpha=.12)
            ax.set_axisbelow(True)
        fig.suptitle("Financial KPI Dashboard | Corporate Treasury & FP&A\nSynthetic consolidated performance",fontsize=17,fontweight="bold")
        fig.savefig(folder/"financial_kpi_dashboard.png",dpi=170,bbox_inches="tight")
        # Clear annual breakdown of the inventory-basis CCC equation.
        fig2,ax=plt.subplots(figsize=(11,6),layout="constrained")
        ax.plot(a.period_end,a.dso_days.astype(float),marker="o",color="#4289ef",label="DSO")
        ax.plot(a.period_end,a.dio_days.astype(float),marker="o",color="#16c7db",label="DIO")
        ax.plot(a.period_end,a.dpo_inventory_days.astype(float),marker="o",color="#aa84ef",label="DPO inventory")
        ax.plot(a.period_end,a.ccc_inventory_basis_days.astype(float),marker="o",color="#edf2fa",linewidth=2.6,label="CCC = DSO + DIO − DPO")
        ax.set_xticks(a.period_end,year)
        ax.set_ylabel("Days")
        ax.set_title("Annual Cash Conversion Cycle | Inventory purchase basis",loc="left",fontsize=16,fontweight="bold")
        ax.legend(facecolor="#151d2a",labelcolor="#e5edf7")
        ax.grid(alpha=.14)
        ax.spines[["top","right"]].set_visible(False)
        fig2.savefig(folder/"cash_conversion_cycle.png",dpi=170,bbox_inches="tight")
        if SHOW_PLOTS: plt.show()
        else:
            plt.close(fig)
            plt.close(fig2)

# =============================================================================
# 12 - EXPORT AND TRACEABILITY
# =============================================================================
def export(source,annual,monthly):
    global OUTPUT_DIR
    OUTPUT_DIR=ROOT/"OUTPUT"/"REPORTS"/"FINANCIAL_KPIS"/f"KPI_{RUN_ID}"
    OUTPUT_DIR.mkdir(parents=True,exist_ok=False)
    OUTPUTS["latest_annual_scorecard"]=annual[annual.period_end.eq(annual.period_end.max())].copy()
    OUTPUTS["kpi_definition_dictionary"]=dictionary()
    OUTPUTS["kpi_validation_controls"]=pd.DataFrame(CHECKS)
    files=[]
    for name,df in OUTPUTS.items():
        path=OUTPUT_DIR/f"{name}.csv"
        df.to_csv(path,index=False,encoding="utf-8",date_format="%Y-%m-%d")
        files.append({"file":path.name,"rows":len(df),"sha256":sha(path)})
        report(f"[SAVED] {path.name:<42} {len(df):>10,} rows")
    dashboard(OUTPUT_DIR,annual,monthly)
    for name in ["financial_kpi_dashboard.png","cash_conversion_cycle.png"]:
        path=OUTPUT_DIR/name
        files.append({"file":name,"sha256":sha(path),"type":"VISUAL"})
    m={"module":"07_FINANCIAL_KPIS","version":"1.0.0","kpi_run_id":RUN_ID,"status":"COMPLETE",
       "position_run":POSITION_DIR.name,"position_manifest_sha256":sha(POSITION_DIR/"position_manifest.json"),
       "cashflow_run":CASHFLOW_DIR.name,"cashflow_manifest_sha256":sha(CASHFLOW_DIR/"cashflow_manifest.json"),
       "process_run":PROCESS_DIR.name,"process_manifest_sha256":sha(PROCESS_DIR/"manifest.json"),
       "reconciliation_run":RECON_DIR.name,"reconciliation_manifest_sha256":sha(RECON_DIR/"reconciliation_manifest.json"),
       "historical_start":source["historical_start"],"historical_end":source["historical_end"],
       "reporting_currency":"BRL","monetary_unit":"integer cents",
       "controls_passed":len(CHECKS),"files":files,
       "limitations":["Management accounting only; no statutory financial statement claim.",
                      "AR/AP carried at historical BRL values.",
                      "FCF is operating cash less gross CAPEX; EBITDA is a managerial proxy.",
                      "Credit current portion assumes on-schedule synthetic repayments.",
                      "CCC inventory-basis uses DSO, DIO and inventory-credit DPO; all-trade alternative separately.",
                      "Credit limits/operating cash floor are illustrative.",
                      "Forecast accuracy deferred until out-of-sample forecasts exist."]}
    (OUTPUT_DIR/"kpi_manifest.json").write_text(json.dumps(m,indent=2),encoding="utf-8")
    return m

def write_log():
    (ROOT/"LOGS").mkdir(parents=True,exist_ok=True)
    (ROOT/"LOGS"/f"07_FINANCIAL_KPIS_{RUN_ID}.txt").write_text("\n".join(LOG),encoding="utf-8")

# =============================================================================
# 13 - EXECUTION PIPELINE AND CONSOLIDATED 2025 SCORECARD
# =============================================================================
def main():
    if not ROOT.is_dir():
        raise FileNotFoundError(f"Project root does not exist: {ROOT}")
    report("="*90)
    report("CORPORATE CASH FLOW & PREDICTIVE ANALYTICS")
    report("07 - FINANCIAL KPIs")
    report("="*90)
    try:
        source,_=discover()
        start=pd.Timestamp(source["historical_start"])
        end=pd.Timestamp(source["historical_end"])
        check(start.day==1 and end.is_month_end and start<=end,"Complete observed accounting months","SOURCE")
        d=daily_gl(start,end)
        d=add_trade(d,start,end)
        d=current_debt(d,start,end)
        daily,pnl,balance=build_daily(d,start,end)
        result={freq:period_kpis(daily,pnl,balance,freq) for freq in FREQS}
        annual=result["ANNUAL"]
        monthly=result["MONTHLY"]
        latest=annual[(annual.scope_type=="CONSOLIDATED")&(annual.period_end.eq(end))].iloc[0]
        m=export(source,annual,monthly)
        report("\n"+"="*90)
        report("07 - FINANCIAL KPIs | COMPLETE")
        report(f"Latest annual period          : {latest.period_start:%Y-%m-%d} to {latest.period_end:%Y-%m-%d}")
        report(f"Daily financial scope rows    : {len(daily):,}")
        for freq,table in result.items(): report(f"{freq.title()+' KPI rows':<29}: {len(table):,}")
        report("-"*90)
        for label,col in [("Revenue","revenue_brl_cents"),("EBITDA proxy","ebitda_proxy_brl_cents"),
                          ("Net result","net_income_brl_cents"),("OCF","operating_cash_flow_brl_cents"),
                          ("FCF proxy","free_cash_flow_proxy_brl_cents"),("Working capital","working_capital_brl_cents"),
                          ("Operating working capital","operating_working_capital_brl_cents"),
                          ("Gross debt","gross_debt_brl_cents"),("Net debt","net_debt_brl_cents"),
                          ("Closing cash","cash_brl_cents")]:
            value=latest[col]
            report(f"{label:<29}: BRL {value/100:>18,.2f}")
        for label,col in [("DSO days","dso_days"),("DPO all trade days","dpo_all_trade_days"),("DPO inventory days","dpo_inventory_days"),
                          ("DIO days","dio_days"),("CCC inventory basis days","ccc_inventory_basis_days"),
                          ("Current ratio","current_ratio"),("Quick ratio","quick_ratio"),("Cash ratio","cash_ratio"),
                          ("EBITDA proxy margin (%)","ebitda_proxy_margin_pct"),("OCF margin (%)","ocf_margin_pct")]:
            value=latest[col]
            report(f"{label:<29}: {value:.2f}" if pd.notna(value) else f"{label:<29}: N/A")
        report("-"*90)
        report(f"Passed controls               : {len(CHECKS)}")
        report("Critical validation failures  : 0")
        report(f"Output directory              : {OUTPUT_DIR}")
        report(f"Execution seconds             : {time.perf_counter()-T0:.2f}")
        report("="*90)
        write_log()
        return m
    except Exception as e:
        report(traceback.format_exc())
        report(f"07 - FINANCIAL KPIs | FAILED: {e}")
        write_log()
        raise

if __name__=="__main__":
    KPI_MANIFEST=main()

# =============================================================================
# END OF MODULE
# =============================================================================
