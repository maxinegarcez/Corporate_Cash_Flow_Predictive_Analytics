# -*- coding: utf-8 -*-
# =============================================================================
# PROJECT     : Corporate Cash Flow & Predictive Analytics
# MODULE      : 06_DAILY_CASH_POSITION
# AUTHOR      : Maxine Garcez, MBA
# INSTITUTION : USP/ESALQ
# PROGRAM     : MBA Data Science & Analytics
# VERSION     : 1.0.0
# DATE        : 2026-12-29
# ENVIRONMENT : Windows | Python | Spyder
#
# OBJECTIVE:
# Build a daily treasury cash-position and liquidity-monitoring layer from
# reconciled historical balances and the direct cash flow statement.
#
# INPUT:
#   - Approved Module 05 direct cash flow run and manifest.
#   - Its exact Module 03 dimensional model and Module 04 reconciliation.
# OUTPUT:
#   - Daily bank positions, six reporting scopes, D-1/D0 snapshots,
#     facility utilization, indicative liquidity limits, FX cash exposure,
#     bank concentration, alerts, executive dashboard and audit manifest.
#
# BUSINESS RULES:
#   - Historical actuals only; no fabricated intraday observations.
#   - D-1 is previous calendar-day closing; D0 is current-day closing.
#   - Default as-of date is historical cutoff, not today's system date.
#   - BRL is reporting currency; native BRL/USD amounts stay separate.
#   - Cash, unused credit capacity and noncash investments are not equivalent.
#   - Debt utilization is reconstructed from realized draws and repayments.
#   - Historical credit limits are a synthetic constant-limit assumption
#     from Module 01; the source records a facility snapshot only at cutoff.
#   - Liquidity floor = trailing 30 calendar days of gross operating
#     payments x reserve factor. It is an illustrative policy, not a
#     contractual, statutory or management-approved minimum.
#   - Warm-up days have unavailable floor and coverage (NULL, never zero).
#   - Concentration is share of gross positive cash, by bank; HHI 0–10000.
#   - USD cash exposure is gross cash only, not net FX risk or hedge exposure.
#   - Cash at group level does not imply legally transferable liquidity.
#   - No forecast, macroeconomic input, real-time bank feed or FX forecast.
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
# 02 - CONFIGURATION AND ILLUSTRATIVE LIQUIDITY POLICY
# =============================================================================
ROOT=Path(os.environ.get(
    "CASHFLOW_PROJECT_ROOT",
    str(Path(__file__).resolve().parents[1])
))
CASHFLOW_OVERRIDE=os.environ.get("CASHFLOW_CASHFLOW_RUN","").strip()
AS_OF_OVERRIDE=os.environ.get("CASHFLOW_AS_OF_DATE","").strip()
SHOW_PLOTS=True
ROLLING_DAYS=30
RESERVE_FACTOR=1.00
WARNING_FLOOR_MULTIPLIER=1.20
BANK_SHARE_WARNING_PCT=45.0
BUSINESS_UNIT_SHARE_WARNING_PCT=80.0  # Two-bank unit structure; avoid a threshold below 50%.
CREDIT_UTILIZATION_WARNING_PCT=80.0
RUN_ID=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
T0=time.perf_counter()

SCOPES=["CONSOLIDATED","COMPANY","BUSINESS_UNIT","BANK","BANK_ACCOUNT","CURRENCY"]
POLICY_SCOPES=["CONSOLIDATED","COMPANY","BUSINESS_UNIT"]
MONEY_COLS=["opening_brl_cents","closing_brl_cents","net_cash_flow_before_fx_brl_cents",
            "fx_effect_brl_cents","net_cash_variation_brl_cents",
            "operating_inflows_brl_cents","operating_outflows_brl_cents","operating_cash_flow_brl_cents",
            "investing_inflows_brl_cents","investing_outflows_brl_cents","investing_cash_flow_brl_cents",
            "financing_inflows_brl_cents","financing_outflows_brl_cents","financing_cash_flow_brl_cents"]
LOG=[]
CHECKS=[]
DATA={}
OUTPUTS={}
SOURCE_DIR=None
PROCESS_DIR=None
RECON_DIR=None
OUTPUT_DIR=None

# =============================================================================
# 03 - REPORTING, INTEGER CENTS AND VALIDATION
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
    """Compare monetary series with identical key coverage and exact cents."""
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
    """Load identifiers, dates and monetary values without float cent drift."""
    df=pd.read_csv(path,dtype="string",keep_default_na=False)
    for c in df:
        s=df[c].mask(df[c].str.strip().eq(""))
        if c in {"date","period","period_start","period_end","month_start","month_end","observed_start","observed_end"} or c.endswith("_date"):
            df[c]=pd.to_datetime(s,format="%Y-%m-%d",errors="raise")
        elif "_cents" in c:
            if not s.dropna().str.fullmatch(r"[+-]?\d+(?:\.0+)?").all():
                raise ValueError(f"Invalid integer monetary value: {path.name}.{c}")
            df[c]=pd.to_numeric(s,errors="raise").astype("Int64")
        elif c in {"closing_fx_rate","monthly_interest_rate"}:
            df[c]=pd.to_numeric(s,errors="raise").astype("Float64")
        else:
            df[c]=s
    return df

# =============================================================================
# 04 - SOURCE DISCOVERY AND MANIFEST LINEAGE
# =============================================================================
# Verify every file in the completed 05/03 manifests. Verify exact Module 04
# approval and its manifest hash. Never silently fall back from a corrupt
# completed cash flow run to an older one.
def verify_files(directory,manifest,required_names,label):
    entries=manifest.get("files",[])
    names=[x["file"] for x in entries]
    check(len(names)==len(set(names)) and set(required_names).issubset(names),
          f"{label}: required files in manifest","SOURCE")
    for item in entries:
        name=item["file"]
        check(Path(name).name==name,f"{label}: safe manifest filename {name}","SOURCE")
        path=directory/name
        check(path.is_file() and sha(path)==item["sha256"],f"{label}: {name} checksum matches","SOURCE")
        if name in required_names:
            df=load_csv(path)
            check(len(df)==item["rows"],f"{label}: {name} row count matches","SOURCE")
            DATA[path.stem]=df

def discover():
    global SOURCE_DIR,PROCESS_DIR,RECON_DIR
    base=ROOT/"OUTPUT"/"REPORTS"/"DIRECT_CASH_FLOW"
    check(base.is_dir(),"Direct cash flow report directory exists","SOURCE")
    candidates=sorted((p for p in base.glob("CASHFLOW_*") if p.is_dir()),reverse=True)
    if CASHFLOW_OVERRIDE:
        check(bool(re.fullmatch(r"CASHFLOW_\d{8}_\d{6}_\d{6}",CASHFLOW_OVERRIDE)),"Explicit cash-flow run format valid","SOURCE")
        candidates=[base/CASHFLOW_OVERRIDE]
    for directory in candidates:
        path=directory/"cashflow_manifest.json"
        if not path.is_file():
            report(f"[INFO] Incomplete cash flow run excluded: {directory.name}")
            continue
        m=read_json(path)
        if m.get("status")=="COMPLETE":
            SOURCE_DIR=directory
            break
    else:
        raise RuntimeError("No completed Module 05 run found.")
    check(m.get("module")=="05_DIRECT_CASH_FLOW" and SOURCE_DIR.name=="CASHFLOW_"+m.get("cashflow_run_id",""),
          "Source is a complete Module 05 run","SOURCE")
    check(m.get("reporting_currency")=="BRL" and m.get("monetary_unit")=="integer cents",
          "BRL reporting and monetary unit validated","SOURCE")
    process_name=m["process_run"]
    recon_name=m["reconciliation_run"]
    check(bool(re.fullmatch(r"PROCESS_\d{8}_\d{6}_\d{6}",process_name)) and bool(re.fullmatch(r"RECON_\d{8}_\d{6}_\d{6}",recon_name)),
          "Exact upstream run names valid","SOURCE")
    PROCESS_DIR=ROOT/"DATA"/"PROCESSED"/process_name
    RECON_DIR=ROOT/"OUTPUT"/"REPORTS"/"BANK_RECONCILIATION"/recon_name
    ppath=PROCESS_DIR/"manifest.json"
    rpath=RECON_DIR/"reconciliation_manifest.json"
    check(ppath.is_file() and sha(ppath)==m["process_manifest_sha256"],"Module 03 manifest lineage verified","SOURCE")
    check(rpath.is_file() and sha(rpath)==m["reconciliation_manifest_sha256"],"Module 04 manifest lineage verified","SOURCE")
    pm=read_json(ppath)
    rm=read_json(rpath)
    check(pm.get("module")=="03_FINANCIAL_DATA_ENGINEERING" and pm.get("status")=="COMPLETE" and
          set(pm.get("transaction_currencies",[])).issubset({"BRL","USD"}),"Approved dimensional multicurrency model","SOURCE")
    check(rm.get("module")=="04_BANK_RECONCILIATION" and rm.get("status")=="PASSED" and
          rm.get("process_run")==process_name and rm.get("process_manifest_sha256")==m["process_manifest_sha256"] and
          rm.get("ready_for_direct_cash_flow") is True and rm.get("critical_failures")==0 and rm.get("exception_rows")==0,
          "Passed bank reconciliation for exact processed run","SOURCE")
    verify_files(SOURCE_DIR,m,["01_direct_cash_flow_daily_bank_account.csv","actual_daily.csv","consolidated_historical_bridge.csv"],"Module 05")
    verify_files(PROCESS_DIR,pm,["dim_bank_account.csv","dim_company.csv","dim_business_unit.csv",
                                               "fact_debt_event.csv","fact_credit_facility_snapshot.csv",
                                               "fact_bank_balance_daily.csv"],"Module 03")
    # Reverify the passed bank evidence even though 05 already did so.
    verify_files(RECON_DIR,rm,["02_daily_bank_reconciliation.csv"],"Module 04")
    check(DATA["02_daily_bank_reconciliation"].status.eq("MATCHED").all(),"All reconciled account-days matched","SOURCE")
    return m

# =============================================================================
# 05 - DAILY BANK CASH POSITION (D-1 / D0)
# =============================================================================
# Preserve calendar-day D-1 closing rather than claiming access to actual
# intraday bank feeds or settlement cutover windows.
def bank_position(start,end):
    d=DATA["01_direct_cash_flow_daily_bank_account"].copy().sort_values(["bank_account_id","date"])
    master=DATA["dim_bank_account"]
    key=["bank_account_id","date"]
    expected=pd.MultiIndex.from_product([master.bank_account_id,pd.date_range(start,end)],names=key)
    observed=d.set_index(key).index
    check(not d.duplicated(key).any() and expected.difference(observed).empty and observed.difference(expected).empty,
          "Complete historical bank/account-day population","POSITION")
    for c in ["bank_name","company_id","business_unit_id","currency"]:
        check(d.bank_account_id.map(master.set_index("bank_account_id")[c]).eq(d[c]).all(),
              f"Bank position matches dimension {c}","POSITION")
    for col in ["opening_brl_cents","closing_brl_cents","opening_local_cents","closing_local_cents","fx_effect_brl_cents"]:
        source=DATA["fact_bank_balance_daily"].set_index(key)[col]
        evidence=DATA["02_daily_bank_reconciliation"].set_index(key)[col]
        same(d.set_index(key)[col],source,f"{col} matches Module 03 position","POSITION")
        same(d.set_index(key)[col],evidence,f"{col} matches reconciliation evidence","POSITION")
    check(d.cash_bridge_difference_brl_cents.eq(0).all(),"All direct cash flow bridges balanced","POSITION")
    d["d_minus_1_date"]=d.date-pd.Timedelta(days=1)
    d["d_minus_1_cash_brl_cents"]=d.opening_brl_cents
    d["d0_cash_brl_cents"]=d.closing_brl_cents
    d["d_minus_1_cash_local_cents"]=d.opening_local_cents
    d["d0_cash_local_cents"]=d.closing_local_cents
    d["gross_inflows_brl_cents"]=d[["operating_inflows_brl_cents","investing_inflows_brl_cents","financing_inflows_brl_cents"]].sum(axis=1).astype("Int64")
    d["gross_outflows_brl_cents"]=d[["operating_outflows_brl_cents","investing_outflows_brl_cents","financing_outflows_brl_cents"]].sum(axis=1).astype("Int64")
    d["cash_change_brl_cents"]=d.d0_cash_brl_cents-d.d_minus_1_cash_brl_cents
    d["cash_change_local_cents"]=d.d0_cash_local_cents-d.d_minus_1_cash_local_cents
    d["gross_positive_cash_brl_cents"]=d.d0_cash_brl_cents.clip(lower=0)
    d["overdraft_brl_cents"]=(-d.d0_cash_brl_cents).clip(lower=0)
    for unit in ["brl","local"]:
        prior=d.groupby("bank_account_id")[f"d0_cash_{unit}_cents"].shift()
        check(d.loc[prior.notna(),f"d_minus_1_cash_{unit}_cents"].eq(prior.dropna()).all(),
              f"D-1 vs prior D0 continuity ({unit})","POSITION")
    check((d.gross_inflows_brl_cents+d.gross_outflows_brl_cents).eq(d.net_cash_flow_before_fx_brl_cents).all() and
          (d.net_cash_flow_before_fx_brl_cents+d.fx_effect_brl_cents).eq(d.cash_change_brl_cents).all(),
          "Daily receipts, payments and FX reproduce D0 minus D-1","POSITION")
    check(d.cash_change_local_cents.eq(d.net_movement_local_cents).all(),"Native-currency cash movement bridge reconciles","POSITION")
    OUTPUTS["01_bank_cash_position_daily"]=d
    return d

# =============================================================================
# 06 - CONSOLIDATED AND ENTITY-LEVEL POSITIONS
# =============================================================================
# All reporting scopes use BRL cents. Each scope is an alternative view;
# never add several scopes together. Local cash is kept in bank detail and
# in a separate currency-position table.
def scoped(df,kind):
    x=df.copy()
    x["scope_type"]=kind
    if kind=="CONSOLIDATED":
        x["scope_id"]="GROUP"
    elif kind=="COMPANY":
        x["scope_id"]=x.company_id
    elif kind=="BUSINESS_UNIT":
        x["scope_id"]=x.business_unit_id
    elif kind=="BANK":
        x["scope_id"]=x.bank_name
    elif kind=="BANK_ACCOUNT":
        x["scope_id"]=x.bank_account_id
    elif kind=="CURRENCY":
        x["scope_id"]=x.currency
    else:
        raise ValueError(kind)
    return x

def build_scopes(bank):
    metrics=MONEY_COLS+["gross_inflows_brl_cents","gross_outflows_brl_cents",
                       "gross_positive_cash_brl_cents","overdraft_brl_cents"]
    keys=["scope_type","scope_id","date"]
    pieces=[]
    for kind in SCOPES:
        x=scoped(bank,kind)
        pieces.append(x.groupby(keys,as_index=False)[metrics].sum())
    out=pd.concat(pieces,ignore_index=True)
    out["d_minus_1_date"]=out.date-pd.Timedelta(days=1)
    out["d_minus_1_cash_brl_cents"]=out.opening_brl_cents
    out["d0_cash_brl_cents"]=out.closing_brl_cents
    out["cash_change_brl_cents"]=out.closing_brl_cents-out.opening_brl_cents
    out["reporting_currency"]="BRL"
    check(not out.duplicated(keys).any(),"Reporting scope/day keys unique","SCOPE")
    source=DATA["actual_daily"].copy().rename(columns={"period_start":"date"})
    index=["scope_type","scope_id","date"]
    for c in MONEY_COLS:
        same(out.set_index(index)[c],source.set_index(index)[c],f"Daily scope {c} matches Module 05","SCOPE")
    check((out.opening_brl_cents+out.net_cash_variation_brl_cents).eq(out.closing_brl_cents).all(),
          "All reporting scope cash bridges balanced","SCOPE")
    OUTPUTS["02_cash_position_daily_scopes"]=out
    return out

# =============================================================================
# 07 - RECONSTRUCT HISTORICAL CREDIT FACILITY UTILIZATION
# =============================================================================
# The source facility commitment is synthetic and constant by design.
# It is not an independently observed historical commitment series. Do not
# copy the end-of-period utilized amount backwards. Instead reconstruct
# utilization from known realized debt draws and repayments for each date.
# Available credit is indicative, contingent and NOT cash.
def reconstruct_facilities(start,end,bank):
    f=DATA["fact_credit_facility_snapshot"].copy()
    debt=DATA["fact_debt_event"].copy()
    check(f.facility_id.is_unique and f.snapshot_date.eq(end).all(),"Credit facility cutoff snapshot is unique","CREDIT")
    check(debt.facility_id.isin(f.facility_id).all(),"Every debt event belongs to a facility","CREDIT")
    for c in ["company_id","business_unit_id","bank_account_id","currency"]:
        check(debt.facility_id.map(f.set_index("facility_id")[c]).eq(debt[c]).all(),
              f"Debt facility relationship matches {c}","CREDIT")
    check(f.currency.eq("BRL").all(),"Modeled commitments denominated in BRL","CREDIT")
    actual=debt[debt.status.eq("REALIZED")].copy()
    scheduled=debt[debt.status.eq("SCHEDULED")]
    check(actual.event_date.between(start,end).all() and scheduled.event_date.gt(end).all() and
          scheduled[["principal_draw_brl_cents","principal_paid_brl_cents","interest_paid_brl_cents"]].eq(0).all().all(),
          "Future debt schedules are excluded from observed credit utilization","CREDIT")
    keys=["facility_id","date"]
    grid=pd.MultiIndex.from_product([f.facility_id,pd.date_range(start,end)],names=keys).to_frame(index=False)
    events=actual.rename(columns={"event_date":"date"}).groupby(keys,as_index=False)[["principal_draw_brl_cents","principal_paid_brl_cents","interest_paid_brl_cents"]].sum()
    d=grid.merge(f[["facility_id","company_id","business_unit_id","bank_account_id","currency","commitment_brl_cents"]],
                 on="facility_id",validate="many_to_one").merge(events,on=keys,how="left",validate="one_to_one")
    for c in ["principal_draw_brl_cents","principal_paid_brl_cents","interest_paid_brl_cents"]:
        d[c]=d[c].fillna(0).astype("Int64")
    d=d.sort_values(keys).reset_index(drop=True)
    d["net_principal_draw_brl_cents"]=d.principal_draw_brl_cents-d.principal_paid_brl_cents
    d["reconstructed_outstanding_brl_cents"]=d.groupby("facility_id").net_principal_draw_brl_cents.cumsum()
    d["assumed_commitment_brl_cents"]=d.commitment_brl_cents
    d["estimated_unused_credit_brl_cents"]=d.assumed_commitment_brl_cents-d.reconstructed_outstanding_brl_cents
    d["credit_utilization_pct"]=(100*d.reconstructed_outstanding_brl_cents.astype("Float64")/
                                  d.assumed_commitment_brl_cents.astype("Float64").mask(d.assumed_commitment_brl_cents.eq(0)))
    d["commitment_basis"]="SYNTHETIC_CONSTANT_LIMIT_ASSUMPTION"
    d.loc[d.date.eq(end),"commitment_basis"]="OBSERVED_SYNTHETIC_CUTOFF_SNAPSHOT"
    check(d.reconstructed_outstanding_brl_cents.ge(0).all() and d.estimated_unused_credit_brl_cents.ge(0).all(),
          "Outstanding debt is nonnegative and does not exceed assumed commitment","CREDIT")
    close=d[d.date.eq(end)].set_index("facility_id")
    check(close.index.is_unique,"Facility closing keys unique","CREDIT")
    same(close.reconstructed_outstanding_brl_cents,f.set_index("facility_id").outstanding_brl_cents_as_of_cutoff,
         "Reconstructed debt at cutoff reconciles to facility snapshot","CREDIT")
    same(close.estimated_unused_credit_brl_cents,f.set_index("facility_id").available_brl_cents_as_of_cutoff,
         "Unused credit at cutoff reconciles to facility snapshot","CREDIT")
    debt_day=d.groupby(["bank_account_id","date"])[["principal_draw_brl_cents","principal_paid_brl_cents","interest_paid_brl_cents"]].sum()
    source=bank.set_index(["bank_account_id","date"])
    for dc,bc,sign in [("principal_draw_brl_cents","debt_draw_brl_cents",1),
                       ("principal_paid_brl_cents","debt_principal_brl_cents",-1),
                       ("interest_paid_brl_cents","interest_paid_brl_cents",-1)]:
        same(debt_day[dc].reindex(source.index,fill_value=0),source[bc]*sign,
             f"Realized {dc} reconciles to bank cash flow","CREDIT")
    OUTPUTS["03_credit_facility_daily"]=d
    return d

# =============================================================================
# 08 - MINIMUM CASH FLOOR AND LIQUIDITY COVERAGE
# =============================================================================
# Default illustrative reserve equals trailing 30 days of operating cash
# payments. It is calculated using only observations through the close of
# each date. A 29-day warm-up yields NULL indicators. Facility capacity is
# displayed separately; never use undrawn credit to hide a cash shortfall.
def liquidity_policy(scopes,facilities):
    p=scopes[scopes.scope_type.isin(POLICY_SCOPES)].copy().sort_values(["scope_type","scope_id","date"])
    p["operating_outflow_magnitude_brl_cents"]=-p.operating_outflows_brl_cents
    p["trailing_operating_outflow_brl_cents"]=p.groupby(["scope_type","scope_id"]).operating_outflow_magnitude_brl_cents.transform(
        lambda s:s.rolling(ROLLING_DAYS,min_periods=ROLLING_DAYS).sum()).round().astype("Int64")
    p["minimum_cash_floor_brl_cents"]=(p.trailing_operating_outflow_brl_cents*RESERVE_FACTOR).round().astype("Int64")
    p["cash_buffer_above_floor_brl_cents"]=p.closing_brl_cents-p.minimum_cash_floor_brl_cents
    avg=p.trailing_operating_outflow_brl_cents.astype("Float64")/ROLLING_DAYS
    p["operating_cash_coverage_days"]=(p.closing_brl_cents.astype("Float64")/avg.mask(avg.eq(0))).round(2)
    p["cash_to_floor_ratio"]=(p.closing_brl_cents.astype("Float64")/p.minimum_cash_floor_brl_cents.astype("Float64").mask(p.minimum_cash_floor_brl_cents.eq(0))).round(4)
    ready=p.minimum_cash_floor_brl_cents.notna()
    critical=p.closing_brl_cents.lt(0) | (ready & p.closing_brl_cents.lt(p.minimum_cash_floor_brl_cents).fillna(False))
    warning=ready & ~critical & p.closing_brl_cents.lt(p.minimum_cash_floor_brl_cents*WARNING_FLOOR_MULTIPLIER).fillna(False)
    p["liquidity_status"]=np.select([critical.to_numpy(dtype=bool),warning.to_numpy(dtype=bool),~ready.to_numpy(dtype=bool)],
                                   ["CRITICAL","WARNING","WARMUP"],default="NORMAL")
    p["floor_policy"]="TRAILING_OPERATING_OUTFLOWS"
    p["reserve_factor"]=RESERVE_FACTOR
    p["floor_lookback_calendar_days"]=ROLLING_DAYS
    # Credit is aggregated only on matching entity scope. Account/BANK/
    # CURRENCY are not assigned arbitrary credit capacity.
    parts=[]
    credit_cols=["assumed_commitment_brl_cents","reconstructed_outstanding_brl_cents","estimated_unused_credit_brl_cents"]
    for kind in POLICY_SCOPES:
        x=scoped(facilities,kind)
        parts.append(x.groupby(["scope_type","scope_id","date"],as_index=False)[credit_cols].sum())
    credit=pd.concat(parts,ignore_index=True)
    p=p.merge(credit,on=["scope_type","scope_id","date"],how="left",validate="one_to_one")
    check(p[credit_cols].notna().all().all(),"Facility amounts available at entity reporting scopes","POLICY")
    p["credit_utilization_pct"]=(100*p.reconstructed_outstanding_brl_cents.astype("Float64")/
                                   p.assumed_commitment_brl_cents.astype("Float64").mask(p.assumed_commitment_brl_cents.eq(0)))
    p["indicative_cash_plus_unused_credit_brl_cents"]=p.closing_brl_cents+p.estimated_unused_credit_brl_cents
    p["credit_capacity_basis"]="INDICATIVE_CONSTANT_CONTRACT_LIMIT"
    ready=p.minimum_cash_floor_brl_cents.notna()
    check(p.loc[~ready,"minimum_cash_floor_brl_cents"].isna().all() and p.loc[~ready,"cash_buffer_above_floor_brl_cents"].isna().all(),
          "Insufficient historical observations do not produce artificial limits","POLICY")
    first=p.groupby(["scope_type","scope_id"]).head(ROLLING_DAYS-1)
    check(first.minimum_cash_floor_brl_cents.isna().all(),f"All initial {ROLLING_DAYS-1} calendar days are floor warm-up","POLICY")
    check(p.loc[ready,"minimum_cash_floor_brl_cents"].ge(0).all(),"Liquidity floor nonnegative","POLICY")
    OUTPUTS["04_liquidity_policy_daily"]=p
    return p

# =============================================================================
# 09 - BANK CONCENTRATION AND GROSS FOREIGN-CURRENCY CASH EXPOSURE
# =============================================================================
# Concentration shares use gross positive cash balances rather than net
# cash (which could be reduced by overdrafts). HHI is squared shares x
# 10,000. Currency exposure is gross cash, not a full treasury net position.
def concentration(bank):
    parts=[]
    for kind in ["CONSOLIDATED","COMPANY","BUSINESS_UNIT"]:
        u=scoped(bank,kind)
        x=u.groupby(["scope_type","scope_id","date","bank_name"],as_index=False).gross_positive_cash_brl_cents.sum()
        denom=x.groupby(["scope_type","scope_id","date"]).gross_positive_cash_brl_cents.transform("sum")
        x["bank_share_pct"]=(100*x.gross_positive_cash_brl_cents.astype("Float64")/denom.astype("Float64").mask(denom.eq(0)))
        x["share_squared"]=x.bank_share_pct.pow(2)
        parts.append(x)
    detail=pd.concat(parts,ignore_index=True)
    k=["scope_type","scope_id","date"]
    summary=detail.groupby(k,as_index=False).agg(
        positive_cash_brl_cents=("gross_positive_cash_brl_cents","sum"),
        highest_bank_share_pct=("bank_share_pct","max"),
        hhi=("share_squared",lambda s:s.sum(min_count=1)),
        sum_bank_share_pct=("bank_share_pct",lambda s:s.sum(min_count=1)))
    top=detail.sort_values(k+["bank_share_pct","bank_name"],ascending=[True,True,True,False,True]).drop_duplicates(k)
    summary=summary.merge(top[k+["bank_name"]].rename(columns={"bank_name":"largest_exposure_bank"}),on=k,validate="one_to_one")
    defined=summary.positive_cash_brl_cents.gt(0)
    check(np.allclose(summary.loc[defined,"sum_bank_share_pct"].astype(float),100,rtol=0,atol=1e-8),
          "Positive bank cash concentration sums to 100%","CONCENTRATION")
    check(summary.loc[defined,"hhi"].between(0,10000+1e-8).all(),"HHI stays inside valid range","CONCENTRATION")
    summary["concentration_warning_threshold_pct"]=np.where(summary.scope_type.eq("BUSINESS_UNIT"),BUSINESS_UNIT_SHARE_WARNING_PCT,BANK_SHARE_WARNING_PCT)
    summary["concentration_warning"]=summary.highest_bank_share_pct.ge(summary.concentration_warning_threshold_pct).fillna(False)
    OUTPUTS["05_bank_concentration_detail"]=detail.drop(columns="share_squared")
    OUTPUTS["06_bank_concentration_daily"]=summary
    return detail,summary

def currency_exposure(bank):
    parts=[]
    for kind in ["CONSOLIDATED","COMPANY","BUSINESS_UNIT"]:
        x=scoped(bank,kind)
        result=x.groupby(["scope_type","scope_id","date","currency"],as_index=False).agg(
            opening_local_cents=("opening_local_cents","sum"),closing_local_cents=("closing_local_cents","sum"),
            opening_brl_cents=("opening_brl_cents","sum"),closing_brl_cents=("closing_brl_cents","sum"),
            fx_effect_brl_cents=("fx_effect_brl_cents","sum"),
            gross_positive_cash_brl_cents=("gross_positive_cash_brl_cents","sum"))
        denom=result.groupby(["scope_type","scope_id","date"]).gross_positive_cash_brl_cents.transform("sum")
        result["gross_cash_share_pct"]=100*result.gross_positive_cash_brl_cents.astype("Float64")/denom.astype("Float64").mask(denom.eq(0))
        result["is_foreign_currency"]=result.currency.ne("BRL")
        parts.append(result)
    detail=pd.concat(parts,ignore_index=True)
    group=detail[detail.scope_type.eq("CONSOLIDATED")].groupby("date").closing_brl_cents.sum()
    same(group,bank.groupby("date").closing_brl_cents.sum(),"Currency-level BRL cash agrees with consolidated bank cash","EXPOSURE")
    OUTPUTS["07_currency_cash_exposure_daily"]=detail
    return detail

# =============================================================================
# 10 - EXCEPTION AND ALERT REGISTER
# =============================================================================
# Alerts are managerial risk observations, not validation failures.
# A valid simulation can exhibit low cash, overdrafts, high concentration,
# or high facility use. Every alert carries an observed value and threshold.
def build_alerts(policy,concentration,bank):
    records=[]
    for r in policy[policy.liquidity_status.isin(["CRITICAL","WARNING"])].itertuples():
        # Missing floor during warm-up does not suppress a negative cash alert.
        floor=r.minimum_cash_floor_brl_cents
        negative=r.closing_brl_cents<0
        records.append({"date":r.date,"scope_type":r.scope_type,"scope_id":r.scope_id,
                        "alert_type":"NEGATIVE_ENTITY_CASH" if negative else ("CASH_BELOW_FLOOR" if r.liquidity_status=="CRITICAL" else "CASH_NEAR_FLOOR"),
                        "severity":r.liquidity_status,"observed_value":r.closing_brl_cents,
                        "threshold":0 if negative else (floor if r.liquidity_status=="CRITICAL" else round(float(floor)*WARNING_FLOOR_MULTIPLIER)),
                        "unit":"BRL_CENTS","detail":"Illustrative trailing operating outflow policy"})
    for r in concentration[concentration.concentration_warning].itertuples():
        records.append({"date":r.date,"scope_type":r.scope_type,"scope_id":r.scope_id,
                        "alert_type":"BANK_CONCENTRATION","severity":"WARNING",
                        "observed_value":r.highest_bank_share_pct,"threshold":r.concentration_warning_threshold_pct,
                        "unit":"PERCENT","detail":f"Largest positive cash exposure: {r.largest_exposure_bank}"})
    credit=policy[policy.credit_utilization_pct.ge(CREDIT_UTILIZATION_WARNING_PCT).fillna(False)]
    for r in credit.itertuples():
        records.append({"date":r.date,"scope_type":r.scope_type,"scope_id":r.scope_id,
                        "alert_type":"HIGH_CREDIT_UTILIZATION","severity":"WARNING",
                        "observed_value":r.credit_utilization_pct,"threshold":CREDIT_UTILIZATION_WARNING_PCT,
                        "unit":"PERCENT","detail":"Indicative constant synthetic commitment"})
    for r in bank[bank.d0_cash_local_cents.lt(0)].itertuples():
        records.append({"date":r.date,"scope_type":"BANK_ACCOUNT","scope_id":r.bank_account_id,
                        "alert_type":"NEGATIVE_BANK_BALANCE","severity":"CRITICAL","observed_value":r.d0_cash_local_cents,
                        "threshold":0,"unit":r.currency+"_CENTS","detail":"Closing bank overdraft"})
    alerts=pd.DataFrame(records,columns=["date","scope_type","scope_id","alert_type","severity","observed_value","threshold","unit","detail"])
    if not alerts.empty:
        alerts=alerts.sort_values(["date","scope_type","scope_id","alert_type"]).reset_index(drop=True)
    OUTPUTS["08_liquidity_alert_register"]=alerts
    return alerts

# =============================================================================
# 11 - AS-OF TREASURY SNAPSHOT (D-1 / D0)
# =============================================================================
# The default is the historical cutoff in Module 05. Any override must be
# within observed historical dates. No forecasts or future positions.
def create_snapshots(as_of,bank,scopes,policy,concentration,exposure,alerts):
    bank_cols=["date","d_minus_1_date","company_id","business_unit_id","bank_name","bank_account_id","currency",
               "d_minus_1_cash_local_cents","d0_cash_local_cents","cash_change_local_cents",
               "d_minus_1_cash_brl_cents","gross_inflows_brl_cents","gross_outflows_brl_cents",
               "net_cash_flow_before_fx_brl_cents","fx_effect_brl_cents","cash_change_brl_cents","d0_cash_brl_cents"]
    snap=bank[bank.date.eq(as_of)][bank_cols].copy()
    OUTPUTS["09_bank_snapshot_D0"]=snap
    out=scopes[scopes.date.eq(as_of)].copy()
    policy_cols=["scope_type","scope_id","date","minimum_cash_floor_brl_cents","cash_buffer_above_floor_brl_cents",
                 "operating_cash_coverage_days","cash_to_floor_ratio","liquidity_status","assumed_commitment_brl_cents",
                 "reconstructed_outstanding_brl_cents","estimated_unused_credit_brl_cents","credit_utilization_pct",
                 "indicative_cash_plus_unused_credit_brl_cents"]
    out=out.merge(policy[policy.date.eq(as_of)][policy_cols],on=["scope_type","scope_id","date"],how="left",validate="one_to_one")
    out=out.merge(concentration[concentration.date.eq(as_of)][["scope_type","scope_id","date","highest_bank_share_pct","hhi",
                                                               "largest_exposure_bank","concentration_warning"]],
                  on=["scope_type","scope_id","date"],how="left",validate="one_to_one")
    OUTPUTS["10_treasury_snapshot_D0"]=out
    OUTPUTS["11_currency_snapshot_D0"]=exposure[exposure.date.eq(as_of)].copy()
    OUTPUTS["12_alerts_snapshot_D0"]=alerts[alerts.date.eq(as_of)].copy() if not alerts.empty else alerts.copy()
    group=out[(out.scope_type=="CONSOLIDATED")&(out.scope_id=="GROUP")].iloc[0]
    check(int(group.d0_cash_brl_cents)==int(snap.d0_cash_brl_cents.sum()),"As-of consolidated cash equals all bank accounts","SNAPSHOT")
    check(int(group.d_minus_1_cash_brl_cents)==int(snap.d_minus_1_cash_brl_cents.sum()),"As-of D-1 consolidated cash matches opening bank balances","SNAPSHOT")
    return group,snap,out

# =============================================================================
# 12 - TREASURY DASHBOARD AND LIQUIDITY MONITORING VISUALS
# =============================================================================
# Charts display BRL millions and ratios, not aggregated native currencies.
# Actual cash and contingent unused credit are separate bars, not a cash sum.
def dashboard(path,as_of,policy,bank,concentration,exposure,group):
    scale=1e8
    g=policy[(policy.scope_type=="CONSOLIDATED")&(policy.date.le(as_of))].sort_values("date")
    company=policy[(policy.scope_type=="COMPANY")&(policy.date.eq(as_of))].sort_values("scope_id")
    banks=bank[bank.date.eq(as_of)].groupby("bank_name",as_index=False).closing_brl_cents.sum().sort_values("closing_brl_cents")
    currency=exposure[(exposure.scope_type=="CONSOLIDATED")&(exposure.date.eq(as_of))]
    con=concentration[(concentration.scope_type=="CONSOLIDATED")&(concentration.date.eq(as_of))]
    with plt.rc_context({"figure.facecolor":"#10141d","axes.facecolor":"#151d2a",
                         "text.color":"#e5edf7","axes.labelcolor":"#dce6f3","xtick.color":"#b8c6da",
                         "ytick.color":"#b8c6da","axes.edgecolor":"#435167","font.size":10}):
        fig,axes=plt.subplots(2,3,figsize=(17,9),layout="constrained")
        ax=axes[0,0]
        ax.plot(g.date,g.closing_brl_cents.astype(float)/scale,color="#4289ef",linewidth=2,label="Closing cash")
        ax.plot(g.date,g.minimum_cash_floor_brl_cents.astype(float)/scale,color="#ad86f4",linewidth=1.6,label="Illustrative floor")
        ax.set_title("Historical cash vs liquidity floor",loc="left")
        ax.set_ylabel("BRL millions")
        ax.legend(facecolor="#151d2a",edgecolor="#435167",labelcolor="#e5edf7",fontsize=8)
        ax=axes[0,1]
        vals=[group.d_minus_1_cash_brl_cents,group.d0_cash_brl_cents]
        bars=ax.bar(["D-1 closing","D0 closing"],np.array(vals,dtype=float)/scale,color=["#376bc9","#14c7dc"])
        ax.bar_label(bars,labels=[f"{v/scale:,.2f}" for v in vals],padding=4,color="#e5edf7")
        ax.set_ylim(0,max(vals)/scale*1.2)
        ax.set_ylabel("BRL millions")
        ax.set_title("Consolidated daily position",loc="left")
        ax=axes[0,2]
        bars=ax.barh(banks.bank_name,banks.closing_brl_cents.astype(float)/scale,color="#4289ef")
        ax.bar_label(bars,labels=[f"{v/scale:,.2f}" for v in banks.closing_brl_cents],padding=3,color="#e5edf7")
        ax.set_xlim(0,max(float(banks.closing_brl_cents.max())/scale*1.25,1))
        ax.set_xlabel("BRL millions")
        ax.set_title("Bank-level closing balances",loc="left")
        ax=axes[1,0]
        x=np.arange(len(company))
        ax.bar(x-.19,company.closing_brl_cents.astype(float)/scale,.38,label="Cash",color="#4289ef")
        ax.bar(x+.19,company.minimum_cash_floor_brl_cents.astype(float)/scale,.38,label="Floor",color="#ad86f4")
        ax.set_xticks(x,company.scope_id)
        ax.set_ylabel("BRL millions")
        ax.set_title("Cash and reserve by company",loc="left")
        ax.legend(facecolor="#151d2a",edgecolor="#435167",labelcolor="#e5edf7",fontsize=8)
        ax=axes[1,1]
        ax.bar(x-.19,company.reconstructed_outstanding_brl_cents.astype(float)/scale,.38,label="Used",color="#ad86f4")
        ax.bar(x+.19,company.estimated_unused_credit_brl_cents.astype(float)/scale,.38,label="Unused (indicative)",color="#14c7dc")
        ax.set_xticks(x,company.scope_id)
        ax.set_ylabel("BRL millions")
        ax.set_title("Credit facility capacity by company",loc="left")
        ax.legend(facecolor="#151d2a",edgecolor="#435167",labelcolor="#e5edf7",fontsize=8)
        ax=axes[1,2]
        bars=ax.bar(currency.currency,currency.gross_positive_cash_brl_cents.astype(float)/scale,color=["#4289ef" if c=="BRL" else "#14c7dc" for c in currency.currency])
        ax.bar_label(bars,labels=[f"{v/scale:,.2f}\n({q:.1f}%)" for v,q in zip(currency.gross_positive_cash_brl_cents,currency.gross_cash_share_pct)],padding=3,color="#e5edf7")
        ax.set_ylim(0,max(float(currency.gross_positive_cash_brl_cents.max())/scale*1.3,1))
        ax.set_ylabel("BRL equivalent (millions)")
        ax.set_title("Gross positive cash by currency",loc="left")
        for ax in axes.flat:
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(alpha=.12)
            ax.set_axisbelow(True)
        share=con.highest_bank_share_pct.iloc[0]
        fig.suptitle(f"Daily Cash Position | {as_of:%Y-%m-%d}\nConsolidated liquidity • Largest bank share {share:.1f}% • Synthetic data",fontsize=17,fontweight="bold")
        fig.savefig(path,dpi=170,bbox_inches="tight")
        if SHOW_PLOTS:
            plt.show()
        else:
            plt.close(fig)

# =============================================================================
# 13 - VERSIONED OUTPUT, MANIFEST AND AUDIT LOG
# =============================================================================
def export(source,as_of,group,bank,policy,concentration,exposure,alerts):
    global OUTPUT_DIR
    OUTPUT_DIR=ROOT/"OUTPUT"/"REPORTS"/"DAILY_CASH_POSITION"/f"POSITION_{RUN_ID}"
    OUTPUT_DIR.mkdir(parents=True,exist_ok=False)
    OUTPUTS["13_daily_position_controls"]=pd.DataFrame(CHECKS)
    files=[]
    for name,df in OUTPUTS.items():
        path=OUTPUT_DIR/f"{name}.csv"
        df.to_csv(path,index=False,encoding="utf-8",date_format="%Y-%m-%d")
        files.append({"file":path.name,"rows":len(df),"sha256":sha(path)})
        report(f"[SAVED] {path.name:<45} {len(df):>10,} rows")
    chart=OUTPUT_DIR/"14_daily_cash_position_dashboard.png"
    dashboard(chart,as_of,policy,bank,concentration,exposure,group)
    files.append({"file":chart.name,"sha256":sha(chart),"type":"VISUAL"})
    m={"module":"06_DAILY_CASH_POSITION","version":"1.0.0","position_run_id":RUN_ID,"status":"COMPLETE",
       "cashflow_run":SOURCE_DIR.name,"cashflow_manifest_sha256":sha(SOURCE_DIR/"cashflow_manifest.json"),
       "process_run":PROCESS_DIR.name,"process_manifest_sha256":sha(PROCESS_DIR/"manifest.json"),
       "reconciliation_run":RECON_DIR.name,"reconciliation_manifest_sha256":sha(RECON_DIR/"reconciliation_manifest.json"),
       "historical_start":source["historical_start"],"historical_end":source["historical_end"],
       "as_of_date":as_of.strftime("%Y-%m-%d"),"reporting_currency":"BRL","monetary_unit":"integer cents",
       "controls_passed":len(CHECKS),"policy":{"lookback_calendar_days":ROLLING_DAYS,"reserve_factor":RESERVE_FACTOR,
          "floor_warning_multiplier":WARNING_FLOOR_MULTIPLIER,"bank_concentration_warning_pct_group_company":BANK_SHARE_WARNING_PCT,
          "bank_concentration_warning_pct_business_unit":BUSINESS_UNIT_SHARE_WARNING_PCT,
          "credit_utilization_warning_pct":CREDIT_UTILIZATION_WARNING_PCT},
       "limitations":["Illustrative managerial reserve, not an approved policy.",
                      "Historical credit limit is a constant synthetic assumption.",
                      "Credit capacity is contingent; it is not cash.",
                      "Gross USD cash only; not net currency exposure.",
                      "No intraday cash snapshots or forecasts.",
                      "Scopes are alternatives; do not aggregate different scopes together."],
       "historical_alert_rows":len(alerts),"files":files}
    (OUTPUT_DIR/"position_manifest.json").write_text(json.dumps(m,indent=2),encoding="utf-8")
    return m

def write_log():
    (ROOT/"LOGS").mkdir(parents=True,exist_ok=True)
    (ROOT/"LOGS"/f"06_DAILY_CASH_POSITION_{RUN_ID}.txt").write_text("\n".join(LOG),encoding="utf-8")

# =============================================================================
# 14 - MAIN PIPELINE AND TREASURY EXECUTION SUMMARY
# =============================================================================
def main():
    if not ROOT.is_dir():
        raise FileNotFoundError(f"Project root does not exist: {ROOT}")
    report("="*90)
    report("CORPORATE CASH FLOW & PREDICTIVE ANALYTICS")
    report("06 - DAILY CASH POSITION")
    report("="*90)
    try:
        source=discover()
        start=pd.Timestamp(source["historical_start"])
        end=pd.Timestamp(source["historical_end"])
        as_of=pd.Timestamp(AS_OF_OVERRIDE).normalize() if AS_OF_OVERRIDE else end
        check(start<=as_of<=end,"As-of date inside observed history; no future cash position","SOURCE")
        check(ROLLING_DAYS>0 and RESERVE_FACTOR>0 and WARNING_FLOOR_MULTIPLIER>=1,
              "Illustrative liquidity policy parameters valid","POLICY")
        check(0<BANK_SHARE_WARNING_PCT<=100 and 0<BUSINESS_UNIT_SHARE_WARNING_PCT<=100 and 0<CREDIT_UTILIZATION_WARNING_PCT<=100,
              "Concentration and credit alert thresholds valid","POLICY")
        bank=bank_position(start,end)
        scopes=build_scopes(bank)
        facilities=reconstruct_facilities(start,end,bank)
        policy=liquidity_policy(scopes,facilities)
        _,concentration_summary=concentration(bank)
        exposure=currency_exposure(bank)
        alerts=build_alerts(policy,concentration_summary,bank)
        group,snapshot,_=create_snapshots(as_of,bank,scopes,policy,concentration_summary,exposure,alerts)
        if as_of==end:
            bridge=DATA["consolidated_historical_bridge"]
            check(int(group.d0_cash_brl_cents)==int(bridge.closing_brl_cents.iloc[0]),"Final D0 position agrees with Module 05 consolidated cash","SNAPSHOT")
        result=export(source,as_of,group,bank,policy,concentration_summary,exposure,alerts)
        report("\n"+"="*90)
        report("06 - DAILY CASH POSITION | COMPLETE")
        report(f"As-of date                      : {as_of:%Y-%m-%d}")
        report(f"Historical bank account-days    : {len(bank):,}")
        report(f"Daily reporting scope rows      : {len(scopes):,}")
        report(f"Facility-days                   : {len(facilities):,}")
        report(f"Bank accounts at D0             : {len(snapshot)}")
        report("-"*90)
        for label,col in [("D-1 cash","d_minus_1_cash_brl_cents"),("D0 gross inflows","gross_inflows_brl_cents"),
                          ("D0 gross outflows","gross_outflows_brl_cents"),("D0 FX effect","fx_effect_brl_cents"),
                          ("D0 closing cash","d0_cash_brl_cents"),("Illustrative minimum cash","minimum_cash_floor_brl_cents"),
                          ("Cash above floor","cash_buffer_above_floor_brl_cents"),("Credit utilized","reconstructed_outstanding_brl_cents"),
                          ("Indicative unused credit","estimated_unused_credit_brl_cents")]:
            value=group[col]
            report(f"{label:<31}: BRL {value/100:>18,.2f}" if pd.notna(value) else f"{label:<31}: N/A")
        report(f"Cash liquidity status           : {group.liquidity_status}")
        report(f"Coverage days                   : {group.operating_cash_coverage_days}")
        report(f"Largest bank share (%)          : {group.highest_bank_share_pct:.2f}")
        report(f"Bank concentration HHI          : {group.hhi:.2f}")
        report(f"Historical alert rows           : {len(alerts):,}")
        report(f"D0 alerts                       : {len(OUTPUTS['12_alerts_snapshot_D0']):,}")
        report(f"Passed controls                 : {len(CHECKS)}")
        report("Critical validation failures    : 0")
        report(f"Output directory                : {OUTPUT_DIR}")
        report(f"Execution seconds               : {time.perf_counter()-T0:.2f}")
        report("="*90)
        write_log()
        return result
    except Exception as e:
        report(traceback.format_exc())
        report(f"06 - DAILY CASH POSITION | FAILED: {e}")
        write_log()
        raise

if __name__=="__main__":
    POSITION_MANIFEST=main()

# =============================================================================
# END OF MODULE
# =============================================================================
