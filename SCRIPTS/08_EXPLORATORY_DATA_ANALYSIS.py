# -*- coding: utf-8 -*-
# =============================================================================
# PROJECT     : Corporate Cash Flow & Predictive Analytics
# MODULE      : 08_EXPLORATORY_DATA_ANALYSIS
# AUTHOR      : Maxine Garcez, MBA
# INSTITUTION : USP/ESALQ
# PROGRAM     : MBA Data Science & Analytics
# VERSION     : 1.0.0
# DATE        : 2026-12-29
# ENVIRONMENT : Windows | Python | Spyder
#
# OBJECTIVE:
# Explore the distribution, trend, seasonality, temporal dependence,
# working-capital dynamics and AR settlement behavior of the audited
# synthetic financial history before feature engineering and forecasting.
#
# INPUT:
#   - Module 07 financial KPI outputs and exact Module 03/04/05/06 lineage.
# OUTPUT:
#   - Descriptive statistics, seasonality, correlations, autocorrelation,
#     stationarity diagnostics, decomposition, outlier flags, inventory/CCC
#     attribution, point-in-time AR maturity diagnostics, charts and logs.
#
# METHODOLOGICAL RULES:
#   - Full-history analysis is DESCRIPTIVE only. For model diagnostics use
#     2021-2023 training history; 2024 validation; 2025 final test.
#     These provisional chronological splits are not randomized.
#   - No thresholds fitted on validation/test. No forecasts, missing-data
#     imputation, winsorization, or feature selection based on held-out data.
#   - Correlations are descriptive; no causal claim or automatic selection.
#   - Balance levels are semi-additive and can generate spurious correlation.
#     Model diagnostics compare flows and first differences of stock balances.
#   - Cash flow is signed; no logarithm applied to negative cash movements.
#   - Outliers retained and reviewed, not removed.
#   - AR label = amount still unpaid 30 calendar days after contractual due
#     date; compute only for matured invoices and from payments observed up
#     to that horizon. Unmatured labels are NULL, not negative outcomes.
#   - No macroeconomic series, real data, or external FX information.
# =============================================================================

# =============================================================================
# 01 - IMPORTS AND OPTIONAL DIAGNOSTICS
# =============================================================================
from pathlib import Path
from datetime import datetime
import os
import json
import re
import hashlib
import time
import traceback
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# Optional because EDA remains useful without formal stationarity tests.
# Module 00 validated statsmodels in the user's Anaconda environment.
try:
    from statsmodels.tsa.stattools import adfuller, kpss
    HAS_STATSMODELS=True
except ImportError:
    HAS_STATSMODELS=False

# =============================================================================
# 02 - CONFIGURATION AND CHRONOLOGICAL SPLIT
# =============================================================================
ROOT=Path(os.environ.get("CASHFLOW_PROJECT_ROOT",
    str(Path(__file__).resolve().parents[1])))
KPI_OVERRIDE=os.environ.get("CASHFLOW_KPI_RUN","").strip()
SHOW_PLOTS=True
TRAIN_END=pd.Timestamp("2023-12-31")
VALIDATION_END=pd.Timestamp("2024-12-31")
AR_HORIZON_DAYS=30
IQR_MULTIPLIER=3.0
RUN_ID=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
T0=time.perf_counter()
LOG=[]
CHECKS=[]
DATA={}
OUTPUTS={}
KPI_DIR=None
POSITION_DIR=None
CASHFLOW_DIR=None
PROCESS_DIR=None
RECON_DIR=None
OUTPUT_DIR=None

# Monetary analysis uses BRL units (not cents), while source money remains
# integer cents. Signed amounts preserve the direction of cash movement.
DAILY_METRICS={
    "revenue_brl_cents":"Revenue",
    "customer_receipts_brl_cents":"Customer receipts",
    "supplier_payments_brl_cents":"Supplier payments",
    "operating_cash_flow_brl_cents":"Operating cash flow",
    "investing_cash_flow_brl_cents":"Investing cash flow",
    "financing_cash_flow_brl_cents":"Financing cash flow",
    "net_cash_flow_before_fx_brl_cents":"Net cash flow before FX",
    "fx_effect_brl_cents":"FX effect",
    "cash_brl_cents":"Closing cash",
    "inventory_brl_cents":"Inventory",
    "ar_brl_cents":"Trade receivables",
    "ap_brl_cents":"Trade payables",
}
MONTHLY_RATIOS=["dso_days","dio_days","dpo_inventory_days","dpo_all_trade_days","ccc_inventory_basis_days",
                "current_ratio","quick_ratio","cash_ratio","ebitda_proxy_margin_pct","ocf_margin_pct"]
OUTLIER_METRICS=["customer_receipts_brl_cents","supplier_payments_brl_cents","operating_cash_flow_brl_cents",
                 "net_cash_flow_before_fx_brl_cents","fx_effect_brl_cents"]

# =============================================================================
# 03 - AUDIT AND LOADING HELPERS
# =============================================================================
def report(msg=""):
    print(msg)
    LOG.append(str(msg))

def check(condition,name,section):
    ok=bool(condition)
    CHECKS.append({"section":section,"control":name,"status":"PASS" if ok else "FAIL"})
    report(f"[{'PASS' if ok else 'FAIL'}] {name}")
    if not ok:
        raise RuntimeError(name)

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):
            h.update(b)
    return h.hexdigest()

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def load_csv(path):
    df=pd.read_csv(path,dtype="string",keep_default_na=False)
    for c in df:
        x=df[c].mask(df[c].str.strip().eq(""))
        if c in {"date","period","period_start","period_end","observed_start","observed_end"} or c.endswith("_date"):
            df[c]=pd.to_datetime(x,format="%Y-%m-%d",errors="raise")
        elif "_cents" in c:
            if not x.dropna().str.fullmatch(r"[+-]?\d+(?:\.0+)?").all():
                raise ValueError(f"Invalid currency cents: {path.name}.{c}")
            df[c]=pd.to_numeric(x,errors="raise").astype("Int64")
        elif c.endswith("_days") or c.endswith("_pct") or c in {"current_ratio","quick_ratio","cash_ratio","hhi"}:
            df[c]=pd.to_numeric(x,errors="raise").astype("Float64")
        else:
            df[c]=x
    return df

def check_files(directory,manifest,required,label):
    entries=manifest.get("files",[])
    names=[x["file"] for x in entries]
    check(len(names)==len(set(names)) and set(required).issubset(names),f"{label}: required files in contract","SOURCE")
    for item in entries:
        name=item["file"]
        check(Path(name).name==name,f"{label}: safe file {name}","SOURCE")
        p=directory/name
        check(p.is_file() and sha(p)==item["sha256"],f"{label}: {name} checksum valid","SOURCE")
        if name in required:
            df=load_csv(p)
            check(len(df)==item["rows"],f"{label}: {name} row count valid","SOURCE")
            DATA[p.stem]=df

# =============================================================================
# 04 - VERIFY MODULE 07 AND EXACT UPSTREAM LINEAGE
# =============================================================================
# Select latest completed KPI run. Verify all KPI/processed file hashes,
# and validate the exact 06/05/04 manifests.
def discover():
    global KPI_DIR,POSITION_DIR,CASHFLOW_DIR,PROCESS_DIR,RECON_DIR
    base=ROOT/"OUTPUT"/"REPORTS"/"FINANCIAL_KPIS"
    check(base.is_dir(),"Financial KPI report directory exists","SOURCE")
    choices=sorted((p for p in base.glob("KPI_*") if p.is_dir()),reverse=True)
    if KPI_OVERRIDE:
        check(bool(re.fullmatch(r"KPI_\d{8}_\d{6}_\d{6}",KPI_OVERRIDE)),"Explicit KPI run name valid","SOURCE")
        choices=[base/KPI_OVERRIDE]
    for directory in choices:
        path=directory/"kpi_manifest.json"
        if not path.is_file(): continue
        m=read_json(path)
        if m.get("status")=="COMPLETE":
            KPI_DIR=directory
            break
    else: raise RuntimeError("No complete Module 07 run found")
    check(m.get("module")=="07_FINANCIAL_KPIS" and KPI_DIR.name=="KPI_"+m.get("kpi_run_id",""),"Completed Module 07 identity verified","SOURCE")
    for key,prefix in [("position_run","POSITION"),("cashflow_run","CASHFLOW"),("process_run","PROCESS"),("reconciliation_run","RECON")]:
        check(bool(re.fullmatch(prefix+r"_\d{8}_\d{6}_\d{6}",m[key])),f"{key} valid","SOURCE")
    POSITION_DIR=ROOT/"OUTPUT"/"REPORTS"/"DAILY_CASH_POSITION"/m["position_run"]
    CASHFLOW_DIR=ROOT/"OUTPUT"/"REPORTS"/"DIRECT_CASH_FLOW"/m["cashflow_run"]
    PROCESS_DIR=ROOT/"DATA"/"PROCESSED"/m["process_run"]
    RECON_DIR=ROOT/"OUTPUT"/"REPORTS"/"BANK_RECONCILIATION"/m["reconciliation_run"]
    paths=[(POSITION_DIR/"position_manifest.json","position_manifest_sha256"),
           (CASHFLOW_DIR/"cashflow_manifest.json","cashflow_manifest_sha256"),
           (PROCESS_DIR/"manifest.json","process_manifest_sha256"),
           (RECON_DIR/"reconciliation_manifest.json","reconciliation_manifest_sha256")]
    for p,key in paths:
        check(p.is_file() and sha(p)==m[key],f"Exact {key} verified","SOURCE")
    pos,cf,proc,recon=[read_json(p) for p,_ in paths]
    check(pos.get("module")=="06_DAILY_CASH_POSITION" and pos.get("status")=="COMPLETE" and
          cf.get("module")=="05_DIRECT_CASH_FLOW" and cf.get("status")=="COMPLETE" and
          proc.get("module")=="03_FINANCIAL_DATA_ENGINEERING" and proc.get("status")=="COMPLETE" and
          recon.get("module")=="04_BANK_RECONCILIATION" and recon.get("status")=="PASSED" and recon.get("exception_rows")==0,
          "All required upstream runs approved","SOURCE")
    check(pos["cashflow_run"]==m["cashflow_run"] and pos["process_run"]==m["process_run"] and
          cf["process_run"]==m["process_run"] and recon["process_run"]==m["process_run"] and
          pos["cashflow_manifest_sha256"]==m["cashflow_manifest_sha256"] and
          cf["process_manifest_sha256"]==m["process_manifest_sha256"] and
          recon["process_manifest_sha256"]==m["process_manifest_sha256"],
          "Upstream manifest lineage internally consistent","SOURCE")
    check(all(x.get("reporting_currency")=="BRL" and x.get("monetary_unit")=="integer cents" for x in [m,pos,cf,proc,recon]),
          "BRL reporting scope and currency units confirmed","SOURCE")
    check_files(KPI_DIR,m,["01_daily_financial_foundation.csv","financial_kpis_monthly.csv","financial_kpis_annual.csv"],"Module 07")
    check_files(PROCESS_DIR,proc,["fact_accounts_receivable_snapshot.csv","fact_ar_ap_settlement_bridge.csv"],"Module 03")
    return m

# =============================================================================
# 05 - SERIES VALIDATION AND DATA SPLIT CONTRACT
# =============================================================================
# Only the consolidated scope is used for group time series; mixing entity
# scopes would double count cash. Company comparisons use COMPANY only.
def split_label(date):
    return np.select([date.le(TRAIN_END),date.le(VALIDATION_END)],["TRAIN","VALIDATION"],default="TEST")

def prepare_series(start,end):
    daily=DATA["01_daily_financial_foundation"]
    monthly=DATA["financial_kpis_monthly"]
    annual=DATA["financial_kpis_annual"]
    d=daily[daily.scope_type.eq("CONSOLIDATED")].copy().sort_values("date").reset_index(drop=True)
    m=monthly[monthly.scope_type.eq("CONSOLIDATED")].copy().sort_values("period_start").reset_index(drop=True)
    a=annual[annual.scope_type.eq("CONSOLIDATED")].copy().sort_values("period_start").reset_index(drop=True)
    check(d.date.is_unique and d.date.tolist()==pd.date_range(start,end).tolist(),"Daily consolidated calendar complete","SERIES")
    check(m.period_start.is_unique and m.period_start.tolist()==pd.date_range(start,end,freq="MS").tolist(),
          "Monthly consolidated calendar complete","SERIES")
    check(a.period_start.is_unique and a.period_start.tolist()==pd.date_range(start,end,freq="YS").tolist(),
          "Annual consolidated calendar complete","SERIES")
    check(start<TRAIN_END<VALIDATION_END<end,"Train/validation/test chronological split valid","SPLIT")
    check(d[list(DAILY_METRICS)].notna().all().all() and m[list(DAILY_METRICS)+MONTHLY_RATIOS].notna().all().all(),
          "Core EDA metrics populated on complete historical periods","SERIES")
    for frame,col in [(d,"date"),(m,"period_end"),(a,"period_end")]:
        frame["split"]=split_label(frame[col])
    splits=[]
    for split,sub in d.groupby("split"):
        splits.append({"split":split,"start_date":sub.date.min(),"end_date":sub.date.max(),"daily_observations":len(sub),
                       "monthly_observations":int(m.split.eq(split).sum()),
                       "permitted_use":"TRAINING_DIAGNOSTICS" if split=="TRAIN" else "DESCRIPTIVE_ONLY_NO_FIT"})
    split=pd.DataFrame(splits)
    check(int(split.daily_observations.sum())==len(d),"All observed days assigned to one chronological split","SPLIT")
    OUTPUTS["01_chronological_split_contract"]=split
    OUTPUTS["02_consolidated_daily_series"]=d[["date","split"]+list(DAILY_METRICS)].copy()
    return d,m,a

# =============================================================================
# 06 - DESCRIPTIVE STATISTICS AND YEAR-OVER-YEAR GROWTH
# =============================================================================
# Use actual BRL units for stats and preserve signed flows.
# CV is reported only for a positive mean; signed/near-zero series make
# standard deviation / mean misleading. No inference of a real-world sample.
def describe(d,m):
    rows=[]
    for frequency,frame,metrics in [("DAILY",d,list(DAILY_METRICS)),("MONTHLY",m,list(DAILY_METRICS)+MONTHLY_RATIOS)]:
        for period,sub in [("FULL_HISTORY_DESCRIPTIVE",frame),("TRAIN_ONLY",frame[frame.split.eq("TRAIN")])]:
            for col in metrics:
                unit="BRL" if "_cents" in col else ("PERCENT" if col.endswith("_pct") else ("DAYS" if col.endswith("_days") else "RATIO"))
                s=sub[col].dropna().astype(float)/(100 if unit=="BRL" else 1)
                mean=float(s.mean())
                stdev=float(s.std(ddof=1))
                rows.append({"frequency":frequency,"sample":period,"metric":col,"unit":unit,"n":len(s),
                             "missing_count":len(sub)-len(s),"mean":mean,"median":float(s.median()),
                             "standard_deviation":stdev,"minimum":float(s.min()),"maximum":float(s.max()),
                             "p05":float(s.quantile(.05)),"p25":float(s.quantile(.25)),
                             "p75":float(s.quantile(.75)),"p95":float(s.quantile(.95)),
                             "skewness":float(stats.skew(s,bias=False)) if len(s)>2 and stdev>0 else np.nan,
                             "excess_kurtosis":float(stats.kurtosis(s,fisher=True,bias=False)) if len(s)>3 and stdev>0 else np.nan,
                             "coefficient_variation_pct":100*stdev/mean if mean>0 and (s>=0).all() else np.nan,
                             "negative_count":int(s.lt(0).sum()),"zero_count":int(s.eq(0).sum())})
    OUTPUTS["03_descriptive_statistics"]=pd.DataFrame(rows)

def growth(a):
    cols=["revenue_brl_cents","operating_cash_flow_brl_cents","free_cash_flow_proxy_brl_cents",
          "cash_brl_cents","inventory_brl_cents","ar_brl_cents","ap_brl_cents"]
    x=a[["period_start","period_end"]+cols].copy()
    for c in cols:
        prev=x[c].shift()
        x[c.replace("_brl_cents","_yoy_growth_pct")]=(100*(x[c]-prev).astype("Float64")/prev.astype("Float64").mask(prev.le(0)))
    OUTPUTS["04_annual_growth"]=x

# =============================================================================
# 07 - CALENDAR SEASONALITY AND HISTORICAL CASH PATTERNS
# =============================================================================
# Report full historical descriptive profiles and training-only versions
# separately. Use per-day statistics for weekday effects, and monthly
# totals for calendar-month seasonality.
def calendar_profiles(d,m):
    rows=[]
    items=[("DAILY",d,"date"),("MONTHLY",m,"period_start")]
    for freq,frame,col in items:
        for sample,sub in [("FULL_HISTORY_DESCRIPTIVE",frame),("TRAIN_ONLY",frame[frame.split.eq("TRAIN")])]:
            sub=sub.copy()
            sub["bucket"]=sub[col].dt.dayofweek+1 if freq=="DAILY" else sub[col].dt.month
            for bucket,group in sub.groupby("bucket"):
                for metric in ["customer_receipts_brl_cents","supplier_payments_brl_cents",
                               "operating_cash_flow_brl_cents","net_cash_flow_before_fx_brl_cents"]:
                    v=group[metric].astype(float)/100
                    rows.append({"frequency":freq,"sample":sample,"bucket":int(bucket),
                                 "metric":metric,"mean_brl":v.mean(),"median_brl":v.median(),
                                 "std_brl":v.std(ddof=1),"count":len(v)})
    OUTPUTS["05_calendar_seasonality"]=pd.DataFrame(rows)
    heat=m[["period_start","net_cash_flow_before_fx_brl_cents"]].copy()
    heat["year"]=heat.period_start.dt.year
    heat["month"]=heat.period_start.dt.month
    OUTPUTS["06_monthly_cash_heatmap_data"]=heat

# =============================================================================
# 08 - TRAIN-ONLY CORRELATION, AUTOCORRELATION AND STATIONARITY
# =============================================================================
# Compare non-overlapping monthly cash/operating metrics plus changes in
# AR, AP and inventory. Simultaneous association is NOT a forecasting
# feature; target-derived/identity relationships are flagged.
def correlations(m):
    train=m[m.split.eq("TRAIN")].copy()
    selected=pd.DataFrame(index=train.index)
    for col,label in [
        ("revenue_brl_cents","Revenue"),("customer_receipts_brl_cents","Receipts"),
        ("supplier_payments_brl_cents","Supplier payments"),("operating_cash_flow_brl_cents","OCF"),
        ("net_cash_flow_before_fx_brl_cents","Net before FX"),("fx_effect_brl_cents","FX effect")]:
        selected[label]=train[col].astype(float)/100
    for col,label in [("inventory_brl_cents","Δ Inventory"),("ar_brl_cents","Δ AR"),("ap_brl_cents","Δ AP")]:
        selected[label]=train[col].astype(float).diff()/100
    selected=selected.dropna()
    rows=[]
    matrices={}
    for method in ["pearson","spearman"]:
        matrix=selected.corr(method=method)
        matrices[method]=matrix
        for left in matrix.index:
            for right in matrix.columns:
                rows.append({"sample":"TRAIN_ONLY","frequency":"MONTHLY","method":method,
                             "metric_x":left,"metric_y":right,"correlation":matrix.loc[left,right],
                             "n":len(selected),"note":"Contemporaneous descriptive association, not causation or ex-ante feature"})
    OUTPUTS["07_training_correlations"]=pd.DataFrame(rows)
    return matrices

def acf_values(values,maxlag):
    # Conventional biased sample ACF with shared denominator; no lag
    # pair re-standardization. Lag 0 = 1 when variance is positive.
    x=np.asarray(values,dtype="float64")
    x=x-x.mean()
    denom=float(np.dot(x,x))
    return np.array([np.dot(x[lag:],x[:len(x)-lag])/denom if denom>0 else np.nan for lag in range(maxlag+1)])

def serial_diagnostics(d,m):
    series_specs=[]
    for freq,frame in [("DAILY",d),("MONTHLY",m)]:
        train=frame[frame.split.eq("TRAIN")]
        for col in ["operating_cash_flow_brl_cents","net_cash_flow_before_fx_brl_cents","customer_receipts_brl_cents"]:
            series_specs.append((freq,col,"LEVEL",train[col].astype(float).to_numpy()/100))
        # A cash balance level is strongly cumulative; differences are more
        # interpretable for dependence diagnostics.
        series_specs.append((freq,"cash_brl_cents","FIRST_DIFFERENCE",np.diff(train.cash_brl_cents.astype(float).to_numpy()/100)))
    acf_rows=[]
    test_rows=[]
    for freq,col,transform,x in series_specs:
        maxlag=min(90 if freq=="DAILY" else 18,len(x)//3)
        acf=acf_values(x,maxlag)
        for lag,r in enumerate(acf):
            acf_rows.append({"sample":"TRAIN_ONLY","frequency":freq,"metric":col,"transformation":transform,
                             "lag":lag,"acf":r,"n":len(x),"approx_95_band":1.96/np.sqrt(len(x))})
        # Ljung-Box statistic is descriptive here; serial model not yet fit.
        lags=min(10,maxlag)
        q=float(len(x)*(len(x)+2)*sum(acf[i]**2/(len(x)-i) for i in range(1,lags+1)))
        test_rows.append({"sample":"TRAIN_ONLY","frequency":freq,"metric":col,"transformation":transform,
                          "test":"LJUNG_BOX","statistic":q,"p_value":stats.chi2.sf(q,lags),
                          "n":len(x),"status":"COMPUTED","qualification":"Raw-series serial correlation, not residual adequacy"})
        for test in ["ADF","KPSS"]:
            base={"sample":"TRAIN_ONLY","frequency":freq,"metric":col,"transformation":transform,
                  "test":test,"n":len(x),"statistic":np.nan,"p_value":np.nan,
                  "status":"NOT_AVAILABLE","qualification":"statsmodels optional dependency"}
            if HAS_STATSMODELS:
                try:
                    with warnings.catch_warnings(record=True) as notices:
                        warnings.simplefilter("always")
                        if test=="ADF":
                            stat,p,*rest=adfuller(x,autolag="AIC",regression="c")
                            qualification="Null: unit root (nonstationarity)"
                        else:
                            stat,p,*rest=kpss(x,regression="c",nlags="auto")
                            qualification="Null: level stationarity"
                    base.update(statistic=float(stat),p_value=float(p),status="COMPUTED",
                                qualification=qualification+("; p-value may be bounded by lookup table" if notices else ""))
                except Exception as error:
                    base.update(status="NOT_COMPUTED",qualification=str(error))
            test_rows.append(base)
    OUTPUTS["08_training_autocorrelation"]=pd.DataFrame(acf_rows)
    OUTPUTS["09_training_time_series_diagnostics"]=pd.DataFrame(test_rows)

# =============================================================================
# 09 - TRAIN-ONLY ADDITIVE SEASONAL DECOMPOSITION
# =============================================================================
# Classical 12-month centered moving average (2x12), additive seasonal
# indices normalized to zero mean, and residual. No log transform of signed
# cash flows, no extrapolation to held-out dates, no production forecast.
def decomposition(m):
    train=m[m.split.eq("TRAIN")].copy().set_index("period_start")
    x=train.operating_cash_flow_brl_cents.astype(float)/100
    check(len(x)>=24,"Training monthly OCF has at least two annual cycles","DECOMPOSITION")
    # Even seasonal window: use symmetric 2x12 centered filter.
    trend=x.rolling(12,center=True).mean().rolling(2).mean().shift(-1)
    detrended=x-trend
    seasonal_by_month=detrended.groupby(detrended.index.month).mean()
    seasonal_by_month=seasonal_by_month-seasonal_by_month.mean()
    seasonal=pd.Series(x.index.month.map(seasonal_by_month),index=x.index,dtype=float)
    residual=x-trend-seasonal
    out=pd.DataFrame({"date":x.index,"observed_brl":x.to_numpy(),"trend_brl":trend.to_numpy(),
                      "seasonal_brl":seasonal.to_numpy(),"residual_brl":residual.to_numpy(),
                      "sample":"TRAIN_ONLY","method":"CLASSICAL_ADDITIVE_12_MONTH"})
    finite=out.trend_brl.notna()
    check(np.allclose(out.loc[finite,"observed_brl"],out.loc[finite,"trend_brl"]+out.loc[finite,"seasonal_brl"]+out.loc[finite,"residual_brl"],atol=1e-6),
          "Training decomposition components reconstruct observed OCF","DECOMPOSITION")
    OUTPUTS["10_training_seasonal_decomposition"]=out
    return out

# =============================================================================
# 10 - OUTLIER THRESHOLDS FIT ONLY ON TRAINING DATA
# =============================================================================
# Outer Tukey fences use training quartiles. Flag complete historical
# series with frozen bounds, but do not remove or alter any observation.
# Outlier labels are diagnostic only and should not be used as future data.
def outliers(d):
    train=d[d.split.eq("TRAIN")]
    thresholds=[]
    flags=[]
    for col in OUTLIER_METRICS:
        v=train[col].astype(float)/100
        q1,q3=v.quantile([.25,.75])
        iqr=q3-q1
        if iqr<=0:
            thresholds.append({"metric":col,"lower_brl":np.nan,"upper_brl":np.nan,"q1_brl":q1,"q3_brl":q3,
                               "fit_sample":"TRAIN_ONLY","status":"DEGENERATE_IQR"})
            continue
        lower=q1-IQR_MULTIPLIER*iqr
        upper=q3+IQR_MULTIPLIER*iqr
        thresholds.append({"metric":col,"lower_brl":lower,"upper_brl":upper,"q1_brl":q1,"q3_brl":q3,
                           "fit_sample":"TRAIN_ONLY","status":"COMPUTED"})
        values=d[col].astype(float)/100
        for i in d.index[~values.between(lower,upper)]:
            flags.append({"date":d.loc[i,"date"],"split":d.loc[i,"split"],"metric":col,"observed_brl":values.loc[i],
                          "lower_brl":lower,"upper_brl":upper,"direction":"LOW" if values.loc[i]<lower else "HIGH",
                          "disposition":"REVIEW_NOT_REMOVED"})
    OUTPUTS["11_training_outlier_thresholds"]=pd.DataFrame(thresholds)
    OUTPUTS["12_outlier_review_flags"]=pd.DataFrame(flags,columns=["date","split","metric","observed_brl","lower_brl","upper_brl","direction","disposition"])

# =============================================================================
# 11 - INVENTORY ACCUMULATION AND CCC ATTRIBUTION
# =============================================================================
# Inventory growth = accrual inventory purchases - recognized COGS.
# Changes in CCC are decomposed algebraically into DSO/DIO/negative DPO.
# This is an accounting association, not a real-company causal inference.
def inventory_analysis(a):
    annual=DATA["financial_kpis_annual"]
    rows=[]
    for kind in ["CONSOLIDATED","COMPANY","BUSINESS_UNIT"]:
        subset=annual[annual.scope_type.eq(kind)].sort_values(["scope_id","period_start"])
        for scope_id,g in subset.groupby("scope_id"):
            prior=None
            last=None
            for r in g.itertuples():
                movement=int(r.inventory_credit_purchases_brl_cents-r.cogs_brl_cents)
                opening=int(r.inventory_brl_cents)-movement
                if prior is not None:
                    check(opening==prior,f"{kind} {scope_id} {r.period_start.year}: annual inventory bridge continues","INVENTORY")
                row={"scope_type":kind,"scope_id":scope_id,"year":r.period_start.year,
                     "opening_inventory_brl_cents":opening,"inventory_credit_purchases_brl_cents":int(r.inventory_credit_purchases_brl_cents),
                     "cogs_brl_cents":int(r.cogs_brl_cents),"inventory_change_brl_cents":movement,
                     "closing_inventory_brl_cents":int(r.inventory_brl_cents),
                     "dso_days":float(r.dso_days),"dio_days":float(r.dio_days),"dpo_inventory_days":float(r.dpo_inventory_days),
                     "ccc_days":float(r.ccc_inventory_basis_days)}
                if last:
                    row["dso_change_days"]=row["dso_days"]-last["dso_days"]
                    row["dio_change_days"]=row["dio_days"]-last["dio_days"]
                    row["negative_dpo_change_days"]=-(row["dpo_inventory_days"]-last["dpo_inventory_days"])
                    row["ccc_change_days"]=row["ccc_days"]-last["ccc_days"]
                    check(abs(row["dso_change_days"]+row["dio_change_days"]+row["negative_dpo_change_days"]-row["ccc_change_days"])<.001,
                          f"{kind} {scope_id} {r.period_start.year}: CCC change attribution reconciles","INVENTORY")
                rows.append(row)
                prior=row["closing_inventory_brl_cents"]
                last=row
    result=pd.DataFrame(rows)
    OUTPUTS["13_inventory_and_ccc_attribution"]=result
    return result

# =============================================================================
# 12 - POINT-IN-TIME AR MATURITY AND PAYMENT BEHAVIOR
# =============================================================================
# Reconstruct amount paid by the target horizon from observed settlements.
# Never use status_as_of_cutoff or last observed payment date as early
# features. Invoices issued after the cohort cutoff are excluded entirely.
# For label at due+30, maturity <= cohort cutoff is mandatory, independently
# of whether invoice was paid early. This avoids outcome-dependent selection.
def ar_cohort(cutoff,label):
    invoice=DATA["fact_accounts_receivable_snapshot"]
    fields=["invoice_id","company_id","business_unit_id","customer_id","currency","risk_band_at_issue",
            "issue_date","due_date","invoice_amount_local_cents"]
    i=invoice.loc[invoice.issue_date.le(cutoff),fields].copy()
    i["label_observation_cutoff"]=cutoff
    i["label_cohort"]=label
    i["label_horizon_date"]=i.due_date+pd.Timedelta(days=AR_HORIZON_DAYS)
    i["label_observable"]=i.label_horizon_date.le(cutoff)
    bridge=DATA["fact_ar_ap_settlement_bridge"]
    s=bridge[bridge.invoice_type.eq("AR")&bridge.date.le(cutoff)][["invoice_id","transaction_id","date","amount_local_cents"]].copy()
    s=s.merge(i[["invoice_id","issue_date","label_horizon_date","invoice_amount_local_cents"]],on="invoice_id",how="inner",validate="many_to_one")
    check(s.date.ge(s.issue_date).all() and s.amount_local_cents.gt(0).all(),f"{label}: payment events chronological and positive","AR")
    before=s[s.date.le(s.label_horizon_date)].groupby("invoice_id").amount_local_cents.sum()
    paid=i.invoice_id.map(before).fillna(0).astype("Int64")
    i["paid_by_horizon_local_cents"]=paid.where(i.label_observable).astype("Int64")
    i["unpaid_by_horizon_local_cents"]=(i.invoice_amount_local_cents-i.paid_by_horizon_local_cents).astype("Int64")
    i["target_unpaid_at_due_plus_30"]=i.unpaid_by_horizon_local_cents.gt(0).where(i.label_observable).astype("Int64")
    s=s.sort_values(["invoice_id","date","transaction_id"])
    s["cumulative_payment"]=s.groupby("invoice_id").amount_local_cents.cumsum()
    full=s[s.cumulative_payment.ge(s.invoice_amount_local_cents)].groupby("invoice_id").date.min()
    i["observed_full_settlement_date"]=i.invoice_id.map(full)
    i["observed_days_to_full_settlement"]=(i.observed_full_settlement_date-i.issue_date).dt.days.astype("Int64")
    i["observed_delay_vs_due_days"]=(i.observed_full_settlement_date-i.due_date).dt.days.astype("Int64")
    check(i.loc[~i.label_observable,"target_unpaid_at_due_plus_30"].isna().all() and
          i.loc[i.label_observable,"target_unpaid_at_due_plus_30"].notna().all(),
          f"{label}: unmatured labels remain null; matured labels fully defined","AR")
    check(i.unpaid_by_horizon_local_cents.dropna().ge(0).all() and i.observed_full_settlement_date.dropna().le(cutoff).all(),
          f"{label}: no overpayment or future observed settlement","AR")
    return i

def ar_behavior(end):
    check(DATA["fact_accounts_receivable_snapshot"].invoice_id.is_unique,"AR invoice identity unique","AR")
    cohorts=[ar_cohort(TRAIN_END,"TRAIN_CUTOFF"),ar_cohort(end,"FULL_HISTORY_DESCRIPTIVE")]
    tables=[]
    for i in cohorts:
        m=i[i.label_observable]
        ratios=m.groupby(["label_cohort","risk_band_at_issue"],as_index=False).agg(
            matured_invoices=("invoice_id","size"),
            late_or_unpaid_at_day30=("target_unpaid_at_due_plus_30","sum"),
            mean_observed_full_payment_delay_days=("observed_delay_vs_due_days","mean"))
        ratios["unpaid_at_due_plus_30_pct"]=100*ratios.late_or_unpaid_at_day30/ratios.matured_invoices
        all_counts=i.groupby(["label_cohort","risk_band_at_issue"],as_index=False).agg(total_issued=("invoice_id","size"),
            observable_labels=("label_observable","sum"))
        ratios=all_counts.merge(ratios,on=["label_cohort","risk_band_at_issue"],how="left",validate="one_to_one")
        ratios["unmatured_labels"]=ratios.total_issued-ratios.observable_labels
        tables.append(ratios)
    detail=pd.concat(cohorts,ignore_index=True)
    summary=pd.concat(tables,ignore_index=True)
    OUTPUTS["14_ar_maturity_diagnostic"]=detail
    OUTPUTS["15_ar_payment_behavior_by_risk"]=summary
    return summary

# =============================================================================
# 13 - FINANCIAL AND STATISTICAL VISUALIZATIONS
# =============================================================================
# Six readable panels per figure are avoided where dense time series need
# room. Three distinct figures: historical, training diagnostics, inventory/AR.
def visuals(folder,d,m,a,matrices,decomp,inventory,ar):
    face="#10141d"; panel="#151d2a"; blue="#4389ef"; cyan="#16c7db"; purple="#ad86f4"
    with plt.rc_context({"figure.facecolor":face,"axes.facecolor":panel,"text.color":"#e5edf7",
                         "axes.labelcolor":"#dce6f3","xtick.color":"#b7c6da","ytick.color":"#b7c6da",
                         "axes.edgecolor":"#435167","font.size":10}):
        f,axes=plt.subplots(2,2,figsize=(14,9),layout="constrained")
        ax=axes[0,0]
        val=d.net_cash_flow_before_fx_brl_cents.astype(float)/1e6
        ax.hist(val,bins=45,color=blue,alpha=.85)
        ax.axvline(val.median(),color=cyan,linestyle="--",label="Median")
        ax.set_title("Daily net cash flow before FX",loc="left")
        ax.set_xlabel("BRL thousands")
        ax.set_ylabel("Observed days")
        ax.legend(facecolor=panel,labelcolor="#e5edf7")
        ax=axes[0,1]
        ax.plot(m.period_start,m.operating_cash_flow_brl_cents.astype(float)/1e8,color=blue,label="OCF")
        ax.plot(m.period_start,m.net_cash_flow_before_fx_brl_cents.astype(float)/1e8,color=cyan,label="Net before FX",alpha=.85)
        for boundary in [TRAIN_END,VALIDATION_END]: ax.axvline(boundary,color=purple,linestyle="--",linewidth=1)
        ax.set_ylabel("BRL millions")
        ax.set_title("Monthly cash flow and split boundaries",loc="left")
        ax.legend(facecolor=panel,labelcolor="#e5edf7")
        ax=axes[1,0]
        heat=OUTPUTS["06_monthly_cash_heatmap_data"].pivot(index="year",columns="month",values="net_cash_flow_before_fx_brl_cents").astype(float)/1e8
        lim=max(abs(heat.to_numpy()).max(),.1)
        im=ax.imshow(heat,aspect="auto",cmap="RdBu_r",vmin=-lim,vmax=lim)
        ax.set_xticks(np.arange(12),["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])
        ax.set_yticks(np.arange(len(heat)),heat.index)
        for r in range(len(heat)):
            for c in range(12):
                value=heat.iloc[r,c]
                ax.text(c,r,f"{value:.1f}",ha="center",va="center",color="#10141d" if abs(value)<lim*.6 else "#edf2fa",fontsize=8)
        f.colorbar(im,ax=ax,label="BRL millions",shrink=.8)
        ax.set_title("Monthly net cash flow before FX",loc="left")
        ax=axes[1,1]
        cal=OUTPUTS["05_calendar_seasonality"]
        for metric,label,color in [("customer_receipts_brl_cents","Receipts",blue),("supplier_payments_brl_cents","Supplier payments",purple)]:
            x=cal[(cal.frequency=="DAILY")&(cal["sample"]=="FULL_HISTORY_DESCRIPTIVE")&(cal.metric==metric)]
            ax.plot(x.bucket,x.mean_brl/1000,marker="o",label=label,color=color)
        ax.set_xticks(range(1,8),["Mon","Tue","Wed","Thu","Fri","Sat","Sun"])
        ax.axhline(0,color="#b7c6da",linewidth=.7)
        ax.set_ylabel("Mean BRL thousands per calendar day")
        ax.set_title("Weekday cash activity",loc="left")
        ax.legend(facecolor=panel,labelcolor="#e5edf7")
        f.suptitle("Exploratory Financial Analysis | Historical description (2021–2025)",fontsize=17,fontweight="bold")
        f.savefig(folder/"eda_historical_cash_patterns.png",dpi=170,bbox_inches="tight")

        f2,axes=plt.subplots(2,2,figsize=(14,9),layout="constrained")
        ax=axes[0,0]
        mat=matrices["pearson"]
        im=ax.imshow(mat.to_numpy(),cmap="RdBu_r",vmin=-1,vmax=1,aspect="equal")
        ax.set_xticks(np.arange(len(mat)),mat.columns,rotation=55,ha="right",fontsize=8)
        ax.set_yticks(np.arange(len(mat)),mat.index,fontsize=8)
        for r in range(len(mat)):
            for c in range(len(mat)):
                v=mat.iloc[r,c]
                ax.text(c,r,f"{v:.2f}",ha="center",va="center",fontsize=7,color="#10141d" if abs(v)<.65 else "#f1f5fa")
        f2.colorbar(im,ax=ax,shrink=.75)
        ax.set_title("Pearson correlations | monthly train only",loc="left")
        ax=axes[0,1]
        acf=OUTPUTS["08_training_autocorrelation"]
        acf=acf[(acf.frequency=="DAILY")&(acf.metric=="net_cash_flow_before_fx_brl_cents")]
        ax.vlines(acf.lag,0,acf.acf,color=blue)
        ax.axhline(0,color="#b7c6da",linewidth=.7)
        bound=float(acf.approx_95_band.iloc[0])
        ax.axhspan(-bound,bound,color=purple,alpha=.20,label="Approx. white-noise band")
        ax.set_xlabel("Lag (calendar days)")
        ax.set_title("ACF | daily net cash flow, train only",loc="left")
        ax.legend(facecolor=panel,labelcolor="#e5edf7",fontsize=8)
        ax=axes[1,0]
        ax.plot(decomp.date,decomp.observed_brl/1e6,color=blue,label="Observed")
        ax.plot(decomp.date,decomp.trend_brl/1e6,color=cyan,label="Centered trend")
        ax.set_ylabel("BRL millions")
        ax.set_title("OCF additive decomposition | train only",loc="left")
        ax.legend(facecolor=panel,labelcolor="#e5edf7")
        ax=axes[1,1]
        ax.bar(decomp.date,decomp.seasonal_brl/1e6,width=18,color=np.where(decomp.seasonal_brl>=0,cyan,purple),label="Seasonal")
        ax.plot(decomp.date,decomp.residual_brl/1e6,color=blue,linewidth=1.2,label="Residual")
        ax.axhline(0,color="#b7c6da",linewidth=.7)
        ax.set_ylabel("BRL millions")
        ax.set_title("Seasonal and residual components | train only",loc="left")
        ax.legend(facecolor=panel,labelcolor="#e5edf7")
        f2.suptitle("Model Diagnostics | Training 2021–2023 only",fontsize=17,fontweight="bold")
        f2.savefig(folder/"eda_training_diagnostics.png",dpi=170,bbox_inches="tight")

        f3,axes=plt.subplots(2,2,figsize=(14,9),layout="constrained")
        c=inventory[inventory.scope_type.eq("CONSOLIDATED")].sort_values("year")
        year=c.year.astype(str)
        ax=axes[0,0]
        x=np.arange(len(c))
        ax.bar(x-.18,c.inventory_credit_purchases_brl_cents/1e8,.36,label="Inventory purchases",color=blue)
        ax.bar(x+.18,c.cogs_brl_cents/1e8,.36,label="COGS",color=cyan)
        ax.set_xticks(x,year)
        ax.set_ylabel("BRL millions")
        ax.set_title("Inventory acquisition vs consumption",loc="left")
        ax.legend(facecolor=panel,labelcolor="#e5edf7")
        ax=axes[0,1]
        ax.plot(year,c.closing_inventory_brl_cents/1e8,marker="o",color=blue,label="Closing inventory")
        ax.set_ylabel("BRL millions")
        ax.set_title("Accumulated inventory balance",loc="left")
        ax=axes[1,0]
        ax.plot(year,c.ccc_days,marker="o",color="#edf2fa",label="CCC")
        ax.plot(year,c.dio_days,marker="o",color=cyan,label="DIO")
        ax.plot(year,c.dso_days,marker="o",color=blue,label="DSO")
        ax.plot(year,c.dpo_inventory_days,marker="o",color=purple,label="DPO inventory")
        ax.set_ylabel("Days")
        ax.set_title("Cash conversion cycle components",loc="left")
        ax.legend(facecolor=panel,labelcolor="#e5edf7",fontsize=8,ncol=2)
        ax=axes[1,1]
        q=ar[ar.label_cohort.eq("TRAIN_CUTOFF")].set_index("risk_band_at_issue").reindex(["LOW","MEDIUM","HIGH"])
        rates=q.unpaid_at_due_plus_30_pct.astype(float)
        bars=ax.bar(q.index,rates,color=[blue,cyan,purple])
        ax.bar_label(bars,labels=[f"{v:.1f}%\n(n={int(n):,})" for v,n in zip(rates,q.matured_invoices)],padding=4,color="#e5edf7",fontsize=9)
        ax.set_ylim(0,max(float(rates.max())*1.4,5))
        ax.set_ylabel("Matured invoices unpaid at due +30 (%)")
        ax.set_title("Observed AR payment behavior | training cohort",loc="left")
        f3.suptitle("Working Capital & Receivables | Synthetic operating patterns",fontsize=17,fontweight="bold")
        f3.savefig(folder/"eda_working_capital_and_ar.png",dpi=170,bbox_inches="tight")
        if SHOW_PLOTS: plt.show()
        else:
            for figure in [f,f2,f3]: plt.close(figure)

# =============================================================================
# 14 - EXPORT AUDITABLE EDA ARTIFACTS AND EXECUTION MANIFEST
# =============================================================================
def export(source,d,m,a,matrices,decomp,inventory,ar):
    global OUTPUT_DIR
    OUTPUT_DIR=ROOT/"OUTPUT"/"REPORTS"/"EXPLORATORY_DATA_ANALYSIS"/f"EDA_{RUN_ID}"
    OUTPUT_DIR.mkdir(parents=True,exist_ok=False)
    OUTPUTS["16_eda_validation_controls"]=pd.DataFrame(CHECKS)
    files=[]
    for name,df in OUTPUTS.items():
        path=OUTPUT_DIR/f"{name}.csv"
        df.to_csv(path,index=False,encoding="utf-8",date_format="%Y-%m-%d")
        files.append({"file":path.name,"rows":len(df),"sha256":sha(path)})
        report(f"[SAVED] {path.name:<45} {len(df):>10,} rows")
    visuals(OUTPUT_DIR,d,m,a,matrices,decomp,inventory,ar)
    for name in ["eda_historical_cash_patterns.png","eda_training_diagnostics.png","eda_working_capital_and_ar.png"]:
        path=OUTPUT_DIR/name
        files.append({"file":name,"sha256":sha(path),"type":"VISUAL"})
    manifest={"module":"08_EXPLORATORY_DATA_ANALYSIS","version":"1.0.0","eda_run_id":RUN_ID,"status":"COMPLETE",
              "kpi_run":KPI_DIR.name,"kpi_manifest_sha256":sha(KPI_DIR/"kpi_manifest.json"),
              "position_run":POSITION_DIR.name,"position_manifest_sha256":sha(POSITION_DIR/"position_manifest.json"),
              "cashflow_run":CASHFLOW_DIR.name,"cashflow_manifest_sha256":sha(CASHFLOW_DIR/"cashflow_manifest.json"),
              "process_run":PROCESS_DIR.name,"process_manifest_sha256":sha(PROCESS_DIR/"manifest.json"),
              "reconciliation_run":RECON_DIR.name,"reconciliation_manifest_sha256":sha(RECON_DIR/"reconciliation_manifest.json"),
              "historical_start":source["historical_start"],"historical_end":source["historical_end"],
              "train_end":str(TRAIN_END.date()),"validation_end":str(VALIDATION_END.date()),
              "reporting_currency":"BRL","monetary_unit":"integer cents in source; analysis statistics are BRL where labeled",
              "controls_passed":len(CHECKS),"optional_statsmodels_available":HAS_STATSMODELS,
              "ar_label_horizon_days_after_due":AR_HORIZON_DAYS,
              "limitations":["Synthetic data; descriptive patterns do not prove real behavior.",
                             "Full-history charts are descriptive, not fit/selection material.",
                             "Contemporaneous correlations are not causal and not ex-ante predictors.",
                             "Centered decomposition is training diagnostic only and not a forecasting feature.",
                             "Unmatured invoice labels remain null.",
                             "No observations removed or modified."],"files":files}
    (OUTPUT_DIR/"eda_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    return manifest

def write_log():
    (ROOT/"LOGS").mkdir(parents=True,exist_ok=True)
    (ROOT/"LOGS"/f"08_EXPLORATORY_DATA_ANALYSIS_{RUN_ID}.txt").write_text("\n".join(LOG),encoding="utf-8")

# =============================================================================
# 15 - EXECUTION SUMMARY
# =============================================================================
def main():
    if not ROOT.is_dir():
        raise FileNotFoundError(f"Project root does not exist: {ROOT}")
    report("="*90)
    report("CORPORATE CASH FLOW & PREDICTIVE ANALYTICS")
    report("08 - EXPLORATORY DATA ANALYSIS")
    report("="*90)
    try:
        source=discover()
        start=pd.Timestamp(source["historical_start"])
        end=pd.Timestamp(source["historical_end"])
        d,m,a=prepare_series(start,end)
        describe(d,m)
        growth(a)
        calendar_profiles(d,m)
        matrices=correlations(m)
        serial_diagnostics(d,m)
        decomp=decomposition(m)
        outliers(d)
        inventory=inventory_analysis(a)
        ar=ar_behavior(end)
        result=export(source,d,m,a,matrices,decomp,inventory,ar)
        group=inventory[inventory.scope_type.eq("CONSOLIDATED")].sort_values("year")
        first,last=group.iloc[0],group.iloc[-1]
        report("\n"+"="*90)
        report("08 - EXPLORATORY DATA ANALYSIS | COMPLETE")
        report(f"Daily observations               : {len(d):,}")
        report(f"Monthly observations             : {len(m):,}")
        report(f"Training days                    : {int(d.split.eq('TRAIN').sum()):,}")
        report(f"Validation days                  : {int(d.split.eq('VALIDATION').sum()):,}")
        report(f"Test days                        : {int(d.split.eq('TEST').sum()):,}")
        report(f"Descriptive statistics rows      : {len(OUTPUTS['03_descriptive_statistics']):,}")
        report(f"Training-only correlation rows   : {len(OUTPUTS['07_training_correlations']):,}")
        report(f"Outlier review flags             : {len(OUTPUTS['12_outlier_review_flags']):,}")
        report(f"DIO first / last year            : {first.dio_days:.2f} / {last.dio_days:.2f} days")
        report(f"CCC first / last year            : {first.ccc_days:.2f} / {last.ccc_days:.2f} days")
        report(f"Inventory closing first / last   : BRL {first.closing_inventory_brl_cents/100:,.2f} / {last.closing_inventory_brl_cents/100:,.2f}")
        report("AR training cohort (unpaid at due +30):")
        for r in ar[ar.label_cohort.eq("TRAIN_CUTOFF")].itertuples():
            report(f"  {r.risk_band_at_issue:<8} {r.unpaid_at_due_plus_30_pct:>7.2f}% | observable {r.observable_labels:,} | immature {r.unmatured_labels:,}")
        report(f"ADF / KPSS dependency            : {'AVAILABLE' if HAS_STATSMODELS else 'NOT AVAILABLE; optional tests skipped'}")
        report(f"Passed controls                  : {len(CHECKS)}")
        report("Critical validation failures     : 0")
        report(f"Output directory                 : {OUTPUT_DIR}")
        report(f"Execution seconds                : {time.perf_counter()-T0:.2f}")
        report("="*90)
        write_log()
        return result
    except Exception as error:
        report(traceback.format_exc())
        report(f"08 - EXPLORATORY DATA ANALYSIS | FAILED: {error}")
        write_log()
        raise

if __name__=="__main__":
    EDA_MANIFEST=main()

# =============================================================================
# END OF MODULE
# =============================================================================
