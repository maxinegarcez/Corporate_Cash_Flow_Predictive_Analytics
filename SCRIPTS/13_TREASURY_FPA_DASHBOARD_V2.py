# -*- coding: utf-8 -*-
# =============================================================================
# PROJECT     : Corporate Cash Flow & Predictive Analytics
# MODULE      : 13_TREASURY_FPA_DASHBOARD
# AUTHOR      : Maxine Garcez, MBA
# INSTITUTION : USP/ESALQ | MBA Data Science & Analytics
# VERSION     : 1.1.0
# DATE        : 2026-12-29
# ENVIRONMENT : Windows | Python | Spyder
#
# OBJECTIVE
# Assemble a self-contained executive dashboard and Power BI-ready CSV tables
# from the exact audited Modules 05–12 lineage. This is presentation only:
# no synthetic data regeneration, model training or simulation changes.
#
# BUSINESS RULES
# - Select one historical scope (Group, company, or business unit) at a time.
# - Cash is semi-additive; period closing balances are never summed over time.
# - Actual and budget compare the same historical periods, with signed flows.
# - Future actuals are null: separate 2026 horizon forecasts from monthly budget.
# - Forecast/risk/backtesting are GROUP ONLY, not allocated to companies.
# - Forecast horizons are separate endpoints, not nested daily cash paths.
# - Scenario probabilities are conditional and uncalibrated; show coverage.
# - All source values remain in BRL cents. Display in BRL millions or days.
# - No external data, CDN, browser login, Power BI installation or publication.
# =============================================================================

# =============================================================================
# 01 - LIBRARIES
# =============================================================================
from pathlib import Path
from datetime import datetime
import hashlib
from html.parser import HTMLParser
import json
import os
import re
import time
import traceback
import webbrowser
import pandas as pd
import numpy as np

# =============================================================================
# 02 - CONFIGURATION
# =============================================================================
ROOT=Path(os.environ.get("CASHFLOW_PROJECT_ROOT",
    str(Path(__file__).resolve().parents[1])))
STRESS_OVERRIDE=os.environ.get("CASHFLOW_STRESS_RUN","").strip()
OPEN_DASHBOARD=True
RUN_ID=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
T0=time.perf_counter()
CHECKS,LOG,FILES=[],[],[]
OUTPUT_DIR=None
HORIZONS=[7,30,91]
SCOPES=["CONSOLIDATED","COMPANY","BUSINESS_UNIT"]

# =============================================================================
# 03 - REPORTING AND INTEGRITY
# =============================================================================
def report(message=""):
    print(message, flush=True)
    LOG.append(str(message))

def check(condition, control, section):
    ok = bool(condition)
    CHECKS.append({"section":section,"control":control,"status":"PASS" if ok else "FAIL"})
    report(f"[{'PASS' if ok else 'FAIL'}] {control}")
    if not ok:
        raise RuntimeError(control)

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def save_table(name, d):
    p = OUTPUT_DIR/name
    d.to_csv(p, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    FILES.append({"file":name,"rows":len(d),"sha256":sha(p)})
    report(f"[SAVED] {name:<45} {len(d):>8,} rows")

def verify_files(folder,m,required,label):
    names=[x["file"] for x in m["files"]]
    check(len(names)==len(set(names)) and set(required)<=set(names),f"{label}: required files listed","SOURCE")
    for x in m["files"]:
        name=x["file"]
        p=folder/name
        check(Path(name).name==name and p.is_file() and sha(p)==x["sha256"],
              f"{label}: {name} checksum","SOURCE")

def read_csv(path,dates=()):
    d=pd.read_csv(path,low_memory=False)
    for c in dates: d[c]=pd.to_datetime(d[c],format="%Y-%m-%d",errors="raise")
    return d

# =============================================================================
# 04 - DISCOVER EXACT COMPLETED MODULE 12 V2 AND UPSTREAM CONTRACTS
# =============================================================================
def discover():
    base=ROOT/"OUTPUT"/"REPORTS"/"MONTE_CARLO_LIQUIDITY_STRESS_TESTING"
    check(base.is_dir(),"Module 12 directory exists","SOURCE")
    paths=sorted(base.glob("STRESS_*"),reverse=True)
    if STRESS_OVERRIDE:
        check(re.fullmatch(r"STRESS_\d{8}_\d{6}_\d{6}",STRESS_OVERRIDE) is not None,"Explicit stress run name safe","SOURCE")
        paths=[base/STRESS_OVERRIDE]
    for folder in paths:
        p=folder/"stress_manifest.json"
        if p.is_file():
            m=read_json(p)
            if m.get("status")=="COMPLETE" and m.get("version")=="2.0.0": break
    else:
        raise RuntimeError("Run Module 12 V2 to completion before Module 13.")
    check(m["module"]=="12_MONTE_CARLO_LIQUIDITY_STRESS_TESTING" and
          folder.name=="STRESS_"+m["stress_run_id"] and m["horizons_days"]==HORIZONS,
          "Approved V2 stress identity and horizons","SOURCE")
    check(m["reporting_currency"]=="BRL" and m["monetary_unit"]=="integer cents" and
          m["residual_source"]=="2024_VALIDATION_ONLY","Stress monetary and residual contracts","SOURCE")
    verify_files(folder,m,["05_liquidity_risk_summary.csv","12_holdout_interval_coverage_summary.csv",
        "13_stress_validation_controls.csv","14_regression_stress_grid.csv","15_regression_stress_coefficients.csv"],"STRESS")
    ctl=pd.read_csv(folder/"13_stress_validation_controls.csv")
    check(len(ctl)==m["controls_passed"] and ctl.status.eq("PASS").all(),"Module 12 V2 controls approved","SOURCE")
    specs=[
      ("backtest","BACKTEST","MODEL_EVALUATION_BACKTESTING","backtest_manifest.json","11_MODEL_EVALUATION_BACKTESTING","COMPLETE"),
      ("model","MODEL","PREDICTIVE_MODELING","model_manifest.json","10_PREDICTIVE_MODELING","COMPLETE"),
      ("feature","FEATURE","FEATURE_ENGINEERING","feature_manifest.json","09_FEATURE_ENGINEERING","COMPLETE"),
      ("eda","EDA","EXPLORATORY_DATA_ANALYSIS","eda_manifest.json","08_EXPLORATORY_DATA_ANALYSIS","COMPLETE"),
      ("kpi","KPI","FINANCIAL_KPIS","kpi_manifest.json","07_FINANCIAL_KPIS","COMPLETE"),
      ("position","POSITION","DAILY_CASH_POSITION","position_manifest.json","06_DAILY_CASH_POSITION","COMPLETE"),
      ("cashflow","CASHFLOW","DIRECT_CASH_FLOW","cashflow_manifest.json","05_DIRECT_CASH_FLOW","COMPLETE"),
      ("process","PROCESS",None,"manifest.json","03_FINANCIAL_DATA_ENGINEERING","COMPLETE"),
      ("reconciliation","RECON","BANK_RECONCILIATION","reconciliation_manifest.json","04_BANK_RECONCILIATION","PASSED")]
    dirs={"stress":folder}
    manifests={"stress":m}
    for key,prefix,sub,filename,module,status in specs:
        run=m[key+"_run"]
        check(re.fullmatch(prefix+r"_\d{8}_\d{6}_\d{6}",run) is not None,f"{key}: safe run identity","SOURCE")
        d=(ROOT/"DATA"/"PROCESSED" if sub is None else ROOT/"OUTPUT"/"REPORTS"/sub)/run
        q=d/filename
        check(q.is_file() and sha(q)==m[key+"_manifest_sha256"],f"{key}: exact lineage","SOURCE")
        z=read_json(q)
        check(z["module"]==module and z["status"]==status and z["reporting_currency"]=="BRL",f"{key}: approved scope","SOURCE")
        dirs[key]=d;manifests[key]=z
    requirements={
       "cashflow":["actual_monthly.csv","actual_budget_monthly.csv","cash_flow_line_dictionary.csv"],
       "kpi":["financial_kpis_annual.csv","financial_kpis_monthly.csv","kpi_definition_dictionary.csv"],
       "position":["09_bank_snapshot_D0.csv","10_treasury_snapshot_D0.csv"],
       "backtest":["07_cash_forward_forecast.csv","11_ar_test_metrics.csv","14_cash_generalization_comparison.csv",
                   "01_cash_test_predictions.csv","02_cash_test_metrics.csv"]}
    for key,names in requirements.items(): verify_files(dirs[key],manifests[key],names,key.upper())
    check(manifests["backtest"]["test_scored"] is True and manifests["backtest"]["refit"] is False,
          "Backtest is frozen holdout","SOURCE")
    m["stress_run"]=folder.name;m["stress_manifest_sha256"]=sha(p)
    return dirs,m,manifests

# =============================================================================
# 05 - INTEGRATE HISTORICAL MANAGEMENT DATA AND BUDGET
# =============================================================================
KEY=["scope_type","scope_id","period_start","period_end"]
def selected(d):
    return d[d.scope_type.isin(SCOPES)].copy()

def data_tables(dirs,m):
    cutoff=pd.Timestamp(m["historical_end"])
    a=selected(read_csv(dirs["cashflow"]/"actual_monthly.csv",["period_start","period_end"]))
    b=selected(read_csv(dirs["cashflow"]/"actual_budget_monthly.csv",["period_start","period_end"]))
    km=read_csv(dirs["kpi"]/"financial_kpis_monthly.csv",["period_start","period_end"])
    ka=read_csv(dirs["kpi"]/"financial_kpis_annual.csv",["period_start","period_end"])
    check(not a.duplicated(KEY).any() and not km.duplicated(KEY).any() and not ka.duplicated(KEY).any(),
          "Historical period and scope keys unique","DATA")
    check(a.period_end.le(cutoff).all() and km.period_end.le(cutoff).all() and ka.period_end.le(cutoff).all(),
          "Historical actuals never exceed cutoff","DATA")
    check(a.cash_bridge_difference_brl_cents.eq(0).all(),"Monthly cash bridge reconciles","DATA")
    check(b.loc[b.period_end.gt(cutoff),["actual_brl_cents","variance_brl_cents"]].isna().all().all(),
          "Future monthly actual and variance remain null","DATA")
    check(not b.duplicated(KEY+["line_code"]).any(),"Budget line and scope keys unique","DATA")
    merge=a.merge(km,on=KEY,validate="one_to_one",suffixes=("","_kpi"))
    check(len(merge)==len(a)==len(km) and merge.closing_brl_cents.eq(merge.cash_brl_cents).all() and
          merge.operating_cash_flow_brl_cents.eq(merge.operating_cash_flow_brl_cents_kpi).all(),
          "KPI/direct statement exactly reconcile by period and scope","DATA")
    bank=read_csv(dirs["position"]/"09_bank_snapshot_D0.csv",["date"])
    treas=read_csv(dirs["position"]/"10_treasury_snapshot_D0.csv",["date"])
    group=treas[(treas.scope_type=="CONSOLIDATED")&(treas.scope_id=="GROUP")]
    annual_group=ka[(ka.scope_type=="CONSOLIDATED")&(ka.scope_id=="GROUP")&(ka.period_end==cutoff)]
    check(bank.date.eq(cutoff).all() and bank.bank_account_id.is_unique and len(group)==1 and len(annual_group)==1,
          "As-of bank and group snapshot unique","DATA")
    closing=int(group.d0_cash_brl_cents.iloc[0])
    check(closing==bank.d0_cash_brl_cents.sum()==annual_group.cash_brl_cents.iloc[0],
          "Origin bank, treasury and annual cash agree","DATA")
    # Group-only model outputs and independent scenario endpoint summaries.
    fw=read_csv(dirs["backtest"]/"07_cash_forward_forecast.csv",["origin_date","target_start","target_end"])
    risk=read_csv(dirs["stress"]/"05_liquidity_risk_summary.csv")
    cov=read_csv(dirs["stress"]/"12_holdout_interval_coverage_summary.csv")
    reg=read_csv(dirs["stress"]/"14_regression_stress_grid.csv")
    coef=read_csv(dirs["stress"]/"15_regression_stress_coefficients.csv")
    comp=read_csv(dirs["backtest"]/"14_cash_generalization_comparison.csv")
    ar=read_csv(dirs["backtest"]/"11_ar_test_metrics.csv")
    test=read_csv(dirs["backtest"]/"01_cash_test_predictions.csv",["origin_date","target_end"])
    check(fw.horizon_days.sort_values().tolist()==HORIZONS and fw.origin_date.eq(cutoff).all() and
          fw.target_start.gt(cutoff).all() and fw.forecast_status.eq("UNOBSERVED_FORWARD").all() and
          fw.origin_cash_brl_cents.eq(closing).all(),"Forecast unobserved and opens at reconciled cash","DATA")
    check(fw.predicted_closing_cash_brl_cents.eq(fw.origin_cash_brl_cents+fw.predicted_net_cash_after_fx_brl_cents).all(),
          "Forecast cash bridge","DATA")
    check(len(risk)==12 and not risk.duplicated(["horizon_days","scenario"]).any() and
          set(risk.scenario)=={"BASE","OPTIMISTIC","PESSIMISTIC","SEVERE"} and
          risk.origin_cash_brl_cents.eq(closing).all(),"Complete group risk scenario grid","DATA")
    check(risk.floor_breach_probability.between(0,1).all() and
          risk.p05_closing_cash_brl_cents.le(risk.p50_closing_cash_brl_cents).all(),
          "Scenario quantiles and conditional breach frequencies valid","DATA")
    check(len(reg)==363 and not reg.duplicated(["horizon_days","receipt_reduction_pct","supplier_increase_pct"]).any() and
          len(coef)==3 and len(cov)==3 and len(comp)==3,"V2 regression and diagnostics complete","DATA")
    check(test.origin_date.dt.year.eq(2025).all() and test.target_end.dt.year.eq(2025).all(),"Backtest predictions only 2025","DATA")
    net=b[b.line_code.eq("NET_CASH_FLOW_BEFORE_FX")]
    check(net.loc[net.comparison_available.eq(True),"variance_brl_cents"].eq(
          net.loc[net.comparison_available.eq(True),"actual_brl_cents"]-net.loc[net.comparison_available.eq(True),"budget_brl_cents"]).all(),
          "Net actual/budget variances signed and exact","DATA")
    return {"01_actual_monthly":a,"02_actual_budget_monthly":b,"03_kpis_monthly":km,
            "04_kpis_annual":ka,"05_bank_snapshot":bank,"06_treasury_snapshot":treas,
            "07_cash_forward_forecast":fw,"08_liquidity_scenario_risk":risk,"09_interval_coverage":cov,
            "10_regression_stress_grid":reg,"11_regression_stress_coefficients":coef,"12_cash_backtest_summary":comp,
            "13_ar_test_metrics":ar,"14_cash_test_predictions":test}

# =============================================================================
# 06 - BUILD COMPACT DISPLAY PAYLOAD (EXACT CENTS PRESERVED IN CSV)
# =============================================================================
def records(df,cols=None):
    if cols is not None: df=df[cols]
    return json.loads(df.to_json(orient="records",date_format="iso",date_unit="s",double_precision=10))

def payload(t,m):
    a=t["01_actual_monthly"].copy()
    k=t["04_kpis_annual"].copy()
    b=t["02_actual_budget_monthly"]
    # Carry raw signed net/OCF budget only, excluding future actuals.
    b=b[b.line_code.isin(["NET_CASH_FLOW_BEFORE_FX","OPERATING_CASH_FLOW"])]
    return dict(cutoff=m["historical_end"],run=RUN_ID,
        actual=records(a,KEY+["opening_brl_cents","closing_brl_cents","operating_cash_flow_brl_cents",
          "investing_cash_flow_brl_cents","financing_cash_flow_brl_cents","fx_effect_brl_cents","net_cash_flow_before_fx_brl_cents"]),
        budget=records(b,KEY+["line_code","actual_brl_cents","budget_brl_cents","variance_brl_cents"]),
        kpis=records(k,KEY+["cash_brl_cents","operating_cash_flow_brl_cents","free_cash_flow_proxy_brl_cents",
          "revenue_brl_cents","dso_days","dpo_inventory_days","dio_days","ccc_inventory_basis_days",
          "current_ratio","gross_debt_brl_cents"]),
        bank=records(t["05_bank_snapshot"],["bank_name","bank_account_id","company_id","business_unit_id","currency","d0_cash_brl_cents"]),
        treasury=records(t["06_treasury_snapshot"].query("scope_type=='CONSOLIDATED'"),
            ["scope_type","scope_id","d0_cash_brl_cents","d_minus_1_cash_brl_cents","minimum_cash_floor_brl_cents",
             "cash_buffer_above_floor_brl_cents","estimated_unused_credit_brl_cents","highest_bank_share_pct","liquidity_status"]),
        forecast=records(t["07_cash_forward_forecast"]),risk=records(t["08_liquidity_scenario_risk"]),
        coverage=records(t["09_interval_coverage"]),reg=records(t["10_regression_stress_grid"]),
        coef=records(t["11_regression_stress_coefficients"]),backtest=records(t["12_cash_backtest_summary"]),
        ar=records(t["13_ar_test_metrics"]),test=records(t["14_cash_test_predictions"].query("model_role=='CHAMPION'"),
          ["origin_date","horizon_days","actual_net_cash_before_fx_brl_cents","predicted_net_cash_before_fx_brl_cents"]))

# =============================================================================
# 07 - OFFLINE RESPONSIVE DASHBOARD (HTML / CSS / VANILLA JAVASCRIPT)
# =============================================================================
# No external resources: local canvas charts, filters, hover tooltips and
# semantic tables. Data is serialized once, and no server is required.
HTML=r'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Corporate Cash Flow | Treasury & FP&A</title>
<style>
:root{color-scheme:dark;--bg:#080d19;--panel:#101a2b;--line:#22334a;--text:#e5edf9;--muted:#94a8c2;--blue:#38bdf8;--purple:#a78bfa;--teal:#2dd4bf}
*{box-sizing:border-box} body{margin:0;background:var(--bg);font:14px "Segoe UI",Arial,sans-serif;color:var(--text)}
header{padding:30px 36px 24px;border-bottom:1px solid var(--line);background:linear-gradient(100deg,#14284b,#0c1220 70%)}h1{font-size:clamp(24px,3vw,36px);margin:0 0 8px;letter-spacing:-.7px}h2{font-size:21px;margin:0 0 14px}h3{font-size:16px;margin:0 0 12px}p{margin:8px 0;color:var(--muted);line-height:1.55}
nav{display:flex;gap:8px;flex-wrap:wrap;padding:15px 36px;background:#0b1423;position:sticky;top:0;z-index:3;border-bottom:1px solid var(--line)}
button,select{font:inherit;color:var(--text);background:#16253b;border:1px solid #344760;border-radius:7px;padding:9px 13px}
button{cursor:pointer}button.active{background:#164d70;border-color:#38bdf8}button:focus-visible,select:focus-visible{outline:2px solid var(--blue)}
main{max-width:1560px;margin:auto;padding:25px 36px 38px}.tab{display:none}.tab.active{display:block}
.filters{display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin:0 0 18px}.filters label{display:flex;align-items:center;gap:8px;color:var(--muted)}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:12px;margin:14px 0 20px}
.card,.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:17px;min-width:0}
.card span{color:var(--muted);font-size:12px}.card strong{display:block;font-size:25px;margin:8px 0;color:#eaf5ff;white-space:nowrap}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin:14px 0}
.full{grid-column:1/-1}.chart{width:100%;height:290px;display:block}.legend{min-height:24px;color:var(--muted);font-size:12px;display:flex;flex-wrap:wrap;gap:13px;margin-top:5px}.legend b{display:inline-block;width:9px;height:9px;border-radius:3px;margin-right:5px}
.tablewrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:10px 11px;text-align:right;border-bottom:1px solid #22334a;white-space:nowrap}th{font-size:12px;color:#a8bfd9;background:#142235}td:first-child,th:first-child{text-align:left}tbody tr:hover{background:#172740}.note{border-left:3px solid #f59e0b;background:#241e18;padding:12px 14px;color:#f4d5a2;margin:14px 0;line-height:1.5}
.tip{position:fixed;pointer-events:none;z-index:9;background:#040914;border:1px solid #4c6686;border-radius:7px;padding:9px 11px;display:none;white-space:pre;box-shadow:0 6px 26px #0009;font-size:12px}
footer{padding:18px 36px;color:var(--muted);border-top:1px solid var(--line)}.heat td{text-align:center;font-weight:650}.heat td:first-child{text-align:left}
@media(max-width:800px){header,main,nav,footer{padding-left:15px;padding-right:15px}.grid{grid-template-columns:1fr}.chart{height:255px}.cards{grid-template-columns:repeat(2,minmax(0,1fr))}.card strong{font-size:19px}}
@media(max-width:410px){.cards{grid-template-columns:1fr}}
</style></head><body>
<header><h1>Corporate Cash Flow &amp; Predictive Analytics</h1><p>Treasury &amp; FP&amp;A | Synthetic management data · BRL · Actual cutoff <strong id="cutoff"></strong></p></header>
<nav id="nav"><button data-tab="overview" class="active">Cash flow &amp; KPIs</button><button data-tab="bank">Daily treasury</button><button data-tab="forecast">Forecast &amp; backtest</button><button data-tab="risk">Liquidity risk</button><button data-tab="stress">Regression stress</button></nav>
<main>
<section id="overview" class="tab active"><h2>Historical financial performance</h2><div class="filters"><label>Reporting scope <select id="scope"></select></label><label>Year <select id="year"></select></label></div>
<div class="cards" id="kpicards"></div><div class="grid">
<div class="panel"><h3>Monthly cash generation by activity</h3><canvas class="chart" id="activities"></canvas><div class="legend" id="activitiesLegend"></div></div>
<div class="panel"><h3>Monthly closing cash</h3><canvas class="chart" id="closing"></canvas><div class="legend" id="closingLegend"></div></div>
<div class="panel"><h3>Actual vs approved budget — net before FX</h3><canvas class="chart" id="budget"></canvas><div class="legend" id="budgetLegend"></div></div>
<div class="panel"><h3>Working capital cycle by year</h3><canvas class="chart" id="ccc"></canvas><div class="legend" id="cccLegend"></div></div>
<div class="panel full"><h3>Monthly direct cash bridge — BRL millions</h3><div class="tablewrap" id="bridge"></div></div></div></section>
<section id="bank" class="tab"><h2>Daily treasury | Group, final actual date</h2><div class="cards" id="treasurycards"></div><div class="grid">
<div class="panel"><h3>Cash by banking institution</h3><canvas class="chart" id="bankchart"></canvas><div class="legend" id="bankchartLegend"></div></div>
<div class="panel"><h3>Cash by native currency, translated to BRL</h3><canvas class="chart" id="fxchart"></canvas><div class="legend" id="fxchartLegend"></div></div>
<div class="panel full"><h3>Bank accounts</h3><div class="filters"><label>Currency <select id="currency"><option>ALL</option><option>BRL</option><option>USD</option></select></label></div><div class="tablewrap" id="banktable"></div></div></div><p>Unused credit is contingent, not cash. Currency chart reflects gross translated cash, not hedge-adjusted exposure.</p></section>
<section id="forecast" class="tab"><h2>Consolidated forward forecast and 2025 holdout</h2><div class="cards" id="forecastcards"></div>
<div class="grid"><div class="panel full"><h3>Independent forward endpoints — unobserved</h3><div class="tablewrap" id="forecasttable"></div></div>
<div class="panel"><h3>Cash holdout — relative MAE vs Naive</h3><canvas class="chart" id="modelchart"></canvas><div class="legend" id="modelchartLegend"></div></div>
<div class="panel"><h3>Collection delay — independent test</h3><div class="tablewrap" id="artable"></div><p>Label: still unpaid at contractual due date +30 days, not default.</p></div>
<div class="panel full"><h3>2025 rolling-origin test | Net before FX</h3><div class="filters"><label>Horizon <select id="testh"><option>7</option><option>30</option><option>91</option></select></label></div><canvas class="chart" id="testchart"></canvas><div class="legend" id="testchartLegend"></div></div></div>
<p>These separate 2026 horizon endpoints are not a monthly budget or jointly nested daily forecast.</p></section>
<section id="risk" class="tab"><h2>Consolidated Monte Carlo &amp; liquidity stress</h2><div class="note">Conditional synthetic scenario results. Zero simulated breaches do not mean zero risk. The interval diagnostics below show undercoverage; these are not calibrated liquidity probabilities.</div>
<div class="grid"><div class="panel"><h3>P05 closing cash (BRL millions)</h3><div class="tablewrap" id="riskheat"></div><p>Color is relative to the displayed values, not a risk threshold.</p></div>
<div class="panel"><h3>Scenario median cash</h3><canvas class="chart" id="riskchart"></canvas><div class="legend" id="riskchartLegend"></div></div>
<div class="panel full"><h3>Risk and shortfall by scenario | Horizon <select id="riskh"><option>7</option><option>30</option><option selected>91</option></select></h3><div class="tablewrap" id="risktable"></div></div>
<div class="panel full"><h3>2025 empirical interval coverage | nominal 90%</h3><canvas class="chart" id="coverage"></canvas><div class="legend" id="coverageLegend"></div></div></div></section>
<section id="stress" class="tab"><h2>Regression stress response | Consolidated</h2><p>Controlled accounting experiment: receipts decrease, supplier payments increase and other components stay fixed. OLS slopes are marginal sensitivities, not predictive accuracy.</p><div class="filters"><label>Horizon <select id="regh"><option>7</option><option>30</option><option selected>91</option></select></label></div>
<div class="cards" id="regcards"></div><div class="panel"><h3>Closing cash (BRL millions) | Receipt reduction → / supplier payment increase ↓</h3><div class="tablewrap" id="regheat"></div></div></section>
</main><footer>Maxine Garcez, MBA · Corporate Cash Flow &amp; Predictive Analytics · Synthetic, illustrative management information. CSV files alongside this dashboard preserve source monetary cents.</footer><div class="tip" id="tip"></div>
<script id="payload" type="application/json">__PAYLOAD__</script><script>
const D=JSON.parse(document.getElementById("payload").textContent), $=id=>document.getElementById(id);
$("cutoff").textContent=D.cutoff;
const C=["#38bdf8","#a78bfa","#2dd4bf","#f59e0b","#f87171"],sc=["BASE","OPTIMISTIC","PESSIMISTIC","SEVERE"],H=[7,30,91];
const m=x=>x===null||x===undefined?null:Number(x)/1e8, fmt=(x,d=2)=>x==null||!Number.isFinite(Number(x))?"—":Number(x).toLocaleString("en-US",{minimumFractionDigits:d,maximumFractionDigits:d}), cash=x=>x==null?"—":"R$ "+fmt(m(x))+"m", pct=x=>x==null?"—":fmt(Number(x)*100,1)+"%", day=x=>x==null?"—":fmt(x,1)+"d", date=x=>String(x).slice(0,10);
function esc(x){return String(x??"—").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));}
function card(label,value){return '<div class="card"><span>'+esc(label)+'</span><strong>'+esc(value)+'</strong></div>'}
function table(id,headers,rows){$(id).innerHTML='<table><thead><tr>'+headers.map(x=>'<th>'+esc(x)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+esc(x)+'</td>').join('')+'</tr>').join('')+'</tbody></table>';}
function heat(id,headers,rowlabels,z){let vals=z.flat().filter(x=>x!=null),lo=Math.min(...vals),hi=Math.max(...vals);let s='<table class="heat"><thead><tr><th></th>'+headers.map(x=>'<th>'+esc(x)+'</th>').join('')+'</tr></thead><tbody>';z.forEach((r,i)=>{s+='<tr><td>'+esc(rowlabels[i])+'</td>'+r.map(v=>{let h=v==null?0:120*(v-lo)/Math.max(hi-lo,.00001);return '<td style="background:'+ (v==null?'#142235':'hsl('+h+' 56% 27%)')+'">'+fmt(v,1)+'</td>'}).join('')+'</tr>'});$(id).innerHTML=s+'</tbody></table>';}
const graphs={};
function chart(id,labels,series,kind="line",units="BRL m"){graphs[id]={labels,series,kind,units};draw(id)}
function draw(id){
 const obj=graphs[id],cv=$(id);if(!obj||!cv.clientWidth)return;
 const {labels,series,kind,units}=obj,W=cv.clientWidth,Ht=cv.clientHeight,dpr=window.devicePixelRatio||1;
 cv.width=W*dpr;cv.height=Ht*dpr;const ctx=cv.getContext("2d");ctx.scale(dpr,dpr);
 const L=55,R=W-14,T=18,B=Ht-40, pw=R-L,ph=B-T;
 let all=series.flatMap(s=>s.y).filter(x=>x!==null&&Number.isFinite(x));if(!all.length){ctx.fillStyle="#94a8c2";ctx.fillText("No data",15,25);return}
 let lo=Math.min(...all),hi=Math.max(...all);if(kind==="bar"){lo=Math.min(0,lo);hi=Math.max(0,hi)}let span=hi-lo||1;lo-=span*.07;hi+=span*.07;
 const y=v=>B-(v-lo)/(hi-lo)*ph, step=pw/Math.max(labels.length,1),x=i=>L+step*(i+.5);
 ctx.font="11px Segoe UI";ctx.textAlign="right";ctx.fillStyle="#94a8c2";
 for(let j=0;j<=4;j++){let v=lo+(hi-lo)*j/4,Y=y(v);ctx.strokeStyle="#24354d";ctx.beginPath();ctx.moveTo(L,Y);ctx.lineTo(R,Y);ctx.stroke();ctx.fillText(fmt(v,1),L-6,Y+4)}
 ctx.textAlign="left";ctx.fillText(units,L,12);if(lo<0&&hi>0){ctx.strokeStyle="#6c7d96";ctx.beginPath();ctx.moveTo(L,y(0));ctx.lineTo(R,y(0));ctx.stroke()}
 series.forEach((s,k)=>{ctx.strokeStyle=s.color||C[k%C.length];ctx.fillStyle=s.color||C[k%C.length];ctx.lineWidth=2;
 if(kind==="bar"){let bw=step*.76/series.length;s.y.forEach((v,i)=>{if(v==null)return;let X=x(i)-step*.38+k*bw;ctx.fillRect(X,y(Math.max(0,v)),Math.max(1,bw-2),Math.max(1,Math.abs(y(v)-y(0))))})}
 else{ctx.beginPath();let started=false;s.y.forEach((v,i)=>{if(v==null){started=false;return}if(!started){ctx.moveTo(x(i),y(v));started=true}else ctx.lineTo(x(i),y(v))});ctx.stroke();if(labels.length<18)s.y.forEach((v,i)=>{if(v!=null){ctx.beginPath();ctx.arc(x(i),y(v),3,0,Math.PI*2);ctx.fill()}})}
 });
 ctx.fillStyle="#94a8c2";ctx.textAlign="center";let stride=Math.max(1,Math.ceil(labels.length/Math.max(3,Math.floor(pw/60))));labels.forEach((v,i)=>{if(i%stride===0)ctx.fillText(String(v).slice(0,11),x(i),B+19)});
 cv.onmousemove=e=>{const r=cv.getBoundingClientRect(),i=Math.floor((e.clientX-r.left-L)/step);if(i<0||i>=labels.length){$("tip").style.display="none";return}
 const tip=$("tip");tip.textContent=labels[i]+"\n"+series.map(s=>s.name+": "+fmt(s.y[i])+" "+units).join("\n");tip.style.display="block";tip.style.left=Math.min(e.clientX+14,innerWidth-tip.offsetWidth-10)+"px";tip.style.top=Math.max(5,Math.min(e.clientY+14,innerHeight-tip.offsetHeight-10))+"px"};
 cv.onmouseleave=()=>$("tip").style.display="none";
 $(id+"Legend").innerHTML=series.map((s,k)=>'<span><b style="background:'+(s.color||C[k%C.length])+'"></b>'+esc(s.name)+'</span>').join("");
}
const scopeKey=x=>x.scope_type+"|"+x.scope_id;
const scopes=[...new Set(D.kpis.map(scopeKey))].sort((a,b)=>a.startsWith("CONSOLIDATED")?-1:b.startsWith("CONSOLIDATED")?1:a.localeCompare(b));
$("scope").innerHTML=scopes.map(s=>'<option value="'+esc(s)+'">'+esc(s.replace("|"," · "))+'</option>').join("");
const years=[...new Set(D.kpis.map(x=>date(x.period_end).slice(0,4)))].sort().reverse();
$("year").innerHTML=years.map(y=>'<option>'+y+'</option>').join("");
function overview(){
 let scope=$("scope").value,year=$("year").value,K=D.kpis.filter(x=>scopeKey(x)===scope).sort((a,b)=>a.period_end.localeCompare(b.period_end)),k=K.find(x=>date(x.period_end).startsWith(year));
 let a=D.actual.filter(x=>scopeKey(x)===scope&&date(x.period_start).startsWith(year)).sort((a,b)=>a.period_start.localeCompare(b.period_start));
 $("kpicards").innerHTML=k?[card("Closing cash",cash(k.cash_brl_cents)),card("Operating cash flow",cash(k.operating_cash_flow_brl_cents)),card("Free cash flow (proxy)",cash(k.free_cash_flow_proxy_brl_cents)),card("Cash conversion cycle",day(k.ccc_inventory_basis_days)),card("DSO",day(k.dso_days)),card("DPO – inventory",day(k.dpo_inventory_days)),card("DIO",day(k.dio_days)),card("Gross debt",cash(k.gross_debt_brl_cents))].join(""):"";
 let labels=a.map(x=>date(x.period_start).slice(5,7)), s=(name,col)=>({name,y:a.map(x=>m(x[col]))});
 chart("activities",labels,[s("Operating","operating_cash_flow_brl_cents"),s("Investing","investing_cash_flow_brl_cents"),s("Financing","financing_cash_flow_brl_cents")],"bar");
 chart("closing",labels,[s("Closing cash","closing_brl_cents")]);
 let b=D.budget.filter(x=>scopeKey(x)===scope&&x.line_code==="NET_CASH_FLOW_BEFORE_FX"&&date(x.period_start).startsWith(year)).sort((a,b)=>a.period_start.localeCompare(b.period_start));
 chart("budget",b.map(x=>date(x.period_start).slice(5,7)),[{name:"Actual",y:b.map(x=>m(x.actual_brl_cents))},{name:"Budget",y:b.map(x=>m(x.budget_brl_cents))}],"bar");
 chart("ccc",K.map(x=>date(x.period_end).slice(0,4)),[{name:"DSO",y:K.map(x=>x.dso_days)},{name:"DPO inventory",y:K.map(x=>x.dpo_inventory_days)},{name:"DIO",y:K.map(x=>x.dio_days)},{name:"CCC",y:K.map(x=>x.ccc_inventory_basis_days)}],"line","days");
 table("bridge",["Month","Opening","Operating","Investing","Financing","FX","Closing"],a.map(x=>[date(x.period_start).slice(0,7),...["opening","operating_cash_flow","investing_cash_flow","financing_cash_flow","fx_effect","closing"].map(c=>fmt(m(x[c+"_brl_cents"]))) ]));
}
function bank(){
 let t=D.treasury[0];$("treasurycards").innerHTML=[card("Cash D0",cash(t.d0_cash_brl_cents)),card("Cash D-1",cash(t.d_minus_1_cash_brl_cents)),card("Illustrative floor",cash(t.minimum_cash_floor_brl_cents)),card("Cash above floor",cash(t.cash_buffer_above_floor_brl_cents)),card("Indicative unused credit",cash(t.estimated_unused_credit_brl_cents)),card("Largest bank share",fmt(t.highest_bank_share_pct,1)+"%")].join("");
 function aggregate(key){let r={};D.bank.forEach(x=>r[x[key]]=(r[x[key]]||0)+m(x.d0_cash_brl_cents));let p=Object.entries(r).sort((a,b)=>b[1]-a[1]);return p}
 let bn=aggregate("bank_name"),fx=aggregate("currency");
 chart("bankchart",bn.map(x=>x[0]),[{name:"Cash",y:bn.map(x=>x[1])}],"bar");
 chart("fxchart",fx.map(x=>x[0]),[{name:"BRL equivalent",y:fx.map(x=>x[1])}],"bar");
 let c=$("currency").value;table("banktable",["Bank account","Bank","Company","Business unit","Currency","Cash BRL m"],D.bank.filter(x=>c==="ALL"||x.currency===c).map(x=>[x.bank_account_id,x.bank_name,x.company_id,x.business_unit_id,x.currency,fmt(m(x.d0_cash_brl_cents))]));
}
function forecast(){
 $("forecastcards").innerHTML=D.forecast.map(x=>card(x.horizon_days+"d closing cash",cash(x.predicted_closing_cash_brl_cents))).join("");
 table("forecasttable",["Horizon","Endpoint","Model","Gross in","Gross out","Net before FX","FX","Closing"],D.forecast.map(x=>[x.horizon_days+"d",date(x.target_end),x.algorithm,...["gross_inflows","gross_outflows","net_cash_before_fx","fx_effect","closing_cash"].map(c=>fmt(m(x["predicted_"+c+"_brl_cents"]))) ]));
 chart("modelchart",D.backtest.map(x=>x.horizon_days+"d"),[{name:"Validation 2024",y:D.backtest.map(x=>x.validation_relative_mae)},{name:"Test 2025",y:D.backtest.map(x=>x.test_relative_mae)},{name:"Naive = 1",y:D.backtest.map(()=>1)}],"bar","ratio");
 table("artable",["Model","ROC-AUC","AP","Brier","F1"],D.ar.map(x=>[x.algorithm,fmt(x.roc_auc,3),fmt(x.pr_auc_average_precision,3),fmt(x.brier,3),fmt(x.f1,3)]));
 let d=D.test.filter(x=>x.horizon_days===Number($("testh").value)).sort((a,b)=>a.origin_date.localeCompare(b.origin_date));
 chart("testchart",d.map(x=>date(x.origin_date)),[{name:"Actual",y:d.map(x=>m(x.actual_net_cash_before_fx_brl_cents))},{name:"Frozen forecast",y:d.map(x=>m(x.predicted_net_cash_before_fx_brl_cents))}]);
}
function risk(){
 let lookup=(h,s)=>D.risk.find(x=>x.horizon_days===h&&x.scenario===s);
 heat("riskheat",H.map(h=>h+"d"),sc,sc.map(s=>H.map(h=>m(lookup(h,s).p05_closing_cash_brl_cents))));
 chart("riskchart",H.map(h=>h+"d"),sc.map((s,i)=>({name:s,y:H.map(h=>m(lookup(h,s).p50_closing_cash_brl_cents)),color:[C[0],"#22c55e",C[3],C[4]][i]})),"bar");
 let h=Number($("riskh").value);table("risktable",["Scenario","P05 cash","P50 cash","CFaR 95%","ES loss vs point","Below floor"],sc.map(s=>{let x=lookup(h,s);return[s,fmt(m(x.p05_closing_cash_brl_cents)),fmt(m(x.p50_closing_cash_brl_cents)),fmt(m(x.cfar95_after_fx_brl_cents)),fmt(m(x.expected_shortfall95_loss_vs_point_brl_cents)),pct(x.floor_breach_probability)]}));
 chart("coverage",D.coverage.map(x=>x.horizon_days+"d"),[{name:"Empirical test coverage",y:D.coverage.map(x=>100*x.observed_coverage)},{name:"Nominal",y:D.coverage.map(()=>90)}],"bar","%");
}
function stress(){
 let h=Number($("regh").value),g=D.reg.filter(x=>x.horizon_days===h),c=D.coef.find(x=>x.horizon_days===h);
 $("regcards").innerHTML=[card("Receipt decline / +1 pp","R$ "+fmt(c.receipt_reduction_beta_brl_m_per_pp*1e6,0)),card("Supplier increase / +1 pp","R$ "+fmt(c.supplier_increase_beta_brl_m_per_pp*1e6,0)),card("Controlled grid",c.design_rows+" scenarios")].join("");
 let levels=[0,10,20,30,40,50];heat("regheat",levels.map(x=>x+"%"),levels.map(x=>x+"%"),levels.map(y=>levels.map(x=>m(g.find(v=>v.receipt_reduction_pct===x&&v.supplier_increase_pct===y).deterministic_closing_cash_brl_cents))));
}
let current="overview";const render={overview,bank,forecast,risk,stress};
function switchTab(id){current=id;document.querySelectorAll(".tab").forEach(x=>x.classList.toggle("active",x.id===id));document.querySelectorAll("nav button").forEach(x=>x.classList.toggle("active",x.dataset.tab===id));render[id]();}
document.querySelectorAll("nav button").forEach(x=>x.onclick=()=>switchTab(x.dataset.tab));
["scope","year"].forEach(id=>$(id).onchange=overview);$("currency").onchange=bank;$("testh").onchange=forecast;$("riskh").onchange=risk;$("regh").onchange=stress;
window.addEventListener("resize",()=>Object.keys(graphs).forEach(draw));switchTab("overview");
</script></body></html>'''

def render_html(data):
    # Escaping '<' prevents a data value from terminating the JSON script.
    return HTML.replace("__PAYLOAD__",json.dumps(data,ensure_ascii=False,allow_nan=False).replace("<","\\u003c"))

# =============================================================================
# 07B - STRUCTURAL HTML AND EMBEDDED JSON VALIDATION
# =============================================================================
# Validate stable navigation/section IDs rather than matching a human-readable
# heading. Parse the embedded JSON and verify its full content and horizons.
class DashboardParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.sections=[]
        self.tabs=[]
        self.payload_count=0
        self.in_payload=False
        self.payload_text=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag=="section" and a.get("id"):
            self.sections.append(a["id"])
        if tag=="button" and a.get("data-tab"):
            self.tabs.append(a["data-tab"])
        self.in_payload=(tag=="script" and a.get("id")=="payload"
                         and a.get("type")=="application/json")
        if self.in_payload:
            self.payload_count+=1
    def handle_data(self,data):
        if self.in_payload:
            self.payload_text.append(data)
    def handle_endtag(self,tag):
        if tag=="script":
            self.in_payload=False

def validate_dashboard(html,data):
    parser=DashboardParser()
    parser.feed(html)
    parser.close()
    required=["overview","bank","forecast","risk","stress"]
    check(parser.sections==required and parser.tabs==required,
          "All five dashboard sections and navigation targets match","FINAL")
    check(parser.payload_count==1 and "__PAYLOAD__" not in html,
          "Exactly one embedded JSON payload; no unexpanded template","FINAL")
    decoded=json.loads("".join(parser.payload_text))
    check(decoded==data,"Embedded JSON round trip preserves all dashboard tables","FINAL")
    check(len(decoded["forecast"])==3 and
          sorted(row["horizon_days"] for row in decoded["forecast"])==HORIZONS,
          "Dashboard serialized with complete group forecast","FINAL")

# =============================================================================
# 08 - EXPORT CSV CONTRACT, DASHBOARD AND DOCUMENTATION
# =============================================================================
def export(t,m):
    global OUTPUT_DIR
    data=payload(t,m)
    html=render_html(data)
    validate_dashboard(html,data)
    # Create the output directory only after serialization passes.
    OUTPUT_DIR=ROOT/"OUTPUT"/"REPORTS"/"TREASURY_FPA_DASHBOARD"/f"DASHBOARD_{RUN_ID}"
    OUTPUT_DIR.mkdir(parents=True,exist_ok=False)
    for name,df in t.items(): save_table(name+".csv",df)
    save_table("15_dashboard_validation_controls.csv",pd.DataFrame(CHECKS))
    p=OUTPUT_DIR/"treasury_fpa_dashboard.html";p.write_text(html,encoding="utf-8")
    FILES.append(dict(file=p.name,type="VISUAL",sha256=sha(p)))
    doc=OUTPUT_DIR/"POWER_BI_IMPORT_GUIDE.md"
    doc.write_text("""# Treasury & FP&A — Power BI import
Import each numbered CSV as a separate table. Monetary columns ending in
_brl_cents are integer BRL cents; divide by 100 for BRL or 100000000 for BRL m.
Dates use ISO YYYY-MM-DD. Historical facts share scope_type, scope_id and
period_start/period_end. Use a scope dimension (compound key) and a date
dimension, never join facts directly or sum across different scope levels.
Stock measures use closing balance of the last selected period. Ratios use
the audited period-level KPI; do not sum or average ratios across scopes.
Use actual and budget only at matching periods. Future actuals are null.
Forecasts and simulations are independent consolidated endpoints by
horizon_days; do not allocate to companies or join by historical month.
Regression stress grid uses horizon_days + receipt_reduction_pct +
supplier_increase_pct. Bank snapshot is as of the final historical date.
Holdout metrics are from 2025 and do not imply real-world validation.
Conditional risk probabilities have undercoverage; never label them calibrated.
The local HTML is standalone and requires no Power BI license or server.
""",encoding="utf-8")
    FILES.append(dict(file=doc.name,type="DOCUMENTATION",sha256=sha(doc)))
    inherit={k:v for k,v in m.items() if k.endswith("_run") or k.endswith("_manifest_sha256") or k in ["historical_start","historical_end","train_end","validation_end"]}
    manifest=dict(inherit,module="13_TREASURY_FPA_DASHBOARD",version="1.1.0",dashboard_run_id=RUN_ID,
        status="COMPLETE",reporting_currency="BRL",monetary_unit="integer cents",controls_passed=len(CHECKS),files=FILES,
        limitations=["Historical filters apply to actual/budget/KPI only.","Forecast and risk consolidated only.",
          "Independent horizon endpoints, not a cash path.","Conditional stress results not calibrated; no real-world claim.",
          "No actual Power BI PBIX or publication generated."])
    (OUTPUT_DIR/"dashboard_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    return p

# =============================================================================
# 09 - MAIN EXECUTION
# =============================================================================
def main():
    report("="*90);report("CORPORATE CASH FLOW & PREDICTIVE ANALYTICS")
    report("13 - TREASURY & FP&A DASHBOARD");report("="*90)
    dirs,m,_=discover()
    t=data_tables(dirs,m)
    p=export(t,m)
    report("\n"+"="*90);report("13 - TREASURY & FP&A DASHBOARD | COMPLETE")
    report(f"Historical KPI scopes        : {t['04_kpis_annual'][['scope_type','scope_id']].drop_duplicates().shape[0]}")
    report(f"Monthly actual records       : {len(t['01_actual_monthly']):,}")
    report("Dashboard sections           : 5")
    report(f"Controls passed              : {len(CHECKS)}")
    report("Critical failures            : 0")
    report(f"HTML dashboard               : {p}")
    report(f"Output directory             : {OUTPUT_DIR}")
    report(f"Execution seconds            : {time.perf_counter()-T0:.2f}");report("="*90)
    if OPEN_DASHBOARD: webbrowser.open(p.resolve().as_uri())

if __name__=="__main__":
    try: main()
    except Exception:
        report(traceback.format_exc());raise
    finally:
        logs=ROOT/"LOGS"
        if logs.is_dir(): (logs/f"13_TREASURY_FPA_DASHBOARD_{RUN_ID}.log").write_text("\n".join(LOG),encoding="utf-8")
