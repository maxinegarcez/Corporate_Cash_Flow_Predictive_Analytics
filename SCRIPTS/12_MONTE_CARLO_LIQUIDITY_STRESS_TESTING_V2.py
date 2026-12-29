# -*- coding: utf-8 -*-
# =============================================================================
# PROJECT     : Corporate Cash Flow & Predictive Analytics
# MODULE      : 12_MONTE_CARLO_LIQUIDITY_STRESS_TESTING
# AUTHOR      : Maxine Garcez, MBA
# INSTITUTION : USP/ESALQ
# PROGRAM     : MBA Data Science & Analytics
# VERSION     : 2.0.0
# DATE        : 2026-12-29
# ENVIRONMENT : Windows | Python | Spyder
#
# OBJECTIVE
# Quantify conditional terminal liquidity risk around the frozen 7/30/91-day
# cash-flow forecasts, using paired empirical Monte Carlo draws and explicit
# treasury stress scenarios. Produce CFaR, lower-tail expected shortfall,
# funding-gap estimates and deterministic sensitivity/reverse-stress tests.
#
# BUSINESS RULES
# - Original point forecasts and model artifacts remain unchanged.
# - Sample entire residual vectors from 2024 validation, actual-minus-
#   predicted, to retain observed within-horizon dependence and bias.
# - 2025 test outcomes are used for interval coverage diagnostics ONLY.
# - Gross receipts/payments are floored at zero; disclose clipping.
# - FX shock is an incremental hypothetical translation effect on observed
#   origin USD cash exposure; no external rates or macroeconomic variables.
# - Stress assumptions are illustrative, not forecast event probabilities.
# - Other-inflow haircuts proxy financing/other receipt pressure; the model
#   cannot isolate financing flows. Extra CAPEX is explicitly incremental.
# - Risk is for END-OF-HORIZON cash relative to fixed origin floor. Separate
#   horizons are NOT paths; no daily minimum, joint or first-passage risk.
# - Validation residuals were used for model selection, and historical
#   windows overlap. 10k draws do not create 10k independent observations.
# - Zero observed breaches do not prove zero real-world liquidity risk.
# =============================================================================

# =============================================================================
# 01 - IMPORTS
# =============================================================================
from pathlib import Path
from datetime import datetime
import os
import json
import re
import hashlib
import time
import traceback

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =============================================================================
# 02 - CONFIGURATION AND REPRODUCIBILITY
# =============================================================================
ROOT=Path(os.environ.get("CASHFLOW_PROJECT_ROOT",
    str(Path(__file__).resolve().parents[1])))
BACKTEST_OVERRIDE=os.environ.get("CASHFLOW_BACKTEST_RUN","").strip()
SHOW_PLOTS=True
SEED=20261229
N_SIM=10_000
HORIZONS=(7,30,91)
CONFIDENCE=0.95
RUN_ID=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
T0=time.perf_counter()
CHECKS,LOG,FILES=[],[],[]
OUTPUT_DIR=None
# OCF is modeled independently in 10 and does not drive gross cash identity.
# We therefore use only the five mutually reconcilable cash components.
COMPONENTS=["customer_receipts","other_inflows","supplier_payments","other_outflows","fx_effect"]
NONNEGATIVE=COMPONENTS[:4]
PRED=["predicted_"+c+"_brl_cents" for c in COMPONENTS]
RES=["residual_"+c+"_brl_cents" for c in COMPONENTS]

# =============================================================================
# 03 - ILLUSTRATIVE TREASURY STRESS PARAMETERS
# =============================================================================
# Multipliers apply to already simulated nonnegative cumulative components.
# Incremental CAPEX is in BRL per 30 calendar days, scaled by horizon/30.
# FX percentage applies ONCE to origin USD gross cash translated into BRL;
# it is an additional endpoint shock, not a projected FX market return.
# These assumptions are deliberate narrative scenarios; no scenario weights.
SCENARIOS={
    "BASE":dict(customer_factor=1.00,other_inflow_factor=1.00,supplier_factor=1.00,
                other_outflow_factor=1.00,fx_shock_pct=0.0,incremental_capex_brl_per_30d=0),
    "OPTIMISTIC":dict(customer_factor=1.10,other_inflow_factor=1.10,supplier_factor=0.95,
                other_outflow_factor=0.95,fx_shock_pct=0.03,incremental_capex_brl_per_30d=0),
    "PESSIMISTIC":dict(customer_factor=0.80,other_inflow_factor=0.70,supplier_factor=1.10,
                other_outflow_factor=1.10,fx_shock_pct=-0.05,incremental_capex_brl_per_30d=2_000_000),
    "SEVERE":dict(customer_factor=0.50,other_inflow_factor=0.25,supplier_factor=1.25,
                other_outflow_factor=1.25,fx_shock_pct=-0.15,incremental_capex_brl_per_30d=7_500_000),
}
COLORS={"BASE":"#38bdf8","OPTIMISTIC":"#22c55e","PESSIMISTIC":"#f59e0b","SEVERE":"#f87171"}

# =============================================================================
# 04 - REPORTING AND INTEGRITY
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
# 05 - EXACT BACKTEST, MODEL AND PROCESSED LINEAGE
# =============================================================================
def discover():
    base=ROOT/"OUTPUT"/"REPORTS"/"MODEL_EVALUATION_BACKTESTING"
    check(base.is_dir(),"Backtesting directory exists","SOURCE")
    paths=sorted(base.glob("BACKTEST_*"),reverse=True)
    if BACKTEST_OVERRIDE:
        check(re.fullmatch(r"BACKTEST_\d{8}_\d{6}_\d{6}",BACKTEST_OVERRIDE) is not None,
              "Explicit backtest run safe","SOURCE")
        paths=[base/BACKTEST_OVERRIDE]
    for d in paths:
        p=d/"backtest_manifest.json"
        if p.is_file():
            m=read_json(p)
            if m.get("status")=="COMPLETE": break
    else:
        raise RuntimeError("No completed Module 11 backtest.")
    check(m["module"]=="11_MODEL_EVALUATION_BACKTESTING" and d.name=="BACKTEST_"+m["backtest_run_id"],
          "Backtest identity verified","SOURCE")
    check(m["test_scored"] is True and m["refit"] is False and m["reselection"] is False,
          "Frozen model and holdout contract","SOURCE")
    check(m["reporting_currency"]=="BRL" and m["monetary_unit"]=="integer cents" and
          m["horizons_days"]==list(HORIZONS) and m["residual_sign"]=="actual_minus_predicted" and
          m["cash_components"][:5]==COMPONENTS,"Approved cash, currency and residual contracts","SOURCE")
    check([m[k] for k in ["historical_start","train_end","validation_end","historical_end"]]
          ==["2021-01-01","2023-12-31","2024-12-31","2025-12-31"],"Historical split contract","SOURCE")
    check(m["calibration_candidate_file"]=="05_cash_validation_residual_pool.csv" and
          m["forward_forecast_file"]=="07_cash_forward_forecast.csv","Explicit calibration and forecast inputs","SOURCE")
    verify_files(d,m,["01_cash_test_predictions.csv","05_cash_validation_residual_pool.csv",
                       "07_cash_forward_forecast.csv","17_backtest_validation_controls.csv"],"BACKTEST")
    controls=pd.read_csv(d/"17_backtest_validation_controls.csv")
    check(len(controls)==m["controls_passed"] and controls.status.eq("PASS").all(),"Module 11 controls approved","SOURCE")
    specs=[
      ("model","MODEL",ROOT/"OUTPUT"/"REPORTS"/"PREDICTIVE_MODELING","model_manifest.json","COMPLETE","10_PREDICTIVE_MODELING"),
      ("feature","FEATURE",ROOT/"OUTPUT"/"REPORTS"/"FEATURE_ENGINEERING","feature_manifest.json","COMPLETE","09_FEATURE_ENGINEERING"),
      ("eda","EDA",ROOT/"OUTPUT"/"REPORTS"/"EXPLORATORY_DATA_ANALYSIS","eda_manifest.json","COMPLETE","08_EXPLORATORY_DATA_ANALYSIS"),
      ("kpi","KPI",ROOT/"OUTPUT"/"REPORTS"/"FINANCIAL_KPIS","kpi_manifest.json","COMPLETE","07_FINANCIAL_KPIS"),
      ("position","POSITION",ROOT/"OUTPUT"/"REPORTS"/"DAILY_CASH_POSITION","position_manifest.json","COMPLETE","06_DAILY_CASH_POSITION"),
      ("cashflow","CASHFLOW",ROOT/"OUTPUT"/"REPORTS"/"DIRECT_CASH_FLOW","cashflow_manifest.json","COMPLETE","05_DIRECT_CASH_FLOW"),
      ("process","PROCESS",ROOT/"DATA"/"PROCESSED","manifest.json","COMPLETE","03_FINANCIAL_DATA_ENGINEERING"),
      ("reconciliation","RECON",ROOT/"OUTPUT"/"REPORTS"/"BANK_RECONCILIATION","reconciliation_manifest.json","PASSED","04_BANK_RECONCILIATION")]
    files={}
    for key,prefix,root,filename,status,module in specs:
        run=m[key+"_run"]
        check(re.fullmatch(prefix+r"_\d{8}_\d{6}_\d{6}",run) is not None,f"{key}: safe run name","SOURCE")
        folder=root/run
        q=folder/filename
        check(q.is_file() and sha(q)==m[key+"_manifest_sha256"],f"{key}: exact source lineage","SOURCE")
        z=read_json(q)
        check(z["status"]==status and z["module"]==module and z["reporting_currency"]=="BRL",
              f"{key}: approved upstream scope","SOURCE")
        files[key]=(folder,z)
    proc,pm=files["process"]
    check(set(pm["transaction_currencies"])=={"BRL","USD"},"BRL/USD synthetic scope","SOURCE")
    verify_files(proc,pm,["fact_bank_balance_daily.csv"],"PROCESS")
    md,mm=files["model"]
    check(mm["champions"]==m["champions"] and mm["fit_scope"]=="TRAIN_ONLY" and
          mm["test_scored"] is False,"Expected original frozen champions","SOURCE")
    verify_files(md,mm,["02_cash_validation_predictions.csv"],"MODEL")
    m["backtest_run"]=d.name
    m["backtest_manifest_sha256"]=sha(p)
    return d,proc,md,m

# =============================================================================
# 06 - CASH FORECAST, RESIDUAL POOL AND USD EXPOSURE
# =============================================================================
def int_columns(df,columns,label):
    for c in columns:
        n=pd.to_numeric(df[c],errors="raise")
        check(n.notna().all() and n.mod(1).eq(0).all(),f"{label}: {c} integer cents","DATA")
        df[c]=n.astype("int64")

def load_inputs(d,proc,md,m):
    forecast=read_csv(d/m["forward_forecast_file"],["origin_date","target_start","target_end"]).sort_values("horizon_days")
    pool=read_csv(d/m["calibration_candidate_file"],["origin_date","target_end"]).sort_values(["horizon_days","origin_date"])
    old=read_csv(md/"02_cash_validation_predictions.csv",["origin_date","target_end"])
    check(len(forecast)==3 and forecast.horizon_days.tolist()==list(HORIZONS) and
          forecast.forecast_status.eq("UNOBSERVED_FORWARD").all() and
          forecast.origin_date.eq(pd.Timestamp(m["historical_end"])).all(),"Three unobserved horizon forecasts","DATA")
    check((forecast.target_start==forecast.origin_date+pd.Timedelta(days=1)).all() and
          (forecast.target_end==forecast.origin_date+pd.to_timedelta(forecast.horizon_days,unit="D")).all() and
          not any(c.startswith("actual_") for c in forecast),"Exact forward intervals and no future actual","DATA")
    check(pool.source_split.eq("VALIDATION").all() and pool.origin_date.dt.year.eq(2024).all() and
          pool.target_end.dt.year.eq(2024).all() and
          (pool.target_end==pool.origin_date+pd.to_timedelta(pool.horizon_days,unit="D")).all() and
          not pool.duplicated(["horizon_days","origin_date"]).any(),"Only mature 2024 calibration residuals","DATA")
    int_columns(forecast,[c for c in forecast if c.endswith("_cents")],"FORECAST")
    int_columns(pool,[c for c in pool if c.endswith("_cents")],"RESIDUAL")
    champ={x["horizon_days"]:x["algorithm"] for x in m["champions"] if x["dataset"]=="CASH"}
    for h in HORIZONS:
        f=forecast[forecast.horizon_days.eq(h)].iloc[0]
        g=pool[pool.horizon_days.eq(h)]
        check(f.algorithm==champ[h] and g.algorithm.eq(champ[h]).all() and len(g)==366-h,
              f"{h}d: residual pool and champion identities","DATA")
        v=old[(old.horizon_days==h)&(old.algorithm==champ[h])].sort_values("origin_date")
        check(np.array_equal(g.origin_date.to_numpy(),v.origin_date.to_numpy()) and
              all(np.array_equal(g["residual_"+c+"_brl_cents"].to_numpy(),
                  (v["actual_"+c+"_brl_cents"]-v["predicted_"+c+"_brl_cents"]).to_numpy()) for c in COMPONENTS),
              f"{h}d: residuals independently reconcile to Module 10 predictions","DATA")
    check(forecast[PRED[:4]].ge(0).all().all(),"Forecast gross components nonnegative","DATA")
    for frame,prefix in [(forecast,"predicted_"),(pool,"residual_")]:
        col=lambda c:frame[prefix+c+"_brl_cents"]
        check(col("gross_inflows").eq(col("customer_receipts")+col("other_inflows")).all() and
              col("gross_outflows").eq(col("supplier_payments")+col("other_outflows")).all() and
              col("net_cash_before_fx").eq(col("gross_inflows")-col("gross_outflows")).all() and
              col("net_cash_after_fx").eq(col("net_cash_before_fx")+col("fx_effect")).all(),
              f"{prefix} cash component identities","DATA")
    check(forecast.predicted_closing_cash_brl_cents.eq(forecast.origin_cash_brl_cents+
          forecast.predicted_net_cash_after_fx_brl_cents).all() and
          pool.residual_closing_cash_brl_cents.eq(pool.residual_net_cash_after_fx_brl_cents).all(),
          "Closing cash and residual bridges","DATA")
    check(forecast.origin_cash_brl_cents.nunique()==1 and forecast.origin_floor_brl_cents.nunique()==1 and
          forecast.origin_floor_brl_cents.ge(0).all(),"Common origin cash and policy floor","DATA")
    b=read_csv(proc/"fact_bank_balance_daily.csv",["date"])
    b=b[b.date.eq(pd.Timestamp(m["historical_end"]))].copy()
    check(len(b)>0 and b.bank_account_id.is_unique and set(b.currency)=={"BRL","USD"} and b.version.eq("ACTUAL").all(),
          "Actual bank accounts at origin","DATA")
    int_columns(b,["closing_brl_cents","closing_local_cents"],"BANK")
    check(b.closing_brl_cents.ge(0).all() and b.closing_brl_cents.sum()==forecast.origin_cash_brl_cents.iloc[0],
          "Origin bank balances reconcile to forecast opening cash","DATA")
    usd=int(b.loc[b.currency.eq("USD"),"closing_brl_cents"].sum())
    exposure=b.groupby("currency",as_index=False).agg(accounts=("bank_account_id","size"),
        native_closing_cents=("closing_local_cents","sum"),origin_cash_brl_cents=("closing_brl_cents","sum"))
    exposure["origin_date"]=pd.Timestamp(m["historical_end"])
    report(f"USD origin translated cash exposure: BRL {usd/100:,.2f}")
    return forecast,pool,usd,exposure

# =============================================================================
# 07 - PAIRWISE EMPIRICAL MONTE CARLO SIMULATION
# =============================================================================
# One entire row is sampled each draw to preserve actual joint residuals.
# No multivariate Gaussian assumption, independent component draws or
# multiplication of historical error by sqrt(h) is used.
def apply_shock(values,scenario,h,usd):
    x=values.copy()
    for j,key in enumerate(["customer_factor","other_inflow_factor","supplier_factor","other_outflow_factor"]):
        x[:,j]=np.rint(x[:,j]*scenario[key]).astype("int64")
    capex=int(round(scenario["incremental_capex_brl_per_30d"]*100*h/30))
    fx=int(round(usd*scenario["fx_shock_pct"]))
    x[:,3]+=capex
    x[:,4]+=fx
    return x,capex,fx

def totals(x,opening):
    inflow=x[:,0]+x[:,1]
    outflow=x[:,2]+x[:,3]
    net=inflow-outflow
    after=net+x[:,4]
    return inflow,outflow,net,after,opening+after

def disjoint(d,h):
    d=d.sort_values("origin_date")
    return len(d.iloc[::h])

def simulate(forecast,pool,usd):
    draws,points,sample_stats,correlations=[],[],[],[]
    for h in HORIZONS:
        f=forecast[forecast.horizon_days.eq(h)].iloc[0]
        r=pool[pool.horizon_days.eq(h)].reset_index(drop=True)
        residual=r[RES].to_numpy(dtype="int64")
        # Separate deterministic seed per horizon. Pair across scenarios only.
        rng=np.random.default_rng(np.random.SeedSequence([SEED,h]))
        indices=rng.integers(0,len(r),size=N_SIM)
        raw=f[PRED].to_numpy(dtype="int64")[None,:]+residual[indices]
        clipped=raw[:,:4]<0
        base=raw.copy()
        base[:,:4]=np.maximum(base[:,:4],0)
        opening=int(f.origin_cash_brl_cents);floor=int(f.origin_floor_brl_cents)
        sample_stats.append(dict(horizon_days=h,validation_pool_rows=len(r),
            fixed_disjoint_sample_rows=disjoint(r,h),draws=N_SIM,distinct_residual_rows_sampled=int(np.unique(indices).size),
            any_gross_component_clipped_pct=100*clipped.any(axis=1).mean(),
            customer_clipped_pct=100*clipped[:,0].mean(),other_inflow_clipped_pct=100*clipped[:,1].mean(),
            supplier_clipped_pct=100*clipped[:,2].mean(),other_outflow_clipped_pct=100*clipped[:,3].mean()))
        for source,z in [("VALIDATION_POOL",residual),("SAMPLED_VECTORS",residual[indices])]:
            c=pd.DataFrame(z,columns=COMPONENTS).corr()
            for a in COMPONENTS:
                for b in COMPONENTS:
                    correlations.append(dict(horizon_days=h,source=source,component_a=a,component_b=b,pearson=c.loc[a,b]))
        paired={}
        for name,s in SCENARIOS.items():
            x,capex,fx=apply_shock(base,s,h,usd)
            inflow,outflow,net,after,closing=totals(x,opening)
            point,_,_=apply_shock(f[PRED].to_numpy(dtype="int64")[None,:],s,h,usd)
            pi,po,pn,pa,pc=totals(point,opening)
            draw=pd.DataFrame(dict(horizon_days=h,scenario=name,simulation_id=np.arange(1,N_SIM+1),
                sampled_residual_origin=r.origin_date.to_numpy()[indices],
                customer_receipts_brl_cents=x[:,0],other_inflows_brl_cents=x[:,1],
                supplier_payments_brl_cents=x[:,2],other_outflows_brl_cents=x[:,3],
                fx_effect_brl_cents=x[:,4],gross_inflows_brl_cents=inflow,gross_outflows_brl_cents=outflow,
                net_cash_before_fx_brl_cents=net,net_cash_after_fx_brl_cents=after,
                closing_cash_brl_cents=closing,origin_cash_brl_cents=opening,origin_floor_brl_cents=floor,
                incremental_capex_brl_cents=capex,incremental_fx_shock_brl_cents=fx,
                liquidity_gap_brl_cents=np.maximum(floor-closing,0),below_floor=closing<floor,
                negative_cash=closing<0))
            check((x[:,:4]>=0).all() and (closing==opening+net+x[:,4]).all() and
                  (draw.net_cash_before_fx_brl_cents==inflow-outflow).all(),f"{h}d {name}: cash accounting identities","SIM")
            paired[name]=closing
            draws.append(draw)
            p=dict(horizon_days=h,scenario=name,origin_date=f.origin_date,target_end=f.target_end,
               algorithm=f.algorithm,origin_cash_brl_cents=opening,origin_floor_brl_cents=floor,
               usd_origin_exposure_brl_cents=usd,incremental_capex_brl_cents=capex,incremental_fx_shock_brl_cents=fx,
               deterministic_net_before_fx_brl_cents=int(pn[0]),deterministic_net_after_fx_brl_cents=int(pa[0]),
               deterministic_closing_cash_brl_cents=int(pc[0]))
            p.update({"deterministic_"+c+"_brl_cents":int(v) for c,v in zip(COMPONENTS,point[0])})
            points.append(p)
        check(np.all(paired["OPTIMISTIC"]>=paired["BASE"]) and np.all(paired["BASE"]>=paired["PESSIMISTIC"]) and
              np.all(paired["PESSIMISTIC"]>=paired["SEVERE"]),f"{h}d: paired scenario monotonic order","SIM")
        check(int(points[-4]["deterministic_closing_cash_brl_cents"])==int(f.predicted_closing_cash_brl_cents),
              f"{h}d: BASE deterministic forecast remains frozen","SIM")
        report(f"[SIMULATED] {h}d | {N_SIM:,} draws x {len(SCENARIOS)} scenarios")
    return pd.concat(draws,ignore_index=True),pd.DataFrame(points),pd.DataFrame(sample_stats),pd.DataFrame(correlations)

# =============================================================================
# 08 - CFaR, EXPECTED SHORTFALL, ENDPOINT LIQUIDITY AND REVERSE STRESS
# =============================================================================
def risk_metrics(draws,points):
    rows,reverse,paired=[],[],[]
    tail_count=int(round((1-CONFIDENCE)*N_SIM))
    check(tail_count==500,"Worst 5% tail uses 500 simulation draws","RISK")
    for (h,scenario),d in draws.groupby(["horizon_days","scenario"],sort=False):
        p=points[(points.horizon_days==h)&points.scenario.eq(scenario)].iloc[0]
        x=d.closing_cash_brl_cents.to_numpy(dtype="int64")
        net=d.net_cash_after_fx_brl_cents.to_numpy(dtype="int64")
        before=d.net_cash_before_fx_brl_cents.to_numpy(dtype="int64")
        gap=d.liquidity_gap_brl_cents.to_numpy(dtype="int64")
        q=np.quantile(x,[.01,.05,.50,.95,.99])
        tail=float(np.sort(net)[:tail_count].mean())
        before5=float(np.quantile(before,.05))
        net5=float(np.quantile(net,.05))
        floor=int(p.origin_floor_brl_cents);opening=int(p.origin_cash_brl_cents)
        breaches=int((x<floor).sum());negative=int((x<0).sum())
        # Cash Flow at Risk = downside relative to this scenario's frozen
        # deterministic net, floored at zero. Also report absolute tail flow.
        cf95=max(0,float(p.deterministic_net_after_fx_brl_cents)-net5)
        es_loss=max(0,float(p.deterministic_net_after_fx_brl_cents)-tail)
        rows.append(dict(horizon_days=h,scenario=scenario,simulations=len(d),
            origin_cash_brl_cents=opening,origin_floor_brl_cents=floor,
            deterministic_closing_cash_brl_cents=p.deterministic_closing_cash_brl_cents,
            mean_closing_cash_brl_cents=float(x.mean()),std_closing_cash_brl_cents=float(x.std(ddof=1)),
            p01_closing_cash_brl_cents=q[0],p05_closing_cash_brl_cents=q[1],p50_closing_cash_brl_cents=q[2],
            p95_closing_cash_brl_cents=q[3],p99_closing_cash_brl_cents=q[4],
            p05_net_before_fx_brl_cents=before5,p05_net_after_fx_brl_cents=net5,
            cfar95_before_fx_brl_cents=max(0,float(p.deterministic_net_before_fx_brl_cents)-before5),
            cfar95_after_fx_brl_cents=cf95,expected_shortfall95_net_after_fx_brl_cents=tail,
            expected_shortfall95_loss_vs_point_brl_cents=es_loss,
            floor_breach_count=breaches,floor_breach_probability=breaches/len(d),
            negative_cash_count=negative,negative_cash_probability=negative/len(d),
            expected_funding_gap_brl_cents=float(gap.mean()),
            conditional_funding_gap_brl_cents=float(gap[gap>0].mean()) if (gap>0).any() else np.nan,
            p95_funding_gap_brl_cents=float(np.quantile(gap,.95)),
            max_simulated_gap_brl_cents=int(gap.max())))
        # Additional deterministic outflow required to reach floor for the
        # selected endpoint quantile. No advice to borrow/spend this amount.
        reverse.append(dict(horizon_days=h,scenario=scenario,origin_floor_brl_cents=floor,
            additional_outflow_to_floor_at_p05_brl_cents=max(0,float(q[1])-floor),
            additional_outflow_to_floor_at_p50_brl_cents=max(0,float(q[2])-floor),
            p05_floor_buffer_brl_cents=float(q[1])-floor,
            deterministic_floor_buffer_brl_cents=int(p.deterministic_closing_cash_brl_cents)-floor))
        check(q[0]<=q[1]<=q[2]<=q[3]<=q[4] and np.isclose(q[1],opening+net5) and tail<=net5+1e-6 and
              0<=breaches<=N_SIM and 0<=negative<=N_SIM,f"{h}d {scenario}: quantile and tail controls","RISK")
    for h,g in draws.groupby("horizon_days"):
        p=g.pivot(index="simulation_id",columns="scenario",values="closing_cash_brl_cents")
        for scenario in SCENARIOS:
            delta=p[scenario]-p["BASE"]
            paired.append(dict(horizon_days=h,scenario=scenario,
                               mean_delta_vs_base_brl_cents=delta.mean(),
                               p05_delta_vs_base_brl_cents=delta.quantile(.05),
                               p50_delta_vs_base_brl_cents=delta.quantile(.5),
                               p95_delta_vs_base_brl_cents=delta.quantile(.95)))
    return pd.DataFrame(rows),pd.DataFrame(reverse),pd.DataFrame(paired)

# =============================================================================
# 09 - DETERMINISTIC ONE-FACTOR SENSITIVITY
# =============================================================================
def sensitivity(forecast,usd):
    definitions=[
      ("CUSTOMER_RECEIPTS_-10%",{"customer_factor":.9}),
      ("CUSTOMER_RECEIPTS_-25%",{"customer_factor":.75}),
      ("OTHER_INFLOWS_-50%",{"other_inflow_factor":.5}),
      ("SUPPLIER_PAYMENTS_+10%",{"supplier_factor":1.1}),
      ("OTHER_OUTFLOWS_+15%",{"other_outflow_factor":1.15}),
      ("USD_TRANSLATION_-5%",{"fx_shock_pct":-.05}),
      ("USD_TRANSLATION_+5%",{"fx_shock_pct":.05}),
      ("EXTRA_CAPEX_2M_PER_30D",{"incremental_capex_brl_per_30d":2_000_000}),
    ]
    rows=[]
    for _,f in forecast.iterrows():
        h=int(f.horizon_days);opening=int(f.origin_cash_brl_cents);floor=int(f.origin_floor_brl_cents)
        original=int(f.predicted_closing_cash_brl_cents)
        for name,params in definitions:
            s={**SCENARIOS["BASE"],**params}
            x,capex,fx=apply_shock(f[PRED].to_numpy(dtype="int64")[None,:],s,h,usd)
            _,_,_,_,close=totals(x,opening)
            rows.append(dict(horizon_days=h,shock=name,base_closing_cash_brl_cents=original,
                stressed_closing_cash_brl_cents=int(close[0]),delta_brl_cents=int(close[0])-original,
                buffer_above_floor_brl_cents=int(close[0])-floor,
                incremental_capex_brl_cents=capex,incremental_fx_shock_brl_cents=fx))
    return pd.DataFrame(rows)

# =============================================================================
# 10 - OUT-OF-SAMPLE INTERVAL COVERAGE (DIAGNOSTIC ONLY)
# =============================================================================
# Reconstruct each frozen 2025 prediction's interval using the EXACT 2024
# residual pool with the same nonnegative clipping rule. No test residual
# is used to modify the simulation or select thresholds. Finite empirical
# quantiles use all validation residuals, not a new calibration procedure.
def coverage_diagnostic(backtest,pool,m):
    test=read_csv(backtest/"01_cash_test_predictions.csv",["origin_date","target_end"])
    t=test[test.model_role.eq("CHAMPION")].copy()
    check(t.origin_date.dt.year.eq(2025).all() and t.target_end.dt.year.eq(2025).all() and
          not t.duplicated(["horizon_days","origin_date"]).any(),"Interval diagnostics restricted to 2025 champion outcomes","DIAGNOSTIC")
    rows,summary=[],[]
    for h in HORIZONS:
        g=t[t.horizon_days.eq(h)].sort_values("origin_date")
        r=pool[pool.horizon_days.eq(h)]
        residual=r[RES].to_numpy(dtype="int64")
        for _,x in g.iterrows():
            base=x[PRED].to_numpy(dtype="int64")[None,:]+residual
            base[:,:4]=np.maximum(base[:,:4],0)
            _,_,_,_,close=totals(base,int(x.origin_cash_brl_cents))
            lo,hi=np.quantile(close,[.05,.95])
            actual=int(x.actual_closing_cash_brl_cents)
            rows.append(dict(origin_date=x.origin_date,target_end=x.target_end,horizon_days=h,
                actual_closing_cash_brl_cents=actual,interval_p05_brl_cents=lo,interval_p95_brl_cents=hi,
                interval_width_brl_cents=hi-lo,covered=lo<=actual<=hi,below_interval=actual<lo,above_interval=actual>hi))
        z=pd.DataFrame([q for q in rows if q["horizon_days"]==h])
        summary.append(dict(horizon_days=h,test_origins=len(z),nominal_coverage=.90,
            observed_coverage=z.covered.mean(),
            coverage_status="BELOW_NOMINAL" if z.covered.mean()<.90 else "AT_OR_ABOVE_NOMINAL",below_interval_rate=z.below_interval.mean(),
            above_interval_rate=z.above_interval.mean(),mean_interval_width_brl_cents=z.interval_width_brl_cents.mean(),
            nonoverlap_origins=len(z.iloc[::h]),nonoverlap_coverage=z.iloc[::h].covered.mean()))
        check(len(z)==365-h and (z.interval_p05_brl_cents<=z.interval_p95_brl_cents).all() and
              ((z.covered.astype(int)+z.below_interval.astype(int)+z.above_interval.astype(int))==1).all(),
              f"{h}d: test interval diagnostic partition","DIAGNOSTIC")
    return pd.DataFrame(rows),pd.DataFrame(summary)

# =============================================================================
# 11 - VISUAL ANALYTICS
# =============================================================================
def save_fig(fig,name):
    p=OUTPUT_DIR/name
    fig.savefig(p,dpi=160,bbox_inches="tight",facecolor=fig.get_facecolor())
    FILES.append(dict(file=name,type="VISUAL",sha256=sha(p)))
    if SHOW_PLOTS: plt.show()
    plt.close(fig)

def visuals(draws,risk,sens,coverage):
    plt.style.use("dark_background")
    fig,axs=plt.subplots(1,3,figsize=(15,5),layout="constrained")
    for h,ax in zip(HORIZONS,axs):
        g=draws[draws.horizon_days.eq(h)]
        for name in SCENARIOS:
            x=g.loc[g.scenario.eq(name),"closing_cash_brl_cents"]/1e8
            ax.hist(x,bins=35,density=True,histtype="step",lw=1.6,color=COLORS[name],label=name)
        ax.set(title=f"{h}-day terminal cash",xlabel="BRL millions",ylabel="Density")
        ax.legend(fontsize=7)
    fig.suptitle("Conditional liquidity distributions | 10,000 paired draws per scenario")
    save_fig(fig,"liquidity_scenario_distributions.png")
    fig,axs=plt.subplots(1,2,figsize=(13,5),layout="constrained")
    for name in SCENARIOS:
        r=risk[risk.scenario.eq(name)].sort_values("horizon_days")
        x=r.horizon_days.to_numpy()
        med=r.p50_closing_cash_brl_cents.to_numpy()/1e8
        lo=r.p05_closing_cash_brl_cents.to_numpy()/1e8
        hi=r.p95_closing_cash_brl_cents.to_numpy()/1e8
        axs[0].errorbar(x,med,yerr=np.vstack([med-lo,hi-med]),fmt="o",capsize=5,color=COLORS[name],label=name)
        axs[1].plot(x,(r.p05_closing_cash_brl_cents-r.origin_floor_brl_cents)/1e8,"o",color=COLORS[name],label=name)
    floor=risk.origin_floor_brl_cents.iloc[0]/1e8
    axs[0].axhline(floor,color="white",ls=":",label="Origin floor")
    axs[0].set(title="Independent endpoint P05–P95 ranges",xlabel="Horizon (days)",ylabel="Closing cash (BRL millions)",xticks=list(HORIZONS))
    axs[1].axhline(0,color="white",ls=":")
    axs[1].set(title="P05 buffer above origin floor",xlabel="Horizon (days)",ylabel="Buffer (BRL millions)",xticks=list(HORIZONS))
    for ax in axs: ax.legend(fontsize=8)
    fig.suptitle("Treasury liquidity risk | Not a daily path")
    save_fig(fig,"liquidity_percentiles_and_buffer.png")
    fig,ax=plt.subplots(figsize=(11,5.5),layout="constrained")
    d=sens[sens.horizon_days.eq(91)].sort_values("delta_brl_cents")
    y=np.arange(len(d))
    labels=d.shock.str.replace("_"," ",regex=False)
    ax.barh(y,d.delta_brl_cents/1e8,color=np.where(d.delta_brl_cents<0,"#f87171","#22c55e"))
    ax.set_yticks(y,labels);ax.axvline(0,color="white",lw=.8)
    ax.set(title="91-day deterministic sensitivity | One factor at a time",xlabel="Change in closing cash (BRL millions)")
    save_fig(fig,"cash_sensitivity_tornado.png")
    fig,ax=plt.subplots(figsize=(8,4.5),layout="constrained")
    ax.bar(coverage.horizon_days.astype(str),100*coverage.observed_coverage,color="#38bdf8")
    ax.axhline(90,color="white",ls="--",label="Nominal 90%")
    ax.set(title="2025 empirical interval coverage | Diagnostic only",xlabel="Horizon (days)",ylabel="Coverage (%)",ylim=(0,100))
    ax.legend()
    save_fig(fig,"holdout_interval_coverage.png")

# =============================================================================
# 12 - STRESS RESPONSE EXPERIMENT AND DESCRIPTIVE OLS
# =============================================================================
# A controlled, deterministic two-factor experiment is not another ML model.
# Hold all other forecast components fixed and independently vary receipt
# reductions and supplier-payment increases from 0 to 50 percentage points.
# OLS is fitted to the designed responses, not historical outcomes; its
# near-perfect R2 follows from the accounting identity, not forecast accuracy.
def regression_stress(forecast):
    grids,coeffs=[],[]
    levels=np.arange(0,51,5)
    for _,f in forecast.iterrows():
        h=int(f.horizon_days)
        opening=int(f.origin_cash_brl_cents)
        floor=int(f.origin_floor_brl_cents)
        p=f[PRED].to_numpy(dtype="int64")
        rx,sy=np.meshgrid(levels,levels)
        rx,sy=rx.ravel(),sy.ravel()
        X=np.column_stack([np.ones(len(rx)),rx,sy])
        x=np.repeat(p[None,:],len(rx),axis=0)
        x[:,0]=np.rint(x[:,0]*(1-rx/100)).astype("int64")
        x[:,2]=np.rint(x[:,2]*(1+sy/100)).astype("int64")
        _,_,_,_,close=totals(x,opening)
        y=close.astype(float)/1e8
        beta,_,_,_=np.linalg.lstsq(X,y,rcond=None)
        fitted=X@beta
        r2=1-np.sum((fitted-y)**2)/np.sum((y-y.mean())**2) if np.var(y)>0 else np.nan
        check(np.linalg.matrix_rank(X)==3 and np.max(np.abs(fitted-y))<1e-6,
              f"{h}d: OLS reproduces deterministic two-factor cash identity","REGRESSION")
        check(np.isclose(beta[1],-p[0]/1e10,atol=1e-7) and np.isclose(beta[2],-p[2]/1e10,atol=1e-7),
              f"{h}d: OLS slopes match one-percentage-point cash impacts","REGRESSION")
        for a,b,c,q in zip(rx,sy,close,fitted):
            grids.append(dict(horizon_days=h,receipt_reduction_pct=int(a),supplier_increase_pct=int(b),
                deterministic_closing_cash_brl_cents=int(c),ols_fitted_closing_cash_brl_cents=int(round(q*1e8)),
                origin_floor_brl_cents=floor,below_origin_floor=bool(c<floor)))
        coeffs.append(dict(horizon_days=h,design_rows=len(rx),intercept_brl_m=beta[0],
            receipt_reduction_beta_brl_m_per_pp=beta[1],supplier_increase_beta_brl_m_per_pp=beta[2],
            design_r2=r2,interpretation="ACCOUNTING_RESPONSE_NOT_PREDICTIVE_VALIDATION"))
    return pd.DataFrame(grids),pd.DataFrame(coeffs)

# =============================================================================
# 13 - EXECUTIVE RISK MATRIX, SCENARIO STRESS COMPARISON AND OLS SURFACE
# =============================================================================
def enhanced_visuals(risk,paired,grid,coeff,preview=False):
    plt.style.use("dark_background")
    names=list(SCENARIOS)
    hs=list(HORIZONS)
    subtitle=" | rounded values from previous run" if preview else ""
    # MATRIX: downside endpoint and its difference from deterministic BASE.
    # Dollar units, rather than risk scores, make the size of the buffer clear.
    p05=risk.pivot(index="scenario",columns="horizon_days",values="p05_closing_cash_brl_cents").loc[names,hs]/1e8
    base=risk[risk.scenario.eq("BASE")].set_index("horizon_days").loc[hs,"deterministic_closing_cash_brl_cents"]/1e8
    delta=p05-base
    fig,axs=plt.subplots(1,2,figsize=(13.2,5.5),layout="constrained")
    for ax,mat,title,cmap in [(axs[0],p05,"P05 closing cash | BRL m","RdYlGn"),
                              (axs[1],delta,"P05 vs frozen Base forecast | BRL m","RdYlGn")]:
        z=mat.to_numpy()
        im=ax.imshow(z,aspect="auto",cmap=cmap)
        for i in range(len(names)):
            for j in range(len(hs)):
                txt=f"{z[i,j]:.2f}" if ax is axs[0] else f"{z[i,j]:+.2f}"
                ax.text(j,i,txt,ha="center",va="center",fontweight="bold",fontsize=13,color="#111827",
                        bbox=dict(facecolor="white",edgecolor="none",alpha=.72,boxstyle="round,pad=.27"))
        ax.set_xticks(range(len(hs)),[f"{h} days" for h in hs])
        ax.set_yticks(range(len(names)),names)
        ax.set_title(title,pad=13);fig.colorbar(im,ax=ax,shrink=.74)
    floor=risk.origin_floor_brl_cents.iloc[0]/1e8
    fig.suptitle("MONTE CARLO | Liquidity risk matrix"+subtitle,fontsize=17,fontweight="bold")
    fig.supxlabel(f"Point-in-time terminal cash • 5th empirical percentile • Origin floor BRL {floor:.2f}m • Colors are relative, not risk thresholds",fontsize=10)
    save_fig(fig,"monte_carlo_risk_matrix.png")
    # STRESS: for each horizon, show actual simulated endpoints as median and
    # low percentile; vertical line marks the unchanged Base point forecast.
    fig,axs=plt.subplots(1,3,figsize=(15,5.8),layout="constrained")
    for h,ax in zip(hs,axs):
        g=risk[risk.horizon_days.eq(h)].set_index("scenario").loc[names]
        ypos=np.arange(len(names))
        med=g.p50_closing_cash_brl_cents.to_numpy()/1e8
        low=g.p05_closing_cash_brl_cents.to_numpy()/1e8
        b=float(base.loc[h])
        for j,n in enumerate(names):
            ax.plot([low[j],med[j]],[j,j],lw=6,color=COLORS[n],solid_capstyle="round")
            ax.scatter(med[j],j,color=COLORS[n],s=65,zorder=3)
            ax.scatter(low[j],j,facecolors="#10141f",edgecolors=COLORS[n],s=65,zorder=3,linewidth=2)
            ax.annotate(f"{med[j]:.1f}",(med[j],j),xytext=(5,11),textcoords="offset points",fontsize=9)
            ax.annotate(f"{low[j]:.1f}",(low[j],j),xytext=(-6,-15),textcoords="offset points",ha="right",fontsize=9)
        ax.axvline(b,ls="--",color="#e2e8f0",lw=1.2,label="Base point forecast")
        ax.set_yticks(ypos,names);ax.invert_yaxis();ax.set_ylim(3.6,-.6)
        ax.set(title=f"{h} days",xlabel="Closing cash (BRL m)")
        ax.set_xlim(min(low)-max(2,(max(med)-min(low))*.17),max(med)+max(2,(max(med)-min(low))*.15))
        ax.grid(axis="x",alpha=.18)
        ax.legend(loc="lower right",fontsize=8)
    fig.suptitle("LIQUIDITY STRESS TEST | P05 and median by scenario"+subtitle,fontsize=17,fontweight="bold")
    fig.supxlabel("Hollow dot = P05  |  Filled dot = median  |  Axis focuses on scenario range; origin floor is BRL %.2fm"%floor,fontsize=10)
    save_fig(fig,"liquidity_stress_scenarios.png")
    # REGRESSION: designed 91-day surface and three horizon conditional lines.
    # The fit illustrates marginal stress sensitivity, not probabilities.
    s=grid[grid.horizon_days.eq(91)].pivot(index="supplier_increase_pct",columns="receipt_reduction_pct",values="deterministic_closing_cash_brl_cents")/1e8
    fig,axs=plt.subplots(1,2,figsize=(13,5.8),layout="constrained")
    im=axs[0].imshow(s.to_numpy(),origin="lower",extent=[-2.5,52.5,-2.5,52.5],aspect="auto",cmap="RdYlGn")
    for yy in [0,10,20,30,40,50]:
        for xx in [0,10,20,30,40,50]:
            axs[0].text(xx,yy,f"{s.loc[yy,xx]:.1f}",ha="center",va="center",fontsize=8,color="#111827",
                        bbox=dict(facecolor="white",edgecolor="none",alpha=.68,pad=1.5))
    axs[0].set(title="91-day stress response | BRL m",xlabel="Reduction in receipts (%)",ylabel="Increase in supplier payments (%)",
               xticks=np.arange(0,51,10),yticks=np.arange(0,51,10))
    fig.colorbar(im,ax=axs[0],shrink=.77)
    levels=np.arange(0,51,5)
    for h,color in zip(hs,["#38bdf8","#a78bfa","#2dd4bf"]):
        c=coeff[coeff.horizon_days.eq(h)].iloc[0]
        line=c.intercept_brl_m+c.receipt_reduction_beta_brl_m_per_pp*levels+c.supplier_increase_beta_brl_m_per_pp*10
        axs[1].plot(levels,line,"o-",color=color,lw=2,ms=3,label=f"{h}d | {c.receipt_reduction_beta_brl_m_per_pp:+.3f}m / pp")
    axs[1].set(title="OLS response | suppliers +10%",xlabel="Reduction in receipts (%)",ylabel="Closing cash (BRL m)")
    axs[1].grid(alpha=.18);axs[1].legend(fontsize=9)
    fig.suptitle("REGRESSION STRESS TEST | Controlled two-factor response",fontsize=17,fontweight="bold")
    fig.supxlabel("Other forecast components held constant • OLS explains the accounting response, not predictive model performance",fontsize=10)
    save_fig(fig,"regression_stress_testing.png")

# =============================================================================
# 14 - EXPORT SIMULATION DATA AND RISK MANIFEST
# =============================================================================
def export(m,draws,points,stats,cor,risk,reverse,paired,sens,coverage_rows,coverage_summary,exposure,grid,coeff):
    check(len(draws)==len(HORIZONS)*len(SCENARIOS)*N_SIM and
          not draws.duplicated(["horizon_days","scenario","simulation_id"]).any(),"Simulation primary key and complete grid","FINAL")
    check(draws.groupby(["horizon_days","scenario"]).size().eq(N_SIM).all(),"10,000 draws for each horizon/scenario","FINAL")
    check(draws.sampled_residual_origin.dt.year.eq(2024).all(),"All simulated innovations from 2024 only","FINAL")
    check(len(risk)==12 and len(reverse)==12 and len(sens)==24,"Complete risk, reverse stress and sensitivity grid","FINAL")
    assumptions=pd.DataFrame([dict(scenario=name,**params) for name,params in SCENARIOS.items()])
    tables=[
        ("01_scenario_assumptions.csv",assumptions),
        ("02_origin_currency_exposure.csv",exposure),
        ("03_scenario_point_forecasts.csv",points),
        ("04_monte_carlo_simulations.csv",draws),
        ("05_liquidity_risk_summary.csv",risk),
        ("06_residual_sampling_diagnostics.csv",stats),
        ("07_residual_component_correlation.csv",cor),
        ("08_reverse_stress_test.csv",reverse),
        ("09_paired_scenario_impacts.csv",paired),
        ("10_cash_sensitivity_analysis.csv",sens),
        ("11_holdout_interval_diagnostics.csv",coverage_rows),
        ("12_holdout_interval_coverage_summary.csv",coverage_summary),
        ("13_stress_validation_controls.csv",pd.DataFrame(CHECKS)),
        ("14_regression_stress_grid.csv",grid),
        ("15_regression_stress_coefficients.csv",coeff)]
    for name,d in tables: save_table(name,d)
    visuals(draws,risk,sens,coverage_summary)
    enhanced_visuals(risk,paired,grid,coeff)
    keys=["backtest_run","backtest_manifest_sha256","model_run","model_manifest_sha256","feature_run","feature_manifest_sha256",
          "eda_run","eda_manifest_sha256","kpi_run","kpi_manifest_sha256","position_run","position_manifest_sha256",
          "cashflow_run","cashflow_manifest_sha256","process_run","process_manifest_sha256",
          "reconciliation_run","reconciliation_manifest_sha256","historical_start","historical_end","train_end","validation_end"]
    man={k:m[k] for k in keys}
    man.update(module="12_MONTE_CARLO_LIQUIDITY_STRESS_TESTING",version="2.0.0",stress_run_id=RUN_ID,status="COMPLETE",
       reporting_currency="BRL",monetary_unit="integer cents",horizons_days=list(HORIZONS),seed=SEED,
       draws_per_scenario_horizon=N_SIM,scenario_parameters=SCENARIOS,confidence=CONFIDENCE,
       risk_grain="independent end-of-horizon consolidated group cash",residual_source="2024_VALIDATION_ONLY",
       residual_sign="actual_minus_predicted",test_use="interval_coverage_diagnostic_only",controls_passed=len(CHECKS),
       cfar_definition="max(0, deterministic scenario net flow - empirical 5th percentile net flow)",
       expected_shortfall_definition="mean of exactly worst 5 percent simulated net after FX outcomes",
       files=FILES,limitations=["Synthetic data: stress assumptions are illustrative, not probabilistic event forecasts.",
        "Empirical residual bootstrap has finite support and overlapping historical observations; no independent calibration guarantee.",
        "Scenario simulation conditional on frozen point forecast and stress parameters; zero simulated breach is not zero true risk.",
        "Gross flows clipped at zero, which can change error distribution; clipping diagnostics exported.",
        "No daily or jointly consistent nested cash path, intraperiod minimum, or first-passage risk.",
        "FX increment uses origin gross USD exposure, not hedge-adjusted net exposure or FX market forecast.",
        "Other-inflow stress is a proxy, not a distinct financing schedule; incremental CAPEX is hypothetical.",
        "AR invoice classifier is not converted to collection amount or applied to these stress scenarios.",
        "No scenario probabilities, funding action or policy recommendation; no model update using 2025 outcomes.",
        "OLS stress experiment is a deterministic accounting response, not an additional predictive model or causal estimate."])
    (OUTPUT_DIR/"stress_manifest.json").write_text(json.dumps(man,indent=2),encoding="utf-8")

# =============================================================================
# 15 - MAIN EXECUTION AND EXECUTION LOG
# =============================================================================
def main():
    global OUTPUT_DIR
    report("="*90);report("CORPORATE CASH FLOW & PREDICTIVE ANALYTICS")
    report("12 - MONTE CARLO & LIQUIDITY STRESS TESTING");report("="*90)
    d,proc,md,m=discover()
    forecast,pool,usd,exposure=load_inputs(d,proc,md,m)
    draw,points,stats,cor=simulate(forecast,pool,usd)
    risk,reverse,paired=risk_metrics(draw,points)
    sens=sensitivity(forecast,usd)
    grid,coeff=regression_stress(forecast)
    # Perform the diagnostic only after simulation outcomes are frozen in
    # memory; diagnostic rows are not inputs to any simulation or assumption.
    detail,coverage=coverage_diagnostic(d,pool,m)
    OUTPUT_DIR=ROOT/"OUTPUT"/"REPORTS"/"MONTE_CARLO_LIQUIDITY_STRESS_TESTING"/f"STRESS_{RUN_ID}"
    OUTPUT_DIR.mkdir(parents=True,exist_ok=False)
    export(m,draw,points,stats,cor,risk,reverse,paired,sens,detail,coverage,exposure,grid,coeff)
    report("\n"+"="*90);report("12 - MONTE CARLO & LIQUIDITY STRESS TESTING | COMPLETE")
    table=risk[["horizon_days","scenario","p05_closing_cash_brl_cents","p50_closing_cash_brl_cents",
        "cfar95_after_fx_brl_cents","floor_breach_probability"]].copy()
    for col in ["p05_closing_cash","p50_closing_cash","cfar95_after_fx"]:
        table[col+"_BRL_m"]=table.pop(col+"_brl_cents")/1e8
    report("\nTerminal cash risk summary (BRL millions):")
    report(table.to_string(index=False,float_format=lambda z:f"{z:.4f}"))
    report("\n2025 interval coverage diagnostic (target 0.90):")
    report(coverage[["horizon_days","test_origins","observed_coverage","nonoverlap_origins","nonoverlap_coverage"]].to_string(index=False))
    if coverage.observed_coverage.lt(.90).any():
        report("[WARN] Empirical intervals under-cover on holdout; tail probabilities are not calibrated.")
    report(f"Simulated horizons/scenarios  : {len(HORIZONS)} / {len(SCENARIOS)}")
    report(f"Total simulations             : {len(draw):,}")
    report("\nOLS stress slopes (BRL millions per percentage point):")
    report(coeff[["horizon_days","receipt_reduction_beta_brl_m_per_pp","supplier_increase_beta_brl_m_per_pp","design_r2"]].to_string(index=False))
    report("OLS design R2 is an accounting identity, not forecast accuracy.")
    report(f"Passed controls               : {len(CHECKS)}")
    report("Critical failures             : 0")
    report("Test used for simulation      : NO")
    report("Zero simulated breach does not mean zero real-world risk.")
    report(f"Output directory              : {OUTPUT_DIR}")
    report(f"Execution seconds             : {time.perf_counter()-T0:.2f}")
    report("="*90)

if __name__=="__main__":
    try:
        main()
    except Exception:
        report(traceback.format_exc())
        raise
    finally:
        folder=ROOT/"LOGS"
        if folder.is_dir():
            (folder/f"12_MONTE_CARLO_LIQUIDITY_STRESS_TESTING_{RUN_ID}.log").write_text("\n".join(LOG),encoding="utf-8")
