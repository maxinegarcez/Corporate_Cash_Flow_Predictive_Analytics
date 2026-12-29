# -*- coding: utf-8 -*-
# =============================================================================
# PROJECT     : Corporate Cash Flow & Predictive Analytics
# MODULE      : 11_MODEL_EVALUATION_BACKTESTING
# AUTHOR      : Maxine Garcez, MBA
# INSTITUTION : USP/ESALQ
# PROGRAM     : MBA Data Science & Analytics
# VERSION     : 1.0.0
# DATE        : 2026-12-29
# ENVIRONMENT : Windows | Python | Spyder
#
# OBJECTIVE
# Evaluate the four frozen Module 10 champions against independent 2025
# outcomes, compare traditional baselines, diagnose residuals and deposit
# an explicitly separate forward forecast for the stress-testing module.
#
# RULES
# - No fitting, reselection, threshold tuning, calibration or future data.
# - Rolling-origin test: actuals through t may be used as features; future
#   outcomes t+1..t+h must mature within 2025. Not a fixed-origin year forecast.
# - AR outcome = partly or fully unpaid at due +30 days, not default.
# - Baselines match Module 10 exactly; AR dummy prior comes from training.
# - Direct cash identities are maintained in BRL integer cents.
# - Overlapping windows induce dependence. A fixed non-overlap sensitivity
#   sample is additionally reported; no significance claim is made.
# - The latest 2025 origin forecast is a separate, unobserved 2026 projection.
# - Residual calibration candidates come from 2024 validation ONLY; test
#   residuals are diagnostic and not used to tune Model 10.
# - No data external to the synthetic financial project.
# =============================================================================

# =============================================================================
# 01 - LIBRARIES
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
import joblib
import sklearn
from threadpoolctl import threadpool_limits
from sklearn.metrics import (mean_absolute_error,mean_squared_error,r2_score,
    roc_auc_score,average_precision_score,precision_score,recall_score,f1_score,
    brier_score_loss,log_loss,confusion_matrix,roc_curve,precision_recall_curve)

# =============================================================================
# 02 - PARAMETERS AND EXECUTION CONTRACT
# =============================================================================
ROOT=Path(os.environ.get("CASHFLOW_PROJECT_ROOT",
    str(Path(__file__).resolve().parents[1])))
MODEL_OVERRIDE=os.environ.get("CASHFLOW_MODEL_RUN","").strip()
SHOW_PLOTS=True
HORIZONS=(7,30,91)
THREADS=1
RUN_ID=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
T0=time.perf_counter()
CHECKS,LOG,FILES=[],[],[]
OUTPUT_DIR=None
COMPONENTS=["customer_receipts","other_inflows","supplier_payments","other_outflows",
            "fx_effect","operating_cash_flow"]
NONNEGATIVE=COMPONENTS[:4]
CASH_ALGOS=["NAIVE","SEASONAL_NAIVE"]
SELECTION_METRICS=["gross_inflows","gross_outflows","net_cash_before_fx","net_cash_after_fx"]
AR_THRESHOLD=0.5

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

# =============================================================================
# 04 - EXACT MODEL AND FEATURE LINEAGE
# =============================================================================
def verify_files(folder,m,required,label):
    names=[x["file"] for x in m["files"]]
    check(len(names)==len(set(names)) and set(required)<=set(names),f"{label}: required files listed","SOURCE")
    for x in m["files"]:
        name=x["file"]
        p=folder/name
        check(Path(name).name==name and p.is_file() and sha(p)==x["sha256"],
              f"{label}: {name} checksum","SOURCE")

def discover():
    base=ROOT/"OUTPUT"/"REPORTS"/"PREDICTIVE_MODELING"
    check(base.is_dir(),"Predictive modeling directory exists","SOURCE")
    choices=sorted(base.glob("MODEL_*"),reverse=True)
    if MODEL_OVERRIDE:
        check(re.fullmatch(r"MODEL_\d{8}_\d{6}_\d{6}",MODEL_OVERRIDE) is not None,
              "Explicit model run name valid","SOURCE")
        choices=[base/MODEL_OVERRIDE]
    for d in choices:
        p=d/"model_manifest.json"
        if p.is_file():
            m=read_json(p)
            if m.get("status")=="COMPLETE": break
    else:
        raise RuntimeError("No completed Module 10 found")
    check(m["module"]=="10_PREDICTIVE_MODELING" and d.name=="MODEL_"+m["model_run_id"],
          "Model identity verified","SOURCE")
    check(m["fit_scope"]=="TRAIN_ONLY" and m["selection_scope"]=="VALIDATION_ONLY" and
          m["test_scored"] is False and m["refit_on_validation"] is False,
          "Frozen development-only model contract","SOURCE")
    check(m["sklearn_version"]==sklearn.__version__,
          f"Exact scikit-learn version ({sklearn.__version__}); no migration of serialized estimator","SOURCE")
    check(m["reporting_currency"]=="BRL" and m["monetary_unit"]=="integer cents" and
          m["horizons_days"]==list(HORIZONS) and m["cash_components"]==COMPONENTS and
          m["ar_threshold"]==AR_THRESHOLD,"Cash and AR model contracts","SOURCE")
    check([m[k] for k in ["historical_start","train_end","validation_end","historical_end"]]
          ==["2021-01-01","2023-12-31","2024-12-31","2025-12-31"],"Chronological split verified","SOURCE")
    expected={("CASH",h) for h in HORIZONS}|{("AR",30)}
    actual={(x["dataset"],x["horizon_days"]) for x in m["champions"]}
    check(actual==expected and len(m["champions"])==4,"Exactly four frozen champion contracts","SOURCE")
    required=["cash_champion_7d.joblib","cash_champion_30d.joblib","cash_champion_91d.joblib",
        "ar_collection_risk_champion.joblib","01_cash_model_metrics.csv","02_cash_validation_predictions.csv",
        "03_ar_model_metrics.csv","04_ar_validation_predictions.csv","05_model_selection_ranking.csv",
        "08_model_validation_controls.csv"]
    verify_files(d,m,required,"MODEL")
    controls=pd.read_csv(d/"08_model_validation_controls.csv")
    check(len(controls)==m["controls_passed"] and controls.status.eq("PASS").all(),
          "Module 10 validation controls approved","SOURCE")
    specs=[
     ("feature","FEATURE",ROOT/"OUTPUT"/"REPORTS"/"FEATURE_ENGINEERING","feature_manifest.json","COMPLETE","09_FEATURE_ENGINEERING"),
     ("eda","EDA",ROOT/"OUTPUT"/"REPORTS"/"EXPLORATORY_DATA_ANALYSIS","eda_manifest.json","COMPLETE","08_EXPLORATORY_DATA_ANALYSIS"),
     ("kpi","KPI",ROOT/"OUTPUT"/"REPORTS"/"FINANCIAL_KPIS","kpi_manifest.json","COMPLETE","07_FINANCIAL_KPIS"),
     ("position","POSITION",ROOT/"OUTPUT"/"REPORTS"/"DAILY_CASH_POSITION","position_manifest.json","COMPLETE","06_DAILY_CASH_POSITION"),
     ("cashflow","CASHFLOW",ROOT/"OUTPUT"/"REPORTS"/"DIRECT_CASH_FLOW","cashflow_manifest.json","COMPLETE","05_DIRECT_CASH_FLOW"),
     ("process","PROCESS",ROOT/"DATA"/"PROCESSED","manifest.json","COMPLETE","03_FINANCIAL_DATA_ENGINEERING"),
     ("reconciliation","RECON",ROOT/"OUTPUT"/"REPORTS"/"BANK_RECONCILIATION","reconciliation_manifest.json","PASSED","04_BANK_RECONCILIATION")]
    folders={}
    for key,prefix,root,filename,status,module in specs:
        name=m[key+"_run"]
        check(re.fullmatch(prefix+r"_\d{8}_\d{6}_\d{6}",name) is not None,f"{key}: safe run name","SOURCE")
        folder=root/name
        q=folder/filename
        check(q.is_file() and sha(q)==m[key+"_manifest_sha256"],f"{key}: exact manifest lineage","SOURCE")
        z=read_json(q)
        check(z["module"]==module and z["status"]==status and z["reporting_currency"]=="BRL",
              f"{key}: approved source status","SOURCE")
        folders[key]=(folder,z)
    f,fm=folders["feature"]
    verify_files(f,fm,["01_cash_daily_features.csv","02_cash_forward_targets.csv","03_ar_invoice_features.csv",
        "04_ar_invoice_targets.csv","05_feature_dictionary.csv","08_latest_cash_inference_features.csv"],"FEATURE")
    k,km=folders["kpi"]
    verify_files(k,km,["01_daily_financial_foundation.csv"],"KPI")
    # Joblib must only load trusted local artifacts after checksum verification.
    payloads={}
    for x in m["champions"]:
        name=x["artifact"]
        expected_file=f"cash_champion_{x['horizon_days']}d.joblib" if x["dataset"]=="CASH" else "ar_collection_risk_champion.joblib"
        check(name==expected_file and name in required,f"{name}: known artifact name","SOURCE")
        payload=joblib.load(d/name)
        check(payload["algorithm"]==x["algorithm"] and payload["feature_run"]==m["feature_run"] and
              payload["train_end"]==m["train_end"] and payload["sklearn_version"]==m["sklearn_version"],
              f"{name}: frozen metadata","SOURCE")
        if x["dataset"]=="CASH":
            check(payload["feature_columns"]==fm["cash_feature_columns"] and payload["horizon_days"]==x["horizon_days"],
                  f"{name}: exact feature contract","SOURCE")
            payloads[x["horizon_days"]]=payload
        else:
            check(payload["feature_columns"]==fm["ar_feature_columns"] and payload["threshold"]==AR_THRESHOLD and
                  payload["label"]=="unpaid_at_due_plus_30","AR label and predictors","SOURCE")
            payloads["AR"]=payload
    m["model_run"]=d.name
    m["model_manifest_sha256"]=sha(p)
    return d,f,fm,k,m,payloads

# =============================================================================
# 05 - HOLDOUT JOIN AND POINT-IN-TIME CALENDAR
# =============================================================================
def read_csv(path,dates=()):
    d=pd.read_csv(path,low_memory=False)
    for c in dates: d[c]=pd.to_datetime(d[c],format="%Y-%m-%d",errors="raise")
    return d

def load_data(f,fm,k,m):
    daily=read_csv(f/"01_cash_daily_features.csv",["origin_date"]).sort_values("origin_date").reset_index(drop=True)
    targets=read_csv(f/"02_cash_forward_targets.csv",["origin_date","target_start","target_end"])
    af=read_csv(f/"03_ar_invoice_features.csv",["issue_date"])
    ay=read_csv(f/"04_ar_invoice_targets.csv",["issue_date","target_horizon_date"])
    cf,ac=fm["cash_feature_columns"],fm["ar_feature_columns"]
    dic=pd.read_csv(f/"05_feature_dictionary.csv")
    check(set(cf)==set(dic.loc[dic.dataset.eq("cash_daily"),"feature"]) and
          set(ac)==set(dic.loc[dic.dataset.eq("ar_invoice"),"feature"]) and
          not any(c.startswith("target_") for c in cf+ac),"Audited predictor allowlists","DATA")
    check(pd.DatetimeIndex(daily.origin_date).equals(pd.date_range(m["historical_start"],m["historical_end"])),
          "Full daily history; one unique origin per date","DATA")
    check(not targets.duplicated(["origin_date","horizon_days"]).any() and af.invoice_id.is_unique and ay.invoice_id.is_unique,
          "Cash and AR keys unique","DATA")
    for x,date in [(daily,"origin_date"),(targets,"origin_date"),(af,"issue_date"),(ay,"issue_date")]:
        s=np.select([x[date]<=pd.Timestamp(m["train_end"]),x[date]<=pd.Timestamp(m["validation_end"])],
                    ["TRAIN","VALIDATION"],default="TEST")
        check(np.array_equal(s,x.split.to_numpy()) and x[date].between(pd.Timestamp(m["historical_start"]),pd.Timestamp(m["historical_end"])).all(),
              f"{date}: exact date partitions","DATA")
    # Only validation is replayed for integrity; only TEST is used for the
    # final assessment. Ineligible targets never enter evaluation.
    t=targets[targets.split.isin(["VALIDATION","TEST"]) & targets.eligible_for_supervised_learning.eq(True)]
    ar=ay[ay.split.isin(["VALIDATION","TEST"]) & ay.eligible_for_supervised_learning.eq(True)]
    cash=t.merge(daily,on=["origin_date","split"],validate="many_to_one",suffixes=("","_feature"))
    a=ar.merge(af,on=["invoice_id","issue_date","split"],validate="one_to_one")
    check(len(cash)==len(t) and len(a)==len(ar),"All eligible evaluation rows joined","DATA")
    for d,col in [(cash,"target_end"),(a,"target_horizon_date")]:
        cap=pd.to_datetime(d.split.map({"VALIDATION":m["validation_end"],"TEST":m["historical_end"]}))
        check(d[col].le(cap).all(),f"{col}: all evaluations mature within partition","DATA")
    check((cash.target_end==cash.origin_date+pd.to_timedelta(cash.horizon_days,unit="D")).all() and
          (cash.target_start==cash.origin_date+pd.Timedelta(days=1)).all(),"Forward cash interval valid","DATA")
    check(a.target_unpaid_at_due_plus_30.isin([0,1]).all(),"Observable binary AR labels","DATA")
    for name in ["customer_receipts","supplier_payments","fx_effect","operating_cash_flow"]:
        cash["y_"+name]=cash["target_"+name+"_brl_cents"]/100.0
    cash["y_other_inflows"]=(cash.target_gross_inflows_brl_cents-cash.target_customer_receipts_brl_cents)/100.0
    cash["y_other_outflows"]=(cash.target_gross_outflows_brl_cents-cash.target_supplier_payments_brl_cents)/100.0
    check(cash[["y_"+c for c in NONNEGATIVE]].ge(0).all().all() and
          cash[["y_"+c for c in COMPONENTS]].notna().all().all(),"Complete nonnegative gross actuals","DATA")
    for col in cf:
        if not pd.api.types.is_numeric_dtype(cash[col]): raise ValueError(f"Non-numeric cash feature {col}")
    # Use the Module 06 illustrative floor at the origin date, rather than
    # the realized future floor. This is a fixed benchmark, not future policy.
    kpi=read_csv(k/"01_daily_financial_foundation.csv",["date"])
    kpi=kpi[kpi.scope_type.eq("CONSOLIDATED")].set_index("date")
    check(kpi.index.is_unique and kpi.cash_brl_cents.reindex(daily.origin_date).to_numpy().tolist()==daily.cash_asof.tolist(),
          "Independent KPI cash reconciliation","DATA")
    floor=kpi.minimum_cash_floor_brl_cents
    check(floor.reindex(cash.origin_date).notna().all() and floor.dropna().ge(0).all(),"Observed origin floor available","DATA")
    cash["origin_floor_brl_cents"]=cash.origin_date.map(floor).astype("int64")
    latest=read_csv(f/"08_latest_cash_inference_features.csv",["origin_date"])
    check(len(latest)==1 and latest.origin_date.iloc[0]==pd.Timestamp(m["historical_end"]) and
          latest[cf].reset_index(drop=True).equals(daily.tail(1)[cf].reset_index(drop=True)),
          "Latest inference features correspond to final historical origin","DATA")
    latest["origin_floor_brl_cents"]=latest.origin_date.map(floor).astype("int64")
    return daily,cash.sort_values(["horizon_days","origin_date"]),a.sort_values("issue_date"),latest

# =============================================================================
# 06 - FROZEN PREDICTION AND BASELINE RULES
# =============================================================================
def baseline_features(f):
    d=f.set_index("origin_date")
    x=pd.DataFrame(index=d.index)
    for name,source in [("customer_receipts","customer_receipts_asof"),
                        ("supplier_payments","supplier_payments_asof"),
                        ("fx_effect","fx_effect_asof"),
                        ("operating_cash_flow","operating_cash_flow_asof")]:
        x[name]=d[source]/100.0
    x["other_inflows"]=(d.inflows_asof-d.customer_receipts_asof)/100.0
    x["other_outflows"]=(d.outflows_asof-d.supplier_payments_asof)/100.0
    return x[COMPONENTS]

def baselines(history,h):
    naive=history.rolling(h,min_periods=h).sum()
    q,r=divmod(h,7)
    weekly=history.rolling(7,min_periods=7).sum()*q
    if r:
        # First r days of last 7 calendar days, not the last r days.
        weekly=weekly+sum((history.shift(6-j) for j in range(r)))
    return {"NAIVE":naive,"SEASONAL_NAIVE":weekly}

def predict_cash(payload,d,bench):
    name=payload["algorithm"]
    if name in CASH_ALGOS[:2]:
        pred=bench[name].loc[d.origin_date,COMPONENTS].to_numpy(float)
    else:
        pred=np.column_stack([v["pipeline"].predict(d[payload["feature_columns"]])*v["target_scale"]+v["target_mean"]
                              for v in (payload["models"][c] for c in COMPONENTS)])
    if not np.isfinite(pred).all():
        raise RuntimeError("Nonfinite cash prediction")
    pred[:,:4]=np.maximum(pred[:,:4],0)
    # Currency is reconciled in integer cents after rounding components.
    cents=np.rint(pred*100).astype(np.int64)
    return cents

def cash_values(d,component_cents):
    v=pd.DataFrame(component_cents,columns=COMPONENTS,index=d.index)
    v["gross_inflows"]=v.customer_receipts+v.other_inflows
    v["gross_outflows"]=v.supplier_payments+v.other_outflows
    v["net_cash_before_fx"]=v.gross_inflows-v.gross_outflows
    v["net_cash_after_fx"]=v.net_cash_before_fx+v.fx_effect
    v["closing_cash"]=d.cash_asof.astype(np.int64).to_numpy()+v.net_cash_after_fx
    return v

def actual_cash(d):
    return cash_values(d,np.rint(d[["y_"+n for n in COMPONENTS]].to_numpy(float)*100).astype(np.int64))

def cash_scores(d,p,algorithm,h,phase,fold):
    a=actual_cash(d)
    rows=[]
    for col in a:
        y=a[col].to_numpy(float)/100.0
        yp=p[col].to_numpy(float)/100.0
        e=yp-y
        denom=np.abs(y).sum()
        rows.append(dict(horizon_days=h,algorithm=algorithm,phase=phase,fold=fold,target=col,
            rows=len(y),mae_brl=mean_absolute_error(y,yp),rmse_brl=np.sqrt(mean_squared_error(y,yp)),
            wape_pct=100*np.abs(e).sum()/denom if denom>0 else np.nan,
            r2=r2_score(y,yp) if np.var(y)>0 else np.nan,bias_brl=e.mean()))
    return rows

def cash_prediction_table(d,p,algorithm,h):
    a=actual_cash(d)
    q=pd.DataFrame({"origin_date":d.origin_date,"target_end":d.target_end,
                    "horizon_days":h,"algorithm":algorithm})
    for col in a:
        q["actual_"+col+"_brl_cents"]=a[col]
        q["predicted_"+col+"_brl_cents"]=p[col]
    return q.reset_index(drop=True)

def ar_scores(d,p,algorithm,phase,fold):
    y=d.target_unpaid_at_due_plus_30.to_numpy(int)
    label=(p>=AR_THRESHOLD).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,label,labels=[0,1]).ravel()
    return dict(algorithm=algorithm,phase=phase,fold=fold,rows=len(y),event_rate=y.mean(),
        roc_auc=roc_auc_score(y,p),pr_auc_average_precision=average_precision_score(y,p),
        precision=precision_score(y,label,zero_division=0),recall=recall_score(y,label,zero_division=0),
        f1=f1_score(y,label,zero_division=0),brier=brier_score_loss(y,p),
        log_loss=log_loss(y,p,labels=[0,1]),threshold=AR_THRESHOLD,tn=tn,fp=fp,fn=fn,tp=tp)

# =============================================================================
# 07 - ROLLING-ORIGIN CASH BACKTEST AND VALIDATION REPLAY
# =============================================================================
def compare_validation(replay,saved,h,algorithm):
    expected=saved[(saved.horizon_days==h)&(saved.algorithm==algorithm)].sort_values("origin_date")
    replay=replay.sort_values("origin_date")
    cols=[c for c in expected if c.endswith("_brl_cents")]
    check(len(expected)==len(replay) and np.array_equal(expected.origin_date.to_numpy(),replay.origin_date.to_numpy()) and
          np.max(np.abs(expected[cols].to_numpy(dtype="int64")-replay[cols].to_numpy(dtype="int64")))==0,
          f"{h}d: frozen 2024 predictions exactly reproduced","REPLAY")

def residuals(table,split):
    # Signed innovation = ACTUAL - PREDICTED; preserve the full same-origin
    # vector for joint sampling instead of sampling components independently.
    q=table[["origin_date","target_end","horizon_days","algorithm"]].copy()
    q["source_split"]=split
    for c in COMPONENTS+["gross_inflows","gross_outflows","net_cash_before_fx","net_cash_after_fx","closing_cash"]:
        q["residual_"+c+"_brl_cents"]=table["actual_"+c+"_brl_cents"]-table["predicted_"+c+"_brl_cents"]
    return q

def cash_backtest(daily,cash,latest,payloads,model_dir,m):
    history=baseline_features(daily)
    saved=read_csv(model_dir/"02_cash_validation_predictions.csv",["origin_date","target_end"])
    preds,metrics,nonoverlap,period_metrics,validation_errors,test_errors,forwards,floors=[],[],[],[],[],[],[],[]
    summaries=[]
    for h in HORIZONS:
        d=cash[cash.horizon_days.eq(h)]
        val=d[d.split.eq("VALIDATION")]
        test=d[d.split.eq("TEST")]
        model=payloads[h]
        algorithm=model["algorithm"]
        bench=baselines(history,h)
        for key in ["gross_inflows","gross_outflows","net_cash_before_fx","net_cash_after_fx","closing_cash"]:
            check(np.array_equal(actual_cash(d)[key].to_numpy(),d["target_"+key+"_brl_cents"].to_numpy()),
                  f"{h}d: {key} actual identity","CASH")
        expected=365-h
        check(len(test)==expected and test.origin_date.min()==pd.Timestamp("2025-01-01") and
              test.target_end.max()==pd.Timestamp(m["historical_end"]),f"{h}d: complete eligible test origins ({expected})","CASH")
        vp=cash_values(val,predict_cash(model,val,bench))
        replay=cash_prediction_table(val,vp,algorithm,h)
        compare_validation(replay,saved,h,algorithm)
        validation_errors.append(residuals(replay,"VALIDATION"))
        # Fixed first eligible origin then every h days: no overlapping target
        # windows. This sample is small at 91 days and is descriptive only.
        keep=test.iloc[::h]
        check(len(keep)>1 and (keep.origin_date.iloc[1:].to_numpy()>=keep.target_end.iloc[:-1].to_numpy()).all(),
              f"{h}d: disjoint target window sensitivity ({len(keep)} rows)","CASH")
        alternatives=[("CHAMPION",model),("NAIVE",{"algorithm":"NAIVE"}),
                      ("SEASONAL_NAIVE",{"algorithm":"SEASONAL_NAIVE"})]
        for role,payload in alternatives:
            p=cash_values(test,predict_cash(payload,test,bench))
            name=payload["algorithm"]
            q=cash_prediction_table(test,p,name,h)
            q["model_role"]=role
            q["origin_cash_brl_cents"]=test.cash_asof.to_numpy(dtype="int64")
            q["origin_floor_brl_cents"]=test.origin_floor_brl_cents.to_numpy(dtype="int64")
            preds.append(q)
            for row in cash_scores(test,p,name,h,"TEST","2025"):
                row["model_role"]=role
                metrics.append(row)
            pp=p.loc[keep.index]
            for row in cash_scores(keep,pp,name,h,"TEST_NONOVERLAP","2025"):
                row["model_role"]=role
                nonoverlap.append(row)
            for quarter,g in test.groupby(test.origin_date.dt.to_period("Q")):
                for row in cash_scores(g,p.loc[g.index],name,h,"TEST_QUARTERLY",str(quarter)):
                    row["model_role"]=role
                    period_metrics.append(row)
            actual_breach=q.actual_closing_cash_brl_cents<q.origin_floor_brl_cents
            pred_breach=q.predicted_closing_cash_brl_cents<q.origin_floor_brl_cents
            tn,fp,fn,tp=confusion_matrix(actual_breach,pred_breach,labels=[False,True]).ravel()
            floors.append(dict(horizon_days=h,model_role=role,algorithm=name,rows=len(q),
                actual_breaches=int(actual_breach.sum()),predicted_breaches=int(pred_breach.sum()),
                tn=tn,fp=fp,fn=fn,tp=tp,breach_recall=tp/(tp+fn) if tp+fn else np.nan))
            check(p[NONNEGATIVE].ge(0).all().all() and p.net_cash_before_fx.eq(p.gross_inflows-p.gross_outflows).all()
                  and p.closing_cash.eq(test.cash_asof.astype(np.int64)+p.net_cash_after_fx).all(),
                  f"{h}d {role}: nonnegative gross and cash bridge","CASH")
            if role=="CHAMPION":
                test_errors.append(residuals(q,"TEST"))
        # Selection is NOT repeated. The ratio merely reports 2025 outcome.
        mt=pd.DataFrame(metrics)
        mt=mt[(mt.horizon_days==h)&mt.target.isin(SELECTION_METRICS)]
        v=mt.pivot(index="model_role",columns="target",values="mae_brl")[SELECTION_METRICS]
        ratio=float(v.loc["CHAMPION"].div(v.loc["NAIVE"].clip(lower=1.0)).mean())
        for role in ["CHAMPION","NAIVE","SEASONAL_NAIVE"]:
            rr=float(v.loc[role].div(v.loc["NAIVE"].clip(lower=1.0)).mean())
            summaries.append(dict(horizon_days=h,model_role=role,algorithm=algorithm if role=="CHAMPION" else role,
                test_origins=len(test),nonoverlap_origins=len(keep),mean_relative_mae=rr,
                reduction_vs_naive_pct=100*(1-rr)))
        report(f"[RESULT] {h}d {algorithm}: 2025 relative MAE {ratio:.4f}")
        # Separate unobserved horizon forecast as of last EOD, not a test row.
        p=cash_values(latest,predict_cash(model,latest,bench)).iloc[0]
        future=dict(origin_date=latest.origin_date.iloc[0],horizon_days=h,
            target_start=latest.origin_date.iloc[0]+pd.Timedelta(days=1),
            target_end=latest.origin_date.iloc[0]+pd.Timedelta(days=h),
            algorithm=algorithm,forecast_status="UNOBSERVED_FORWARD",
            origin_cash_brl_cents=int(latest.cash_asof.iloc[0]),
            origin_floor_brl_cents=int(latest.origin_floor_brl_cents.iloc[0]))
        future.update({"predicted_"+k+"_brl_cents":int(v) for k,v in p.items()})
        forwards.append(future)
    return tuple(pd.DataFrame(x) if x and isinstance(x[0],dict) else pd.concat(x,ignore_index=True)
                 for x in [preds,metrics,nonoverlap,period_metrics,validation_errors,test_errors,forwards,floors,summaries])

# =============================================================================
# 08 - ACCOUNTS RECEIVABLE: FROZEN RISK MODEL AND TRAINING PRIOR
# =============================================================================
def ar_backtest(a,payload,model_dir,m):
    val=a[a.split.eq("VALIDATION")]
    test=a[a.split.eq("TEST")]
    name=payload["algorithm"]
    cols=payload["feature_columns"]
    pipe=payload["pipeline"]
    old=read_csv(model_dir/"04_ar_validation_predictions.csv",["issue_date","target_horizon_date"])
    previous=old[old.algorithm.eq(name)].set_index("invoice_id").loc[val.invoice_id]
    vp=pipe.predict_proba(val[cols])[:,1]
    check(np.allclose(vp,previous.probability_unpaid_at_due_plus_30.to_numpy(),rtol=0,atol=1e-12),
          "AR 2024 frozen probabilities reproduced","REPLAY")
    dummy=old.loc[old.algorithm.eq("DUMMY"),"probability_unpaid_at_due_plus_30"]
    check(len(dummy)==len(val) and dummy.nunique()==1 and 0<dummy.iloc[0]<1,
          "AR prior copied from original TRAIN-only dummy predictions","AR")
    check(test.target_unpaid_at_due_plus_30.nunique()==2,"2025 test contains both outcomes","AR")
    prob=pipe.predict_proba(test[cols])[:,1]
    check(np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all(),"Frozen AR probability range","AR")
    predictions,metrics,calibration,segments=[],[],[],[]
    for role,algorithm,p in [("CHAMPION",name,prob),("TRAIN_PRIOR","DUMMY",np.full(len(test),dummy.iloc[0]))]:
        x=test[["invoice_id","issue_date","target_horizon_date","company_id","business_unit_id","invoice_currency",
                "risk_band_at_issue","target_unpaid_at_due_plus_30","target_unpaid_local_cents"]].copy()
        x["algorithm"]=algorithm
        x["model_role"]=role
        x["probability_unpaid_at_due_plus_30"]=p
        x["predicted_class"]=(p>=AR_THRESHOLD).astype(int)
        predictions.append(x)
        row=ar_scores(test,p,algorithm,"TEST","2025")
        row["model_role"]=role
        metrics.append(row)
        # Fixed equal-width bins; no calibration estimator is trained.
        x["probability_bin"]=np.minimum(np.floor(p*10).astype(int),9)
        for b,g in x.groupby("probability_bin"):
            calibration.append(dict(model_role=role,algorithm=algorithm,bin_lower=b/10,bin_upper=(b+1)/10,
                rows=len(g),mean_probability=g.probability_unpaid_at_due_plus_30.mean(),
                observed_event_rate=g.target_unpaid_at_due_plus_30.mean()))
        for field in ["risk_band_at_issue","invoice_currency","company_id"]:
            for group,g in x.groupby(field):
                y=g.target_unpaid_at_due_plus_30.to_numpy(int)
                s=g.probability_unpaid_at_due_plus_30.to_numpy(float)
                segments.append(dict(model_role=role,algorithm=algorithm,segment=field,segment_value=group,
                    rows=len(g),event_rate=y.mean(),mean_probability=s.mean(),brier=brier_score_loss(y,s),
                    roc_auc=roc_auc_score(y,s) if len(np.unique(y))==2 else np.nan,
                    pr_auc_average_precision=average_precision_score(y,s) if len(np.unique(y))==2 else np.nan))
    return pd.concat(predictions,ignore_index=True),pd.DataFrame(metrics),pd.DataFrame(calibration),pd.DataFrame(segments)

# =============================================================================
# 09 - GENERALIZATION AND RESIDUAL DIAGNOSTICS
# =============================================================================
def comparison(summary,ar_metrics,model_dir):
    ranking=pd.read_csv(model_dir/"05_model_selection_ranking.csv")
    val=ranking[(ranking.dataset=="CASH")&ranking.champion.eq(True)][["horizon_days","validation_score"]]
    cmp=summary[summary.model_role.eq("CHAMPION")].merge(val,on="horizon_days",validate="one_to_one")
    cmp=cmp.rename(columns={"validation_score":"validation_relative_mae","mean_relative_mae":"test_relative_mae"})
    cmp["change_relative_mae"]=cmp.test_relative_mae-cmp.validation_relative_mae
    cmp["test_beats_naive"]=cmp.test_relative_mae<1
    am=pd.read_csv(model_dir/"03_ar_model_metrics.csv")
    row=ar_metrics[ar_metrics.model_role.eq("CHAMPION")].iloc[0]
    previous=am[(am.phase=="VALIDATION")&(am.algorithm==row.algorithm)].iloc[0]
    ar=pd.DataFrame([dict(metric=c,validation=previous[c],test=row[c],change=row[c]-previous[c])
                     for c in ["roc_auc","pr_auc_average_precision","brier","f1","precision","recall"]])
    return cmp,ar

def diagnose_residuals(v,t):
    rows=[]
    for (split,h),g in pd.concat([v,t],ignore_index=True).groupby(["source_split","horizon_days"]):
        g=g.sort_values("origin_date")
        for col in [c for c in g if c.startswith("residual_")]:
            x=g[col].astype(float)/100
            rows.append(dict(source_split=split,horizon_days=h,residual=col,rows=len(x),
              mean_brl=x.mean(),std_brl=x.std(ddof=1),p05_brl=x.quantile(.05),median_brl=x.median(),
              p95_brl=x.quantile(.95),lag1_autocorrelation=x.autocorr(lag=1) if x.std()>0 else np.nan,
              lag_horizon_autocorrelation=x.autocorr(lag=h) if len(x)>h+2 and x.std()>0 else np.nan))
    return pd.DataFrame(rows)

# =============================================================================
# 10 - VISUAL ANALYTICS
# =============================================================================
def save_fig(fig,name):
    p=OUTPUT_DIR/name
    fig.savefig(p,dpi=160,bbox_inches="tight",facecolor=fig.get_facecolor())
    FILES.append(dict(file=name,type="VISUAL",sha256=sha(p)))
    if SHOW_PLOTS: plt.show()
    plt.close(fig)

def visuals(cp,summary,ar,cal,ar_metrics,errors):
    plt.style.use("dark_background")
    fig,axs=plt.subplots(2,2,figsize=(14,9),layout="constrained")
    for h,ax in zip(HORIZONS,axs.flat[:3]):
        d=cp[(cp.horizon_days==h)&cp.model_role.eq("CHAMPION")]
        ax.plot(d.origin_date,d.actual_net_cash_before_fx_brl_cents/1e8,label="Actual",color="#38bdf8")
        ax.plot(d.origin_date,d.predicted_net_cash_before_fx_brl_cents/1e8,label=d.algorithm.iloc[0],color="#a78bfa")
        ax.axhline(0,color="#64748b",lw=.7)
        ax.set(title=f"{h}-day net cash before FX",ylabel="BRL millions",xlabel="2025 origin")
        ax.legend(fontsize=8);ax.tick_params(axis="x",rotation=25)
    p=summary.pivot(index="horizon_days",columns="model_role",values="mean_relative_mae")
    p[["CHAMPION","NAIVE","SEASONAL_NAIVE"]].plot.bar(ax=axs.flat[3],color=["#a78bfa","#64748b","#22d3ee"],rot=0)
    axs.flat[3].set(title="Holdout relative MAE | lower is better",xlabel="Horizon days",ylabel="MAE / naive")
    fig.suptitle("Cash Forecast | Independent 2025 holdout")
    save_fig(fig,"cash_holdout_backtesting.png")
    fig,axs=plt.subplots(1,3,figsize=(15,4.8),layout="constrained")
    for role,color in [("CHAMPION","#38bdf8"),("TRAIN_PRIOR","#a78bfa")]:
        d=ar[ar.model_role.eq(role)]
        y=d.target_unpaid_at_due_plus_30
        prob=d.probability_unpaid_at_due_plus_30
        row=ar_metrics[ar_metrics.model_role.eq(role)].iloc[0]
        fpr,tpr,_=roc_curve(y,prob)
        pr,rec,_=precision_recall_curve(y,prob)
        axs[0].plot(fpr,tpr,label=f"{role}: {row.roc_auc:.3f}",color=color)
        axs[1].step(rec,pr,where="post",label=f"{role}: {row.pr_auc_average_precision:.3f}",color=color)
        g=cal[cal.model_role.eq(role)]
        axs[2].plot(g.mean_probability,g.observed_event_rate,"o-",color=color,label=role)
    axs[0].plot([0,1],[0,1],"--",color="#64748b");axs[2].plot([0,1],[0,1],"--",color="#64748b")
    axs[0].set(title="ROC",xlabel="False positive rate",ylabel="True positive rate")
    axs[1].set(title="Precision-recall",xlabel="Recall",ylabel="Precision")
    axs[2].set(title="Reliability | descriptive",xlabel="Mean probability",ylabel="Observed event rate",xlim=(0,1),ylim=(0,1))
    for ax in axs: ax.legend(fontsize=8)
    fig.suptitle("Accounts Receivable | Independent 2025 holdout")
    save_fig(fig,"ar_holdout_evaluation.png")
    fig,axs=plt.subplots(1,3,figsize=(14,4.5),layout="constrained")
    for h,ax in zip(HORIZONS,axs):
        d=errors[errors.horizon_days.eq(h)]
        ax.hist(d.residual_net_cash_after_fx_brl_cents/1e8,bins=24,color="#22d3ee",alpha=.8)
        ax.axvline(0,color="white",ls="--",lw=1)
        ax.set(title=f"{h}-day errors",xlabel="Actual – predicted (BRL millions)",ylabel="Origins")
    fig.suptitle("Test residuals | Diagnostic only, overlapping observations")
    save_fig(fig,"cash_test_residuals.png")

# =============================================================================
# 11 - EXPORT TEST RESULTS, SEPARATE RESIDUAL POOLS AND FORWARD FORECAST
# =============================================================================
def export(m,cp,cm,nm,qm,vr,tr,fw,fl,summary,ar,am,cal,seg,cmp,acmp,diag):
    check(cp.origin_date.dt.year.eq(2025).all() and ar.issue_date.dt.year.eq(2025).all(),
          "Every test prediction belongs to 2025","FINAL")
    check(vr.source_split.eq("VALIDATION").all() and vr.target_end.dt.year.eq(2024).all() and
          tr.source_split.eq("TEST").all() and tr.target_end.dt.year.eq(2025).all(),
          "Validation residual candidates physically separate from test diagnostics","FINAL")
    check(len(fw)==3 and fw.target_start.gt(pd.Timestamp(m["historical_end"])).all() and
          not any(c.startswith("actual_") for c in fw),"Forward forecast unobserved; no actual columns","FINAL")
    tables=[
     ("01_cash_test_predictions.csv",cp),("02_cash_test_metrics.csv",cm),
     ("03_cash_nonoverlap_metrics.csv",nm),("04_cash_quarterly_metrics.csv",qm),
     ("05_cash_validation_residual_pool.csv",vr),("06_cash_test_residual_diagnostics.csv",tr),
     ("07_cash_forward_forecast.csv",fw),("08_liquidity_floor_backtest.csv",fl),
     ("09_cash_baseline_comparison.csv",summary),("10_ar_test_predictions.csv",ar),
     ("11_ar_test_metrics.csv",am),("12_ar_calibration_bins.csv",cal),
     ("13_ar_risk_segment_metrics.csv",seg),("14_cash_generalization_comparison.csv",cmp),
     ("15_ar_generalization_comparison.csv",acmp),("16_residual_statistics.csv",diag),
     ("17_backtest_validation_controls.csv",pd.DataFrame(CHECKS))]
    for name,d in tables: save_table(name,d)
    visuals(cp,summary,ar,cal,am,tr)
    inherit=["model_run","model_manifest_sha256","feature_run","feature_manifest_sha256","eda_run","eda_manifest_sha256",
        "kpi_run","kpi_manifest_sha256","position_run","position_manifest_sha256","cashflow_run","cashflow_manifest_sha256",
        "process_run","process_manifest_sha256","reconciliation_run","reconciliation_manifest_sha256",
        "historical_start","historical_end","train_end","validation_end"]
    man={k:m[k] for k in inherit}
    man.update(module="11_MODEL_EVALUATION_BACKTESTING",version="1.0.0",backtest_run_id=RUN_ID,status="COMPLETE",
       reporting_currency="BRL",monetary_unit="integer cents",horizons_days=list(HORIZONS),
       sklearn_version=sklearn.__version__,test_scored=True,refit=False,reselection=False,
       ar_threshold=AR_THRESHOLD,controls_passed=len(CHECKS),champions=m["champions"],
       calibration_candidate_file="05_cash_validation_residual_pool.csv",
       forward_forecast_file="07_cash_forward_forecast.csv",
       residual_sign="actual_minus_predicted",cash_components=COMPONENTS,files=FILES,
       limitations=["Synthetic data; no claims of real-world validity.",
        "Rolling origin with observed cash at each origin, not a one-year static forecast.",
        "Horizons overlap; non-overlap sensitivity has few observations.",
        "2024 residuals are from validation used in model selection, not pristine independent calibration.",
        "2025 residuals diagnostic only; no parameter or model update.",
        "Forward forecast is separately modeled per horizon, not a daily or nested cash schedule.",
        "Liquidity benchmark is fixed illustrative floor at origin; not future daily liquidity.",
        "AR threshold fixed at 0.5; no calibration or optimization, delay outcome is not default."])
    (OUTPUT_DIR/"backtest_manifest.json").write_text(json.dumps(man,indent=2),encoding="utf-8")

# =============================================================================
# 12 - MAIN EXECUTION
# =============================================================================
def main():
    global OUTPUT_DIR
    report("="*90);report("CORPORATE CASH FLOW & PREDICTIVE ANALYTICS")
    report("11 - MODEL EVALUATION & BACKTESTING | Frozen 2025 holdout");report("="*90)
    md,fd,fm,k,m,payloads=discover()
    daily,cash,a,latest=load_data(fd,fm,k,m)
    OUTPUT_DIR=ROOT/"OUTPUT"/"REPORTS"/"MODEL_EVALUATION_BACKTESTING"/f"BACKTEST_{RUN_ID}"
    OUTPUT_DIR.mkdir(parents=True,exist_ok=False)
    with threadpool_limits(limits=THREADS):
        cp,cm,nm,qm,vr,tr,fw,fl,summary=cash_backtest(daily,cash,latest,payloads,md,m)
        ar,am,cal,seg=ar_backtest(a,payloads["AR"],md,m)
    cmp,acmp=comparison(summary,am,md)
    diag=diagnose_residuals(vr,tr)
    export(m,cp,cm,nm,qm,vr,tr,fw,fl,summary,ar,am,cal,seg,cmp,acmp,diag)
    report("\n"+"="*90);report("11 - MODEL EVALUATION & BACKTESTING | COMPLETE")
    report("\nCash holdout comparison:")
    report(cmp[["horizon_days","algorithm","test_origins","validation_relative_mae",
                "test_relative_mae","reduction_vs_naive_pct","test_beats_naive"]].to_string(index=False))
    report("\nAR test performance:")
    report(am[["algorithm","model_role","rows","roc_auc","pr_auc_average_precision","brier","f1"]].to_string(index=False))
    report("\nUnobserved forward cash projections (BRL):")
    view=fw[["horizon_days","target_end","algorithm"]].copy()
    view["closing_cash_brl"]=fw.predicted_closing_cash_brl_cents/100
    report(view.to_string(index=False))
    report(f"Passed controls             : {len(CHECKS)}")
    report("Critical failures           : 0")
    report("Models refitted/reselected  : NO")
    report(f"Output directory            : {OUTPUT_DIR}")
    report(f"Execution seconds           : {time.perf_counter()-T0:.2f}")
    report("="*90)

if __name__=="__main__":
    try:
        main()
    except Exception:
        report(traceback.format_exc())
        raise
    finally:
        log_path=ROOT/"LOGS"
        if log_path.is_dir():
            (log_path/f"11_MODEL_EVALUATION_BACKTESTING_{RUN_ID}.log").write_text("\n".join(LOG),encoding="utf-8")
