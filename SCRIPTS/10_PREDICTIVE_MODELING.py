# -*- coding: utf-8 -*-
# =============================================================================
# PROJECT     : Corporate Cash Flow & Predictive Analytics
# MODULE      : 10_PREDICTIVE_MODELING
# AUTHOR      : Maxine Garcez, MBA
# INSTITUTION : USP/ESALQ
# PROGRAM     : MBA Data Science & Analytics
# VERSION     : 1.0.0
# DATE        : 2026-12-29
# ENVIRONMENT : Windows | Python | Spyder
#
# OBJECTIVE
# Train competing cash forecasting and invoice collection-risk models,
# compare them to historical baselines and freeze selected TRAIN-only
# estimators for independent backtesting in Module 11.
#
# BUSINESS RULES
# - All money originates in BRL cents. Models operate in BRL units.
# - Cash forecast origins are end-of-day; horizons are next 7/30/91 days.
# - Direct-method gross flows must reconcile: net = inflow - outflow;
#   closing cash = origin closing cash + net before FX + FX effect.
# - Cash components are modeled separately and then reconciled algebraically.
# - FX is synthetic; no external or macroeconomic series.
# - AR label means still unpaid (even partially) on due date +30 days;
#   it is a collection-delay probability, NOT a credit default probability.
# - Training 2021-2023, validation 2024, holdout 2025 reserved for Module 11.
# - Expanding chronological CV within TRAIN, purged using target maturity.
# - All imputation, scaling, encoding, feature ranking and fitting are local
#   to the relevant training fold. Validation selects only; no refit on it.
# - Test rows are excluded before fitting or computing performance metrics.
# - No financial decision or automatic treasury action based on predictions.
# =============================================================================

# =============================================================================
# 01 - IMPORTS AND REPRODUCIBILITY
# =============================================================================
from pathlib import Path
from datetime import datetime
import os
import re
import json
import hashlib
import time
import traceback
import warnings

# Keep joblib CPU discovery consistent with the single-thread contract.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
import joblib
from threadpoolctl import threadpool_limits
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Ridge, ElasticNet, LogisticRegression
from sklearn.ensemble import (RandomForestRegressor, HistGradientBoostingRegressor,
                               RandomForestClassifier, HistGradientBoostingClassifier)
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
    roc_auc_score, average_precision_score, precision_score, recall_score,
    f1_score, brier_score_loss, log_loss, confusion_matrix)
from sklearn.exceptions import ConvergenceWarning

# =============================================================================
# 02 - CONFIGURATION AND MODELLING CONTRACT
# =============================================================================
ROOT = Path(os.environ.get("CASHFLOW_PROJECT_ROOT",
    str(Path(__file__).resolve().parents[1])))
FEATURE_OVERRIDE = os.environ.get("CASHFLOW_FEATURE_RUN", "").strip()
SHOW_PLOTS = True
SEED = 20261229
# Conservative settings for the user's 8 GB Windows notebook.
THREADS = 1
TOP_K = 30
HORIZONS = (7, 30, 91)
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
T0 = time.perf_counter()
CHECKS, LOG, FILES = [], [], []
OUTPUT_DIR = None
# 4 nonnegative flow components + signed FX and OCF. OCF is an additional
# independent diagnostic forecast; no full operating/investing/financing
# schedule is inferred from these aggregates.
COMPONENTS = ["customer_receipts", "other_inflows", "supplier_payments",
              "other_outflows", "fx_effect", "operating_cash_flow"]
NONNEGATIVE = COMPONENTS[:4]
CASH_ALGOS = ["NAIVE", "SEASONAL_NAIVE", "RIDGE", "ELASTIC_NET",
              "RANDOM_FOREST", "HIST_GRADIENT_BOOSTING"]
AR_ALGOS = ["DUMMY", "LOGISTIC", "RANDOM_FOREST", "HIST_GRADIENT_BOOSTING"]
# Two expanding folds, both completely inside the 2021-2023 training period.
FOLDS = [("2022_H2", "2022-07-01", "2022-12-31"),
         ("2023_H2", "2023-07-01", "2023-12-31")]
AR_THRESHOLD = 0.5
# Four balanced selection measures; normalize by naive validation MAEs
# to avoid the largest monetary series dominating the selection score.
SELECTION_METRICS = ["gross_inflows", "gross_outflows", "net_cash_before_fx",
                     "net_cash_after_fx"]

# =============================================================================
# 03 - EXECUTION REPORTING AND FILE INTEGRITY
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

def save_artifact(name, payload):
    p=OUTPUT_DIR/name
    joblib.dump(payload,p,compress=3)
    FILES.append({"file":name,"type":"MODEL","sha256":sha(p)})
    report(f"[SAVED] {name}")

# =============================================================================
# 04 - MODULE 09 SOURCE DISCOVERY AND MANIFEST LINEAGE
# =============================================================================
def discover():
    base=ROOT/"OUTPUT"/"REPORTS"/"FEATURE_ENGINEERING"
    check(base.is_dir(),"Feature engineering directory exists","SOURCE")
    paths=sorted(base.glob("FEATURE_*"),reverse=True)
    if FEATURE_OVERRIDE:
        check(re.fullmatch(r"FEATURE_\d{8}_\d{6}_\d{6}",FEATURE_OVERRIDE) is not None,
              "Explicit feature run name valid","SOURCE")
        paths=[base/FEATURE_OVERRIDE]
    for folder in paths:
        p=folder/"feature_manifest.json"
        if p.is_file():
            m=read_json(p)
            if m.get("status")=="COMPLETE":
                break
    else:
        raise RuntimeError("No completed Module 09 run.")
    check(m["module"]=="09_FEATURE_ENGINEERING" and
          folder.name=="FEATURE_"+m["feature_run_id"],"Feature run identity","SOURCE")
    check(m["reporting_currency"]=="BRL" and m["monetary_unit"]=="integer cents" and
          m["horizons_days"]==list(HORIZONS),"Approved feature currency and horizons","SOURCE")
    check([m[k] for k in ["historical_start","train_end","validation_end","historical_end"]]
          ==["2021-01-01","2023-12-31","2024-12-31","2025-12-31"],
          "Approved chronological split contract","SOURCE")
    names=[x["file"] for x in m["files"]]
    required=["01_cash_daily_features.csv","02_cash_forward_targets.csv","03_ar_invoice_features.csv",
              "04_ar_invoice_targets.csv","05_feature_dictionary.csv","06_training_partition_summary.csv",
              "09_feature_validation_controls.csv"]
    check(len(names)==len(set(names)) and set(required).issubset(names),"Required feature files listed","SOURCE")
    for item in m["files"]:
        name=item["file"]
        q=folder/name
        check(Path(name).name==name and q.is_file() and sha(q)==item["sha256"],
              f"{name}: SHA-256 verified","SOURCE")
    specs=[
      ("eda","EDA",ROOT/"OUTPUT"/"REPORTS"/"EXPLORATORY_DATA_ANALYSIS","eda_manifest.json","COMPLETE","08_EXPLORATORY_DATA_ANALYSIS"),
      ("kpi","KPI",ROOT/"OUTPUT"/"REPORTS"/"FINANCIAL_KPIS","kpi_manifest.json","COMPLETE","07_FINANCIAL_KPIS"),
      ("position","POSITION",ROOT/"OUTPUT"/"REPORTS"/"DAILY_CASH_POSITION","position_manifest.json","COMPLETE","06_DAILY_CASH_POSITION"),
      ("cashflow","CASHFLOW",ROOT/"OUTPUT"/"REPORTS"/"DIRECT_CASH_FLOW","cashflow_manifest.json","COMPLETE","05_DIRECT_CASH_FLOW"),
      ("process","PROCESS",ROOT/"DATA"/"PROCESSED","manifest.json","COMPLETE","03_FINANCIAL_DATA_ENGINEERING"),
      ("reconciliation","RECON",ROOT/"OUTPUT"/"REPORTS"/"BANK_RECONCILIATION","reconciliation_manifest.json","PASSED","04_BANK_RECONCILIATION")]
    for key,prefix,path,filename,status,module in specs:
        run=m[key+"_run"]
        check(re.fullmatch(prefix+r"_\d{8}_\d{6}_\d{6}",run) is not None,f"{key}: run name","SOURCE")
        q=path/run/filename
        check(q.is_file() and sha(q)==m[key+"_manifest_sha256"],f"{key}: exact upstream lineage","SOURCE")
        u=read_json(q)
        check(u.get("status")==status and u.get("module")==module and u.get("reporting_currency")=="BRL",
              f"{key}: approved upstream status","SOURCE")
    audit=pd.read_csv(folder/"09_feature_validation_controls.csv")
    check(len(audit)==m["controls_passed"] and audit.status.eq("PASS").all(),"Module 09 controls approved","SOURCE")
    m["feature_run"]=folder.name
    m["feature_manifest_sha256"]=sha(folder/"feature_manifest.json")
    return folder,m

# =============================================================================
# 05 - LOAD DEVELOPMENT DATA ONLY; HOLDOUT IS NOT SCORED
# =============================================================================
def development_csv(folder,name,date_columns):
    # Parse CSV in chunks, discard TEST immediately, retain only TRAIN/VALIDATION.
    # Integrity checks hash raw files, but no holdout target becomes a model input.
    pieces=[]
    for chunk in pd.read_csv(folder/name,chunksize=4000,low_memory=False):
        part=chunk.loc[chunk.split.isin(["TRAIN","VALIDATION"])].copy()
        for c in date_columns:
            part[c]=pd.to_datetime(part[c],format="%Y-%m-%d",errors="raise")
        pieces.append(part)
    return pd.concat(pieces,ignore_index=True)

def validate_dates(d,date,m):
    expected=np.where(d[date]<=pd.Timestamp(m["train_end"]),"TRAIN","VALIDATION")
    check(d[date].between(pd.Timestamp(m["historical_start"]),pd.Timestamp(m["validation_end"])).all()
          and np.array_equal(d.split.to_numpy(),expected),f"{date}: development dates and splits","DATA")

def load_data(folder,m):
    f=development_csv(folder,"01_cash_daily_features.csv",["origin_date"])
    y=development_csv(folder,"02_cash_forward_targets.csv",["origin_date","target_start","target_end"])
    af=development_csv(folder,"03_ar_invoice_features.csv",["issue_date"])
    ay=development_csv(folder,"04_ar_invoice_targets.csv",["issue_date","target_horizon_date"])
    cf,ac=m["cash_feature_columns"],m["ar_feature_columns"]
    dic=pd.read_csv(folder/"05_feature_dictionary.csv")
    check(len(set(cf))==len(cf) and len(set(ac))==len(ac) and
          set(cf)==set(dic.loc[dic.dataset.eq("cash_daily"),"feature"]) and
          set(ac)==set(dic.loc[dic.dataset.eq("ar_invoice"),"feature"]),
          "Feature allowlists equal audited dictionary","DATA")
    check(not any(c.startswith("target_") for c in cf+ac) and set(cf)<=set(f) and set(ac)<=set(af),
          "Predictor allowlists contain no target","DATA")
    check(f.origin_date.is_unique and af.invoice_id.is_unique and ay.invoice_id.is_unique and
          not y.duplicated(["origin_date","horizon_days"]).any(),"Unique development keys","DATA")
    for d,c in [(f,"origin_date"),(y,"origin_date"),(af,"issue_date"),(ay,"issue_date")]:
        validate_dates(d,c,m)
    f=f.sort_values("origin_date").reset_index(drop=True)
    check(pd.DatetimeIndex(f.origin_date).equals(pd.date_range(m["historical_start"],m["validation_end"])),
          "Full development cash calendar","DATA")
    y=y[y.eligible_for_supervised_learning.eq(True)].copy()
    ay=ay[ay.eligible_for_supervised_learning.eq(True)].copy()
    c=y.merge(f,on=["origin_date","split"],validate="many_to_one",suffixes=("","_feature"))
    a=ay.merge(af,on=["invoice_id","issue_date","split"],validate="one_to_one")
    check(len(c)==len(y) and len(a)==len(ay),"All eligible development targets joined","DATA")
    for d,date in [(c,"target_end"),(a,"target_horizon_date")]:
        limit=pd.to_datetime(d.split.map({"TRAIN":m["train_end"],"VALIDATION":m["validation_end"]}))
        check(d[date].le(limit).all(),f"{date}: every target matured inside development partition","DATA")
    check((c.target_start==c.origin_date+pd.Timedelta(days=1)).all() and
          (c.target_end==c.origin_date+pd.to_timedelta(c.horizon_days,unit="D")).all(),
          "Exact forward horizon indexing","DATA")
    check(a.target_unpaid_at_due_plus_30.isin([0,1]).all(),"Binary observable AR targets","DATA")
    for v in cf:
        c[v]=pd.to_numeric(c[v],errors="raise").replace([np.inf,-np.inf],np.nan)
    for v in ac:
        if v not in m["ar_categorical_predictors"]:
            a[v]=pd.to_numeric(a[v],errors="raise").replace([np.inf,-np.inf],np.nan)
    c=c.copy()  # Consolidate converted columns before adding derived targets.
    a=a.copy()
    # Group direct-method components in BRL; residual categories do not imply
    # which cash flow group (operating/investing/financing) they belong to.
    for name in ["customer_receipts","supplier_payments","fx_effect","operating_cash_flow"]:
        c["y_"+name]=c["target_"+name+"_brl_cents"]/100.0
    c["y_other_inflows"]=(c.target_gross_inflows_brl_cents-c.target_customer_receipts_brl_cents)/100.0
    c["y_other_outflows"]=(c.target_gross_outflows_brl_cents-c.target_supplier_payments_brl_cents)/100.0
    check(c[["y_"+i for i in NONNEGATIVE]].ge(0).all().all(),"Nonnegative actual direct gross components","DATA")
    check(c[["y_"+i for i in COMPONENTS]].notna().all().all(),"All component labels available","DATA")
    return f,c.sort_values(["horizon_days","origin_date"]),a.sort_values("issue_date"),cf,ac

# =============================================================================
# 06 - CAUSAL HISTORICAL BASELINES
# =============================================================================
# Naive: previous h-day sum. Seasonal naive: repeat the latest seven actual
# calendar days in chronological order, truncated to h. For h=7 the two are
# necessarily identical; keep both for a transparent benchmark.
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

# =============================================================================
# 07 - TRAINING-ONLY PIPELINES AND LIMITED-COMPLEXITY ESTIMATORS
# =============================================================================
# Each cash component has its own supervised feature selector fit only on
# the fold training data. Median imputation and scaling happen inside the
# pipeline. Fixed hyperparameters are intentionally modest for 1k origins.
def cash_pipeline(algorithm):
    if algorithm=="RIDGE":
        est=Ridge(alpha=30.0)
    elif algorithm=="ELASTIC_NET":
        est=ElasticNet(alpha=0.025,l1_ratio=0.20,max_iter=10000,tol=0.001,random_state=SEED)
        # Y is standardized explicitly during fit below to make alpha meaningful.
    elif algorithm=="RANDOM_FOREST":
        est=RandomForestRegressor(n_estimators=40,max_depth=7,min_samples_leaf=12,
                                  max_features=0.7,n_jobs=THREADS,random_state=SEED)
    elif algorithm=="HIST_GRADIENT_BOOSTING":
        est=HistGradientBoostingRegressor(max_iter=45,max_leaf_nodes=9,min_samples_leaf=18,
            learning_rate=0.07,l2_regularization=2.0,early_stopping=False,random_state=SEED)
    else:
        raise ValueError(algorithm)
    return Pipeline([("imputer",SimpleImputer(strategy="median",keep_empty_features=True)),
                     ("scale",StandardScaler()),
                     ("selector",SelectKBest(f_regression,k=TOP_K)),("estimator",est)])

def ar_pipeline(algorithm,ac,categorical):
    if algorithm=="DUMMY":
        model=DummyClassifier(strategy="prior")
    elif algorithm=="LOGISTIC":
        model=LogisticRegression(C=0.5,max_iter=1500,random_state=SEED)
    elif algorithm=="RANDOM_FOREST":
        model=RandomForestClassifier(n_estimators=80,max_depth=7,min_samples_leaf=25,
            n_jobs=THREADS,random_state=SEED)
    elif algorithm=="HIST_GRADIENT_BOOSTING":
        model=HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=11,min_samples_leaf=35,
            learning_rate=0.07,l2_regularization=2.0,early_stopping=False,random_state=SEED)
    else:
        raise ValueError(algorithm)
    numeric=[x for x in ac if x not in categorical]
    prep=ColumnTransformer([
        ("numeric",Pipeline([("imputer",SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)),
                             ("scale",StandardScaler())]),numeric),
        ("category",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),
            ("encode",OneHotEncoder(handle_unknown="ignore",sparse_output=False))]),categorical)],
        remainder="drop")
    return Pipeline([("preprocess",prep),("estimator",model)])

def fit_cash(algorithm,d,cf):
    payload={"algorithm":algorithm,"feature_columns":cf,"components":COMPONENTS,"models":{}}
    if algorithm in CASH_ALGOS[:2]:
        payload["baseline_rule"]="trailing_h_sum" if algorithm=="NAIVE" else "repeat_latest_7_days"
        return payload
    # Scale target by training-only mean/std to make model parameters stable.
    for name in COMPONENTS:
        y=d["y_"+name].to_numpy(float)
        mu=float(y.mean())
        sigma=max(float(y.std()),1.0)
        pipe=cash_pipeline(algorithm)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",message=".*Features .* are constant.*")
            pipe.fit(d[cf],(y-mu)/sigma)
        payload["models"][name]={"pipeline":pipe,"target_mean":mu,"target_scale":sigma}
    return payload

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

# =============================================================================
# 08 - RECONCILED CASH PREDICTIONS AND PERFORMANCE METRICS
# =============================================================================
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
# 09 - PURGED EXPANDING-WINDOW CROSS-VALIDATION
# =============================================================================
def split_fold(d,origin,maturity,start,end,label):
    start,end=pd.Timestamp(start),pd.Timestamp(end)
    train=d[(d[origin]<start)&(d[maturity]<start)]
    valid=d[(d[origin]>=start)&(d[maturity]<=end)]
    check(len(train)>100 and len(valid)>20 and train[maturity].max()<valid[origin].min(),
          f"{label}: purged expanding split ({len(train):,}/{len(valid):,})","CV")
    return train,valid

def model_cash(c,history,cf,m):
    metrics,predictions,champions,selected,fold_contract=[],[],[],[],[]
    for h in HORIZONS:
        report(f"\n09 - CASH FORECAST | {h} calendar days")
        d=c[c.horizon_days.eq(h)].copy()
        train=d[d.split.eq("TRAIN")]
        val=d[d.split.eq("VALIDATION")]
        check(train.target_end.max()<val.origin_date.min(),f"{h}d: train labels before validation","CASH")
        for n in ["net_cash_before_fx","net_cash_after_fx","closing_cash","gross_inflows","gross_outflows"]:
            check(np.array_equal(actual_cash(d)[n].to_numpy(),d["target_"+n+"_brl_cents"].to_numpy()),
                  f"{h}d: actual {n} reconciles","CASH")
        bench=baselines(history,h)
        for fold,start,end in FOLDS:
            tr,va=split_fold(train,"origin_date","target_end",start,end,f"CASH {h}d {fold}")
            fold_contract.append(dict(dataset="CASH",horizon_days=h,fold=fold,train_rows=len(tr),validation_rows=len(va),
                train_last_maturity=tr.target_end.max(),validation_first_origin=va.origin_date.min(),validation_last_maturity=va.target_end.max()))
            for algorithm in CASH_ALGOS:
                model=fit_cash(algorithm,tr,cf)
                p=cash_values(va,predict_cash(model,va,bench))
                metrics.extend(cash_scores(va,p,algorithm,h,"TRAIN_CV",fold))
            report(f"[OK] {h}d {fold}: {len(CASH_ALGOS)} candidates completed")
        candidates={}
        for algorithm in CASH_ALGOS:
            model=fit_cash(algorithm,train,cf)
            p=cash_values(val,predict_cash(model,val,bench))
            metrics.extend(cash_scores(val,p,algorithm,h,"VALIDATION","2024"))
            predictions.append(cash_prediction_table(val,p,algorithm,h))
            candidates[algorithm]=(model,p)
            report(f"[FIT] {h}d {algorithm}")
        # Primary selection: mean relative MAE on gross and net flow, equally
        # weighted. Baseline denominators floored at BRL 1 to prevent division
        # by zero. If ML underperforms, a baseline is allowed to win.
        s=pd.DataFrame(metrics)
        s=s[(s.horizon_days==h)&(s.phase=="VALIDATION")&s.target.isin(SELECTION_METRICS)]
        p=s.pivot(index="algorithm",columns="target",values="mae_brl")[SELECTION_METRICS]
        relative=p.div(p.loc["NAIVE"].clip(lower=1.0),axis=1).mean(axis=1)
        rank=sorted(CASH_ALGOS,key=lambda name:(relative.loc[name],CASH_ALGOS.index(name)))
        winner=rank[0]
        for r,algorithm in enumerate(rank,1):
            champions.append(dict(dataset="CASH",horizon_days=h,algorithm=algorithm,rank=r,
                selection_metric="mean_relative_MAE",validation_score=relative.loc[algorithm],
                champion=algorithm==winner,train_rows=len(train),validation_rows=len(val)))
        model,pp=candidates[winner]
        model.update(horizon_days=h,train_end=m["train_end"],currency="BRL",component_unit="BRL",
                     prediction_unit="integer BRL cents",feature_run=m["feature_run"],seed=SEED,
                     sklearn_version=sklearn.__version__)
        file=f"cash_champion_{h}d.joblib"
        save_artifact(file,model)
        loaded=joblib.load(OUTPUT_DIR/file)
        check(np.array_equal(predict_cash(loaded,val,bench),predict_cash(model,val,bench)),
              f"{h}d: persisted champion round-trip","ARTIFACT")
        check(pp[NONNEGATIVE].ge(0).all().all() and
              pp.net_cash_before_fx.eq(pp.gross_inflows-pp.gross_outflows).all() and
              pp.closing_cash.eq(val.cash_asof.astype(np.int64)+pp.net_cash_after_fx).all(),
              f"{h}d: champion cash identities","CASH")
        for comp,entry in model["models"].items():
            selector=entry["pipeline"].named_steps["selector"]
            for feature,score in zip(np.array(cf)[selector.get_support()],selector.scores_[selector.get_support()]):
                selected.append(dict(dataset="CASH",horizon_days=h,component=comp,algorithm=winner,
                                     feature=feature,training_f_score=score))
        report(f"[CHAMPION] CASH {h}d: {winner} | relative MAE {relative.loc[winner]:.4f}")
    return pd.DataFrame(metrics),pd.concat(predictions,ignore_index=True),champions,selected,fold_contract

# =============================================================================
# 10 - INVOICE COLLECTION-DELAY CLASSIFICATION
# =============================================================================
def model_ar(a,ac,m):
    train=a[a.split.eq("TRAIN")]
    val=a[a.split.eq("VALIDATION")]
    check(train.target_horizon_date.max()<val.issue_date.min(),"AR train maturity precedes validation","AR")
    categorical=m["ar_categorical_predictors"]
    metrics,prediction,champions,contracts=[],[],[],[]
    for fold,start,end in FOLDS:
        tr,va=split_fold(train,"issue_date","target_horizon_date",start,end,f"AR {fold}")
        contracts.append(dict(dataset="AR",horizon_days=30,fold=fold,train_rows=len(tr),validation_rows=len(va),
             train_last_maturity=tr.target_horizon_date.max(),validation_first_origin=va.issue_date.min(),
             validation_last_maturity=va.target_horizon_date.max()))
        check(tr.target_unpaid_at_due_plus_30.nunique()==2 and va.target_unpaid_at_due_plus_30.nunique()==2,
              f"AR {fold}: both outcomes represented","AR")
        for algorithm in AR_ALGOS:
            pipe=ar_pipeline(algorithm,ac,categorical)
            pipe.fit(tr[ac],tr.target_unpaid_at_due_plus_30.astype(int))
            prob=pipe.predict_proba(va[ac])[:,1]
            metrics.append(ar_scores(va,prob,algorithm,"TRAIN_CV",fold))
        report(f"[OK] AR {fold}: {len(AR_ALGOS)} candidates completed")
    candidates={}
    for algorithm in AR_ALGOS:
        pipe=ar_pipeline(algorithm,ac,categorical)
        pipe.fit(train[ac],train.target_unpaid_at_due_plus_30.astype(int))
        prob=pipe.predict_proba(val[ac])[:,1]
        score=ar_scores(val,prob,algorithm,"VALIDATION","2024")
        metrics.append(score)
        candidates[algorithm]=(pipe,prob,score)
        p=val[["invoice_id","issue_date","target_horizon_date","target_unpaid_at_due_plus_30"]].copy()
        p["algorithm"]=algorithm
        p["probability_unpaid_at_due_plus_30"]=prob
        p["predicted_class"]=(prob>=AR_THRESHOLD).astype(int)
        prediction.append(p)
        report(f"[FIT] AR {algorithm}: Brier={score['brier']:.5f}; ROC-AUC={score['roc_auc']:.4f}")
    # Probability quality is more relevant than threshold accuracy for
    # forecasting expected delayed collections. Fixed threshold is diagnostic.
    rank=sorted(AR_ALGOS,key=lambda x:(candidates[x][2]["brier"],-candidates[x][2]["pr_auc_average_precision"],AR_ALGOS.index(x)))
    winner=rank[0]
    for n,algorithm in enumerate(rank,1):
        champions.append(dict(dataset="AR",horizon_days=30,algorithm=algorithm,rank=n,
            selection_metric="Brier",validation_score=candidates[algorithm][2]["brier"],
            champion=algorithm==winner,train_rows=len(train),validation_rows=len(val)))
    pipe,prob,score=candidates[winner]
    payload=dict(algorithm=winner,pipeline=pipe,feature_columns=ac,categorical_columns=categorical,
        threshold=AR_THRESHOLD,label="unpaid_at_due_plus_30",train_end=m["train_end"],
        feature_run=m["feature_run"],seed=SEED,sklearn_version=sklearn.__version__)
    file="ar_collection_risk_champion.joblib"
    save_artifact(file,payload)
    loaded=joblib.load(OUTPUT_DIR/file)
    check(np.allclose(loaded["pipeline"].predict_proba(val[ac])[:,1],prob),"AR champion persistence round-trip","ARTIFACT")
    check(np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all(),"AR probabilities valid","AR")
    report(f"[CHAMPION] AR: {winner} | Brier {score['brier']:.5f} | ROC-AUC {score['roc_auc']:.4f}")
    return pd.DataFrame(metrics),pd.concat(prediction,ignore_index=True),champions,contracts

# =============================================================================
# 11 - VALIDATION VISUALS (NO HOLDOUT)
# =============================================================================
def visuals(cash_pred,ar_pred,ranking,cm,am):
    plt.style.use("dark_background")
    fig,axs=plt.subplots(2,2,figsize=(14,9),layout="constrained")
    for h,ax in zip(HORIZONS,axs.flat[:3]):
        name=ranking.loc[(ranking.dataset=="CASH")&(ranking.horizon_days==h)&ranking.champion,"algorithm"].iloc[0]
        d=cash_pred[(cash_pred.horizon_days==h)&(cash_pred.algorithm==name)].sort_values("origin_date")
        ax.plot(d.origin_date,d.actual_net_cash_before_fx_brl_cents/1e8,label="Actual",color="#38bdf8",lw=1.4)
        ax.plot(d.origin_date,d.predicted_net_cash_before_fx_brl_cents/1e8,label=name,color="#a78bfa",lw=1.4)
        ax.set(title=f"{h}-day net cash before FX",ylabel="BRL millions",xlabel="2024 validation origin")
        ax.axhline(0,color="#64748b",lw=.6)
        ax.legend(fontsize=8)
        ax.tick_params(axis="x",rotation=25)
    ax=axs.flat[3]
    av=am[am.phase.eq("VALIDATION")].sort_values("brier")
    ax.barh(av.algorithm,av.brier,color="#22d3ee")
    ax.invert_yaxis()
    ax.set(title="AR probability error — lower is better",xlabel="Brier score")
    fig.suptitle("Predictive Modeling | 2024 validation (not final test)")
    p=OUTPUT_DIR/"predictive_model_validation.png"
    fig.savefig(p,dpi=160,bbox_inches="tight",facecolor=fig.get_facecolor())
    FILES.append(dict(file=p.name,type="VISUAL",sha256=sha(p)))
    if SHOW_PLOTS: plt.show()
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5),layout="constrained")
    r=ranking[ranking.dataset.eq("CASH")].pivot(index="algorithm",columns="horizon_days",values="validation_score")
    r.plot.bar(ax=ax,color=["#38bdf8","#a78bfa","#2dd4bf"],rot=20)
    ax.axhline(1,color="white",lw=1,ls="--",label="Naive = 1")
    ax.set(title="Cash forecast model comparison | Validation 2024",ylabel="Mean relative MAE",xlabel="")
    ax.legend(title="Horizon (days)")
    p=OUTPUT_DIR/"cash_model_comparison.png"
    fig.savefig(p,dpi=160,bbox_inches="tight",facecolor=fig.get_facecolor())
    FILES.append(dict(file=p.name,type="VISUAL",sha256=sha(p)))
    if SHOW_PLOTS: plt.show()
    plt.close(fig)

# =============================================================================
# 12 - OUTPUT TABLES AND AUDITABLE MODEL CONTRACT
# =============================================================================
def export(m,cm,cp,am,ap,ranking,selected,folds):
    check(len(ranking[ranking.champion])==4,"Three cash and one AR champion selected","FINAL")
    check(cp.origin_date.le(pd.Timestamp(m["validation_end"])).all() and
          ap.issue_date.le(pd.Timestamp(m["validation_end"])).all(),"No test predictions or metrics exported","FINAL")
    check(cm.phase.isin(["TRAIN_CV","VALIDATION"]).all() and am.phase.isin(["TRAIN_CV","VALIDATION"]).all(),
          "Only development metrics present","FINAL")
    save_table("01_cash_model_metrics.csv",cm)
    save_table("02_cash_validation_predictions.csv",cp)
    save_table("03_ar_model_metrics.csv",am)
    save_table("04_ar_validation_predictions.csv",ap)
    save_table("05_model_selection_ranking.csv",ranking)
    save_table("06_cash_champion_selected_features.csv",pd.DataFrame(selected,columns=[
        "dataset","horizon_days","component","algorithm","feature","training_f_score"]))
    save_table("07_purged_cv_contract.csv",pd.DataFrame(folds))
    save_table("08_model_validation_controls.csv",pd.DataFrame(CHECKS))
    visuals(cp,ap,ranking,cm,am)
    inherit=["feature_run","feature_manifest_sha256","eda_run","eda_manifest_sha256","kpi_run","kpi_manifest_sha256",
        "position_run","position_manifest_sha256","cashflow_run","cashflow_manifest_sha256",
        "process_run","process_manifest_sha256","reconciliation_run","reconciliation_manifest_sha256",
        "historical_start","historical_end","train_end","validation_end"]
    man={k:m[k] for k in inherit}
    chosen=ranking[ranking.champion].copy()
    man.update(module="10_PREDICTIVE_MODELING",version="1.0.0",model_run_id=RUN_ID,status="COMPLETE",
        reporting_currency="BRL",monetary_unit="integer cents",seed=SEED,sklearn_version=sklearn.__version__,
        horizons_days=list(HORIZONS),test_reserved_for="11_MODEL_EVALUATION_BACKTESTING",
        fit_scope="TRAIN_ONLY",selection_scope="VALIDATION_ONLY",test_scored=False,refit_on_validation=False,
        cash_components=COMPONENTS,ar_threshold=AR_THRESHOLD,controls_passed=len(CHECKS),
        champions=[dict(dataset=r.dataset,horizon_days=int(r.horizon_days),algorithm=r.algorithm,
                   artifact=f"cash_champion_{r.horizon_days}d.joblib" if r.dataset=="CASH" else "ar_collection_risk_champion.joblib")
                   for r in chosen.itertuples()],
        files=FILES,limitations=[
            "Synthetic observations and model associations do not demonstrate real-world forecast performance.",
            "Validation selected algorithms; only Module 11 evaluates final test.",
            "Overlapping forecast horizons are dependent; chronological splits are purged, not random.",
            "Cash component forecasts enforce gross/net/FX/closing identity per horizon; OCF independently estimated.",
            "Different horizons are separately trained and are not forced to be nested or daily additive.",
            "Baseline forecasts require point-in-time observed daily history, not a fitted estimator.",
            "AR Brier selects probabilities; classification threshold 0.5 is illustrative, not optimized or calibrated.",
            "No category-level forward schedule, scenario simulation, or future 2025/2026 inference in this module."])
    (OUTPUT_DIR/"model_manifest.json").write_text(json.dumps(man,indent=2),encoding="utf-8")

# =============================================================================
# 13 - MAIN EXECUTION
# =============================================================================
def main():
    global OUTPUT_DIR
    report("="*90)
    report("CORPORATE CASH FLOW & PREDICTIVE ANALYTICS")
    report("10 - PREDICTIVE MODELING | Development only")
    report("="*90)
    folder,m=discover()
    f,c,a,cf,ac=load_data(folder,m)
    check(len(cf)>=TOP_K and len(ac)>0,f"Feature ranking K={TOP_K}, training only","DATA")
    OUTPUT_DIR=ROOT/"OUTPUT"/"REPORTS"/"PREDICTIVE_MODELING"/f"MODEL_{RUN_ID}"
    OUTPUT_DIR.mkdir(parents=True,exist_ok=False)
    history=baseline_features(f)
    # Thread cap is active during model development and prediction.
    with threadpool_limits(limits=THREADS):
        cm,cp,cs,features,folds=model_cash(c,history,cf,m)
        am,ap,ars,arfolds=model_ar(a,ac,m)
    ranking=pd.DataFrame(cs+ars)
    export(m,cm,cp,am,ap,ranking,features,folds+arfolds)
    report("\n"+"="*90)
    report("10 - PREDICTIVE MODELING | COMPLETE")
    report(ranking[ranking.champion][["dataset","horizon_days","algorithm","selection_metric","validation_score"]].to_string(index=False))
    report("\n2024 validation AR metrics:")
    report(am[am.phase.eq("VALIDATION")][["algorithm","roc_auc","pr_auc_average_precision","brier","f1"]].to_string(index=False))
    report(f"Candidate algorithms        : {len(CASH_ALGOS)} cash per horizon / {len(AR_ALGOS)} AR")
    report("Model artifacts             : 4")
    report(f"Passed controls             : {len(CHECKS)}")
    report("Critical failures           : 0")
    report("2025 holdout scored         : NO")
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
        logs=ROOT/"LOGS"
        if logs.is_dir():
            (logs/f"10_PREDICTIVE_MODELING_{RUN_ID}.log").write_text("\n".join(LOG),encoding="utf-8")
