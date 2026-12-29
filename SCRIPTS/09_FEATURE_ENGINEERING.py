# -*- coding: utf-8 -*-
# =============================================================================
# PROJECT     : Corporate Cash Flow & Predictive Analytics
# MODULE      : 09_FEATURE_ENGINEERING
# AUTHOR      : Maxine Garcez, MBA
# INSTITUTION : USP/ESALQ
# PROGRAM     : MBA Data Science & Analytics
# VERSION     : 1.0.0
# DATE        : 2026-12-29
# ENVIRONMENT : Windows | Python | Spyder
#
# OBJECTIVE
# Transform validated accounting and treasury data into point-in-time
# predictors and independently stored targets for direct cash flow forecasts
# and invoice collection-risk classification.
#
# BUSINESS RULES
# - Group cash forecasting uses end-of-day origins, in BRL integer cents.
# - Predict the next 7, 30 and 91 calendar days (t+1 through t+h inclusive).
# - AR classification occurs at invoice issuance, using only older dates
#   for customer payment history. Outcome: positive balance at due date +30.
# - No random split, backward fill, centered windows, future actual FX,
#   final snapshot leakage, external macro data or model fitting.
# - All targets must mature inside their origin's chronological partition.
# - Historical windows may include prior observed partitions in rolling-origin
#   evaluation; no validation/test labels enter training.
# - Latest observed date is retained for production inference, without targets.
# - Known contractual schedules and approved budget are not actual forecasts.
# =============================================================================

# =============================================================================
# 01 - LIBRARIES
# =============================================================================
from pathlib import Path
from datetime import datetime
import os
import re
import json
import hashlib
import time
import traceback

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =============================================================================
# 02 - PROJECT PARAMETERS AND EXECUTION CONTRACT
# =============================================================================
ROOT = Path(os.environ.get("CASHFLOW_PROJECT_ROOT",
    str(Path(__file__).resolve().parents[1])))
EDA_OVERRIDE = os.environ.get("CASHFLOW_EDA_RUN", "").strip()
SHOW_PLOTS = True
HORIZONS = (7, 30, 91)
LAGS = (1, 7, 14, 30, 60, 90)
WINDOWS = (7, 14, 30, 60, 90)
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
T0 = time.perf_counter()
CHECKS, LOG, DATA, OUT, DICTIONARY = [], [], {}, {}, []
OUTPUT_DIR = None

# =============================================================================
# 03 - REPORTING, CHECKSUMS AND SOURCE VALIDATION
# =============================================================================
def report(message=""):
    print(message)
    LOG.append(str(message))

def check(condition, message, section):
    ok = bool(condition)
    CHECKS.append(dict(section=section, control=message,
                       status="PASS" if ok else "FAIL"))
    report(f"[{'PASS' if ok else 'FAIL'}] {message}")
    if not ok:
        raise RuntimeError(message)

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def load(path):
    d = pd.read_csv(path, low_memory=False)
    for c in d:
        if c == "date" or c == "period" or c.endswith("_date"):
            d[c] = pd.to_datetime(d[c], format="%Y-%m-%d", errors="raise")
        if c.endswith("_cents"):
            n = pd.to_numeric(d[c], errors="raise")
            if not n.dropna().mod(1).eq(0).all():
                raise ValueError(f"Noninteger cents: {path.name}.{c}")
            d[c] = n.astype("Int64")
    return d

def contract(directory, manifest, required, label):
    items = manifest["files"]
    names = [i["file"] for i in items]
    check(len(names) == len(set(names)) and set(required).issubset(names),
          f"{label}: required files listed", "SOURCE")
    for i in items:
        name = i["file"]
        p = directory/name
        check(Path(name).name == name and p.is_file() and sha(p) == i["sha256"],
              f"{label}: {name} checksum", "SOURCE")
        if name in required:
            d = load(p)
            check(len(d) == i["rows"], f"{name}: row count", "SOURCE")
            DATA[p.stem] = d

# =============================================================================
# 04 - DISCOVER THE APPROVED EDA RUN AND EXACT SOURCE LINEAGE
# =============================================================================
def discover():
    base = ROOT/"OUTPUT"/"REPORTS"/"EXPLORATORY_DATA_ANALYSIS"
    check(base.is_dir(), "Module 08 directory exists", "SOURCE")
    paths = sorted(base.glob("EDA_*"), reverse=True)
    if EDA_OVERRIDE:
        check(re.fullmatch(r"EDA_\d{8}_\d{6}_\d{6}", EDA_OVERRIDE) is not None,
              "Explicit EDA run name is safe", "SOURCE")
        paths = [base/EDA_OVERRIDE]
    for p in paths:
        f = p/"eda_manifest.json"
        if f.is_file():
            m = read_json(f)
            if m.get("status") == "COMPLETE":
                break
    else:
        raise RuntimeError("No completed EDA run found.")
    check(m["module"] == "08_EXPLORATORY_DATA_ANALYSIS" and
          p.name == "EDA_"+m["eda_run_id"], "EDA run identity", "SOURCE")
    contract(p, m, ["01_chronological_split_contract.csv",
                    "02_consolidated_daily_series.csv",
                    "14_ar_maturity_diagnostic.csv"], "EDA")
    specs = [
        ("kpi", "KPI", ROOT/"OUTPUT"/"REPORTS"/"FINANCIAL_KPIS", "kpi_manifest.json", "07_FINANCIAL_KPIS", "COMPLETE"),
        ("position", "POSITION", ROOT/"OUTPUT"/"REPORTS"/"DAILY_CASH_POSITION", "position_manifest.json", "06_DAILY_CASH_POSITION", "COMPLETE"),
        ("cashflow", "CASHFLOW", ROOT/"OUTPUT"/"REPORTS"/"DIRECT_CASH_FLOW", "cashflow_manifest.json", "05_DIRECT_CASH_FLOW", "COMPLETE"),
        ("process", "PROCESS", ROOT/"DATA"/"PROCESSED", "manifest.json", "03_FINANCIAL_DATA_ENGINEERING", "COMPLETE"),
        ("reconciliation", "RECON", ROOT/"OUTPUT"/"REPORTS"/"BANK_RECONCILIATION", "reconciliation_manifest.json", "04_BANK_RECONCILIATION", "PASSED"),
    ]
    for key, prefix, folder, filename, module, status in specs:
        run = m[key+"_run"]
        check(re.fullmatch(prefix+r"_\d{8}_\d{6}_\d{6}", run) is not None,
              f"{key}: run name", "SOURCE")
        d = folder/run
        q = d/filename
        check(q.is_file() and sha(q) == m[key+"_manifest_sha256"],
              f"{key}: exact upstream manifest", "SOURCE")
        z = read_json(q)
        check(z["module"] == module and z["status"] == status and
              z["reporting_currency"] == "BRL" and z["monetary_unit"] == "integer cents",
              f"{key}: approved business scope", "SOURCE")
        if key == "kpi":
            contract(d, z, ["01_daily_financial_foundation.csv"], "KPI")
        if key == "process":
            check(set(z["transaction_currencies"]) == {"BRL","USD"},
                  "Synthetic BRL/USD scope", "SOURCE")
            contract(d, z, ["fact_bank_transaction.csv", "fact_bank_balance_daily.csv",
                            "fact_accounts_receivable_snapshot.csv",
                            "fact_accounts_payable_snapshot.csv",
                            "fact_ar_ap_settlement_bridge.csv",
                            "fact_budget_monthly.csv", "fact_fx_rate.csv"], "PROCESS")
    m["eda_run"] = p.name
    m["eda_manifest_sha256"] = sha(p/"eda_manifest.json")
    return m

# =============================================================================
# 05 - CHRONOLOGICAL PARTITIONS AND FEATURE METADATA
# =============================================================================
def partition(dates, m):
    return np.select([dates <= pd.Timestamp(m["train_end"]),
                      dates <= pd.Timestamp(m["validation_end"])],
                     ["TRAIN","VALIDATION"], default="TEST")

def partition_end(s, m):
    return pd.to_datetime(pd.Series(s).map({"TRAIN":m["train_end"],
        "VALIDATION":m["validation_end"],"TEST":m["historical_end"]})).to_numpy()

def put(d, name, values, source, rule, unit="numeric", family="cash_daily"):
    if name in d:
        raise RuntimeError(f"Duplicate feature {name}")
    d[name] = values
    DICTIONARY.append(dict(dataset=family, feature=name, source=source,
                          availability_rule=rule, unit=unit))

def safe_ratio(n, d):
    return n / d.where(d.gt(0))

# =============================================================================
# 06 - DAILY CASH FLOW FOUNDATION (END-OF-DAY)
# =============================================================================
# Independently aggregate signed bank transactions; use KPI audited stocks
# only. Do not use cutoff snapshot values or current debt classifications.
def daily_base(m):
    idx = pd.date_range(m["historical_start"], m["historical_end"], freq="D", name="date")
    k = DATA["01_daily_financial_foundation"]
    k = k[k.scope_type.eq("CONSOLIDATED")].set_index("date").sort_index()
    e = DATA["02_consolidated_daily_series"].set_index("date").sort_index()
    check(k.index.equals(idx) and e.index.equals(idx), "Complete daily grid", "DAILY")
    for c in ["cash_brl_cents","revenue_brl_cents","net_cash_flow_before_fx_brl_cents"]:
        check(k[c].eq(e[c]).all(), f"KPI/EDA {c} reconciles", "DAILY")
    t = DATA["fact_bank_transaction"].copy()
    check(t.date.between(idx.min(),idx.max()).all() and t.version.eq("ACTUAL").all(),
          "Only observed bank transactions", "DAILY")
    t["inflow"] = t.amount_brl_cents.clip(lower=0)
    t["outflow"] = -t.amount_brl_cents.clip(upper=0)
    flows = t.groupby("date")[["inflow","outflow"]].sum().reindex(idx,fill_value=0)
    b = DATA["fact_bank_balance_daily"]
    check(not b.duplicated(["date","bank_account_id"]).any() and
          b.groupby("date").size().reindex(idx).eq(b.bank_account_id.nunique()).all(),
          "Complete bank/day grid", "DAILY")
    check(b.groupby("date").closing_brl_cents.sum().reindex(idx).eq(k.cash_brl_cents).all(),
          "Bank balances equal group cash", "DAILY")
    check((flows.inflow-flows.outflow).eq(k.net_cash_flow_before_fx_brl_cents).all(),
          "Gross inflows minus outflows equal net flow", "DAILY")
    cats = t.pivot_table(index="date",columns="cash_flow_category",values="amount_brl_cents",
                         aggfunc="sum",fill_value=0).reindex(idx,fill_value=0)
    check(cats["CUSTOMER_RECEIPTS"].eq(k.customer_receipts_brl_cents).all(),
          "Customer receipts reconcile", "DAILY")
    check(cats["SUPPLIER_PAYMENTS"].eq(k.supplier_payments_brl_cents).all(),
          "Supplier payments reconcile", "DAILY")
    base = pd.DataFrame(index=idx)
    for c in ["revenue","cogs","credit_sales","inventory_credit_purchases","cash","ar","ap",
              "inventory","inventory_ap","gross_debt","operating_cash_flow","investing_cash_flow",
              "financing_cash_flow","net_cash_flow_before_fx","fx_effect","customer_receipts",
              "supplier_payments","payroll_payable","tax_payable"]:
        base[c] = k[c+"_brl_cents"].astype("int64")
    base["supplier_payments"] = -base.supplier_payments
    base["inflows"] = flows.inflow.astype("int64")
    base["outflows"] = flows.outflow.astype("int64")
    base["transactions_count"] = t.groupby("date").size().reindex(idx,fill_value=0)
    for c in cats:
        if c not in ["CUSTOMER_RECEIPTS","SUPPLIER_PAYMENTS"]:
            base["category_"+c.lower()] = cats[c].astype("int64")
    # Concentration by banking institution is taken from the audited daily KPI.
    for c in ["highest_bank_share_pct","hhi","usd_gross_cash_share_pct"]:
        base[c] = pd.to_numeric(k[c])
    fx = DATA["fact_fx_rate"]
    usd = fx[fx.currency.eq("USD")].set_index("date").brl_per_unit.reindex(idx)
    check(usd.notna().all() and usd.gt(0).all(), "Observed USD rates available", "DAILY")
    base["usd_brl_rate"] = usd
    return base

# =============================================================================
# 07 - RECONSTRUCT CONTRACTUAL AR/AP AS OF EACH ORIGIN
# =============================================================================
# Never read paid/outstanding/status columns from the final invoice snapshot.
# Activate invoices on issue date and reduce native outstanding by actual
# settlements observed through t. Convert remaining principal using its
# issue-date FX rate (contractual carrying-value proxy, not closing FX).
def invoice_book(kind, dates):
    name = "fact_accounts_receivable_snapshot" if kind=="AR" else "fact_accounts_payable_snapshot"
    i = DATA[name][["invoice_id","issue_date","due_date","invoice_amount_local_cents",
                    "invoice_fx_rate","currency","company_id","business_unit_id",
                    "customer_id" if kind=="AR" else "supplier_id",
                    "risk_band_at_issue" if kind=="AR" else "purchase_type"]].copy().reset_index(drop=True)
    s = DATA["fact_ar_ap_settlement_bridge"]
    s = s[s.invoice_type.eq(kind)][["invoice_id","date","amount_local_cents"]].copy()
    check(i.invoice_id.is_unique and s.invoice_id.isin(i.invoice_id).all(),
          f"{kind}: unique invoices, settlement references valid", "BOOK")
    s["paid"] = s.amount_local_cents.abs().astype("int64")
    s = s.merge(i[["invoice_id","issue_date"]],on="invoice_id",validate="many_to_one")
    check(s.date.ge(s.issue_date).all() and s.date.le(dates.max()).all() and s.paid.gt(0).all(),
          f"{kind}: observed chronological payments", "BOOK")
    check(i.issue_date.between(dates.min(),dates.max()).all() and i.due_date.ge(i.issue_date).all(),
          f"{kind}: issue/due dates valid", "BOOK")
    amount = i.invoice_amount_local_cents.to_numpy(dtype="int64")
    rate = i.invoice_fx_rate.to_numpy(dtype=float)
    check(np.all(amount>0) and np.all(rate>0), f"{kind}: positive invoice face and FX", "BOOK")
    issue = i.issue_date.to_numpy(dtype="datetime64[D]")
    due = i.due_date.to_numpy(dtype="datetime64[D]")
    position = pd.Series(i.index,index=i.invoice_id)
    events = {d:(position.loc[g.invoice_id].to_numpy(),g.paid.to_numpy())
              for d,g in s.groupby("date")}
    issued = {d:g.index.to_numpy() for d,g in i.groupby("issue_date")}
    outstanding = np.zeros(len(i),dtype="int64")
    rows=[]
    for t in dates:
        a=issued.get(t)
        if a is not None: outstanding[a]=amount[a]
        payment=events.get(t)
        if payment is not None: np.add.at(outstanding,payment[0],-payment[1])
        if (outstanding<0).any(): raise RuntimeError(f"{kind}: overpayment on {t}")
        opened=outstanding>0
        age=(np.datetime64(t.date(),"D")-due).astype(int)
        brl=np.rint(outstanding*rate).astype("int64")
        row={"open_count":int(opened.sum()),"outstanding_issue_fx":int(brl.sum())}
        for label,mask in [("not_due",age<=0),("overdue_1_30",(age>0)&(age<=30)),
                           ("overdue_31_60",(age>30)&(age<=60)),("overdue_61_plus",age>60)]:
            row[label+"_issue_fx"]=int(brl[mask].sum())
        for h in HORIZONS:
            row[f"due_next_{h}d_issue_fx"]=int(brl[(age<0)&(age>=-h)].sum())
        row["due_today_issue_fx"]=int(brl[age==0].sum())
        row["overdue_issue_fx"]=int(brl[age>0].sum())
        if kind=="AR":
            row["high_risk_open_issue_fx"]=int(brl[i.risk_band_at_issue.eq("HIGH").to_numpy()].sum())
        rows.append(row)
    b=pd.DataFrame(rows,index=dates).add_prefix(kind.lower()+"_")
    buckets=[kind.lower()+"_"+x+"_issue_fx" for x in ["not_due","overdue_1_30","overdue_31_60","overdue_61_plus"]]
    check(b[buckets].sum(axis=1).eq(b[kind.lower()+"_outstanding_issue_fx"]).all(),
          f"{kind}: aging reconciles daily", "BOOK")
    # Final snapshot is validation-only at its actual observation date.
    final=DATA[name].set_index("invoice_id").loc[i.invoice_id]
    check(np.array_equal(outstanding,final.outstanding_local_cents_as_of_cutoff.to_numpy(dtype="int64")),
          f"{kind}: final native outstanding reconciles", "BOOK")
    return b,i,s

# =============================================================================
# 08 - APPROVED BUDGET AVAILABLE AT ORIGIN
# =============================================================================
# Spread each signed monthly budget evenly over its calendar days solely to
# create horizon covariates. Require approval <= origin and full horizon
# coverage. No use of actual later months or future actual exchange rates.
def budget_features(dates):
    b=DATA["fact_budget_monthly"].copy()
    check(b.version.eq("BUDGET").all() and b.approved_date.lt(b.period).all(),
          "Budget approved before planned period", "BUDGET")
    b["inflow"]=b.amount_brl_cents.clip(lower=0)
    b["outflow"]=-b.amount_brl_cents.clip(upper=0)
    totals=b.groupby(["period","approved_date"])[["inflow","outflow"]].sum().reset_index()
    latest=b.groupby("period").approved_date.max()
    rows=[]
    for t in dates:
        r={}
        for h in HORIZONS:
            future=pd.date_range(t+pd.Timedelta(days=1),periods=h)
            months=pd.Series(future.to_period("M").to_timestamp()).value_counts()
            vals=[0.0,0.0]
            covered=0
            for month,count in months.items():
                if month not in latest.index or latest.loc[month]>t:
                    continue
                q=totals[(totals.period==month)&(totals.approved_date<=t)]
                vals[0]+=float(q.inflow.sum())*count/month.days_in_month
                vals[1]+=float(q.outflow.sum())*count/month.days_in_month
                covered+=count
            r[f"budget_coverage_{h}d"]=covered/h
            r[f"budget_inflow_{h}d_cents"]=vals[0] if covered==h else np.nan
            r[f"budget_outflow_{h}d_cents"]=vals[1] if covered==h else np.nan
        rows.append(r)
    return pd.DataFrame(rows,index=dates)

# =============================================================================
# 09 - DAILY LAGS, ROLLING WINDOWS, LIQUIDITY AND CALENDAR
# =============================================================================
def daily_features(base, ar, ap, budget, m):
    f={}  # Collect columns once to avoid DataFrame fragmentation.
    for col in base:
        put(f,col+"_asof",base[col],"audited daily actual",
            "End of origin day; available through t",
            "numeric" if col in ["transactions_count","highest_bank_share_pct","hhi","usd_gross_cash_share_pct","usd_brl_rate"] else "BRL cents")
    selected=["inflows","outflows","customer_receipts","supplier_payments","net_cash_flow_before_fx",
              "operating_cash_flow","revenue","cash","ar","ap","inventory","fx_effect","usd_brl_rate"]
    for col in selected:
        for lag in LAGS:
            put(f,f"{col}_lag_{lag}d",base[col].shift(lag),"audited daily actual",
                f"Exact calendar day t-{lag}","rate" if col=="usd_brl_rate" else "BRL cents")
        for w in WINDOWS:
            window=base[col].rolling(w,min_periods=w)
            # Stocks use mean/std, not sums. Flow rolling sums represent periods.
            for name,values in [("mean",window.mean()),("std",window.std(ddof=0))]:
                put(f,f"{col}_rolling_{name}_{w}d",values,"audited daily actual",
                    f"Trailing {w} days ending t","rate" if col=="usd_brl_rate" else "BRL cents")
            if col not in ["cash","ar","ap","inventory","usd_brl_rate"]:
                put(f,f"{col}_rolling_sum_{w}d",window.sum(),"audited daily actual",
                    f"Trailing {w} days ending t","BRL cents")
    for w in [30,90]:
        roll=lambda x: base[x].rolling(w,min_periods=w).sum()
        dso=safe_ratio(roll("ar"),roll("credit_sales"))
        dio=safe_ratio(roll("inventory"),roll("cogs"))
        dpo=safe_ratio(roll("inventory_ap"),roll("inventory_credit_purchases"))
        for name,v in [("dso",dso),("dio",dio),("dpo_inventory",dpo),("ccc",dso+dio-dpo)]:
            put(f,f"{name}_{w}d",v,"audited GL/credit purchases",
                f"Trailing {w} daily closing balances / corresponding period flows","days")
        put(f,f"cash_coverage_{w}d",safe_ratio(base.cash,roll("outflows")/w),
            "bank cash / gross total outflow",f"Trailing {w} days ending t; not operating-only coverage","days")
    for table,label,rule in [(ar,"AR","Issued by t; settlements through t; invoice FX"),
                             (ap,"AP","Issued by t; settlements through t; invoice FX"),
                             (budget,"BUDGET","Approved by t; contractual allocation, not actual")]:
        for col in table:
            put(f,col,table[col],label,rule,"ratio" if "coverage" in col else ("count" if col.endswith("count") else "BRL cents"))
    for h in HORIZONS:
        put(f,f"cash_to_trade_due_{h}d",safe_ratio(base.cash,ap[f"ap_due_next_{h}d_issue_fx"]),
            "cash and contractual AP","Origin-day cash / unpaid future trade due, excluding overdue","ratio")
    idx=base.index
    for col,v in [("weekday",idx.dayofweek),("month",idx.month),("quarter",idx.quarter),
                  ("day_of_month",idx.day),("is_month_end",idx.is_month_end.astype(int)),
                  ("is_quarter_end",idx.is_quarter_end.astype(int)),
                  ("weekday_sin",np.sin(2*np.pi*idx.dayofweek/7)),
                  ("weekday_cos",np.cos(2*np.pi*idx.dayofweek/7)),
                  ("month_sin",np.sin(2*np.pi*(idx.month-1)/12)),
                  ("month_cos",np.cos(2*np.pi*(idx.month-1)/12))]:
        put(f,col,v,"calendar","Known on the origin date","numeric")
    f=pd.DataFrame(f,index=base.index).replace([np.inf,-np.inf],np.nan)
    metadata=pd.DataFrame({"origin_date":idx,"split":partition(idx,m),
        "warmup_complete":np.arange(len(idx))>=max(LAGS)},index=idx)
    return pd.concat([metadata,f],axis=1).reset_index(drop=True)

# =============================================================================
# 10 - FORWARD CASH TARGETS AND PURGED CHRONOLOGICAL ELIGIBILITY
# =============================================================================
# Targets remain physically separate from predictors. A full horizon must
# fall within the same split; boundary rows and final unobserved rows are null.
def cash_targets(base, m):
    idx=base.index
    split=partition(idx,m)
    bound=pd.DatetimeIndex(partition_end(split,m))
    frames=[]
    series={"customer_receipts":"customer_receipts","supplier_payments":"supplier_payments",
            "gross_inflows":"inflows","gross_outflows":"outflows",
            "net_cash_before_fx":"net_cash_flow_before_fx",
            "operating_cash_flow":"operating_cash_flow","fx_effect":"fx_effect"}
    for h in HORIZONS:
        target_end=idx+pd.Timedelta(days=h)
        mature=target_end<=bound
        warm=np.arange(len(idx))>=max(LAGS)
        d=pd.DataFrame({"origin_date":idx,"horizon_days":h,"split":split,
                        "target_start":idx+pd.Timedelta(days=1),"target_end":target_end,
                        "target_observable_in_split":mature,"warmup_complete":warm,
                        "eligible_for_supervised_learning":mature&warm})
        for name,col in series.items():
            v=base[col].rolling(h,min_periods=h).sum().shift(-h).reset_index(drop=True)
            d["target_"+name+"_brl_cents"]=v.where(mature).astype("Int64")
        d["target_closing_cash_brl_cents"]=base.cash.shift(-h).reset_index(drop=True).where(mature).astype("Int64")
        d["target_net_cash_after_fx_brl_cents"]=(d.target_net_cash_before_fx_brl_cents+d.target_fx_effect_brl_cents)
        tcols=[c for c in d if c.startswith("target_") and c.endswith("_cents")]
        check(d.loc[~mature,tcols].isna().all().all() and d.loc[mature,tcols].notna().all().all(),
              f"{h}d: no cross-partition or censored target values", "TARGET")
        check((d.target_gross_inflows_brl_cents-d.target_gross_outflows_brl_cents).eq(
            d.target_net_cash_before_fx_brl_cents).dropna().all(),f"{h}d: flow identity","TARGET")
        check((d.target_closing_cash_brl_cents-base.cash.to_numpy()).eq(
            d.target_net_cash_after_fx_brl_cents).dropna().all(),f"{h}d: closing cash bridge including FX","TARGET")
        # Independent direct check of horizon slice on representative dates.
        loc=np.flatnonzero(mature)
        for j in loc[np.linspace(0,len(loc)-1,min(15,len(loc)),dtype=int)]:
            if int(d.loc[j,"target_net_cash_before_fx_brl_cents"])!=int(base.net_cash_flow_before_fx.iloc[j+1:j+h+1].sum()):
                raise RuntimeError("Horizon indexing mismatch")
        check(True,f"{h}d: explicit target interval sample verified","TARGET")
        frames.append(d)
    return pd.concat(frames,ignore_index=True)

# =============================================================================
# 11 - INVOICE-LEVEL COLLECTION RISK FEATURES AND MATURE LABELS
# =============================================================================
# Forecast at invoice issuance. The current invoice's amount, credit terms
# and risk band are known. Customer history uses only labels whose due+30
# horizon precedes the current issue day, never eventual settlement status.
def ar_classification(i,s,m):
    i=i.copy()
    i["horizon_date"]=i.due_date+pd.Timedelta(days=30)
    joined=s.merge(i[["invoice_id","horizon_date"]],on="invoice_id",validate="many_to_one")
    paid=joined[joined.date.le(joined.horizon_date)].groupby("invoice_id").paid.sum()
    i["paid_horizon"]=i.invoice_id.map(paid).fillna(0).astype("int64")
    i["label"]=(i.invoice_amount_local_cents>i.paid_horizon).astype(int)
    check(i.paid_horizon.le(i.invoice_amount_local_cents).all(),"AR: no overpaid horizon","AR_TARGET")
    # Compare independent label to Module 08 full-history output where mature.
    eda=DATA["14_ar_maturity_diagnostic"]
    eda=eda[eda.label_cohort.eq("FULL_HISTORY_DESCRIPTIVE")].set_index("invoice_id")
    obs=i.horizon_date.le(pd.Timestamp(m["historical_end"]))
    check(i.loc[obs,"label"].eq(i.loc[obs,"invoice_id"].map(eda.target_unpaid_at_due_plus_30)).all(),
          "AR label independently reconciles Module 08", "AR_TARGET")
    f=i[["invoice_id","company_id","business_unit_id","customer_id","currency","issue_date"]].copy()
    f["split"]=partition(i.issue_date,m)
    put(f,"invoice_amount_local_cents",i.invoice_amount_local_cents,"invoice at issue","Known at issuance","native cents","ar_invoice")
    put(f,"invoice_amount_issue_brl_cents",np.rint(i.invoice_amount_local_cents.astype(float)*i.invoice_fx_rate).astype("int64"),
        "invoice at issue","Known at issuance; issue-date FX","BRL cents","ar_invoice")
    put(f,"payment_terms_days",(i.due_date-i.issue_date).dt.days,"invoice at issue","Known at issuance","days","ar_invoice")
    for col,v in [("invoice_currency",i.currency),("risk_band_at_issue",i.risk_band_at_issue),("issue_weekday",i.issue_date.dt.dayofweek),("issue_month",i.issue_date.dt.month)]:
        put(f,col,v,"invoice at issue","Known at issuance","category" if col in ["risk_band_at_issue","invoice_currency"] else "numeric","ar_invoice")
    counts=np.zeros(len(i),dtype=int); bad=np.zeros(len(i),dtype=int)
    for _,g in i.groupby("customer_id"):
        history=g[g.horizon_date.le(pd.Timestamp(m["historical_end"]))].sort_values("horizon_date")
        horizons=history.horizon_date.to_numpy(dtype="datetime64[ns]")
        # side=left: exclude same-day outcome, conservative at issuance.
        n=np.searchsorted(horizons,g.issue_date.to_numpy(dtype="datetime64[ns]"),side="left")
        cum=np.r_[0,history.label.to_numpy().cumsum()]
        counts[g.index]=n
        bad[g.index]=cum[n]
    put(f,"prior_matured_invoice_count",counts,"customer matured invoice history","Horizon strictly before issue date","count","ar_invoice")
    put(f,"prior_late_invoice_count",bad,"customer matured invoice history","Horizon strictly before issue date","count","ar_invoice")
    put(f,"prior_late_rate",np.divide(bad,counts,out=np.full(len(i),np.nan),where=counts>0),
        "customer matured invoice history","Horizon strictly before issue date; null if no history","ratio","ar_invoice")
    bound=pd.to_datetime(partition_end(f.split,m))
    mature=i.horizon_date.le(bound)
    y=pd.DataFrame({"invoice_id":i.invoice_id,"issue_date":i.issue_date,"split":f.split,
                    "target_horizon_date":i.horizon_date,"eligible_for_supervised_learning":mature,
                    "target_unpaid_at_due_plus_30":i.label.where(mature).astype("Int64"),
                    "target_unpaid_local_cents":(i.invoice_amount_local_cents-i.paid_horizon).where(mature).astype("Int64")})
    check(y.loc[~mature,"target_unpaid_at_due_plus_30"].isna().all() and
          y.loc[mature,"target_unpaid_at_due_plus_30"].notna().all(),
          "AR: immature or cross-boundary labels excluded", "AR_TARGET")
    check((bad<=counts).all(),"AR: historical rates have valid counts","AR_TARGET")
    # Independent audit of prior-label counts on deterministic sample.
    for j in np.linspace(0,len(i)-1,100,dtype=int):
        hist=i[(i.customer_id==i.loc[j,"customer_id"]) & (i.horizon_date<i.loc[j,"issue_date"])]
        if len(hist)!=counts[j] or hist.label.sum()!=bad[j]: raise RuntimeError("AR history leakage audit failed")
    check(True,"AR: sampled customer history independently audited","AR_TARGET")
    return f,y

# =============================================================================
# 12 - MODEL CONTRACT, COVERAGE AND LEAKAGE CONTROLS
# =============================================================================
def audit(f,y,af,ay,m):
    check(f.origin_date.is_unique and af.invoice_id.is_unique and not y.duplicated(["origin_date","horizon_days"]).any(),
          "Feature/target primary keys unique", "FINAL")
    check(not any(c.startswith("target_") for c in f) and not any(c.startswith("target_") for c in af),
          "No target column in predictor tables", "FINAL")
    check(set(f.split)=={"TRAIN","VALIDATION","TEST"} and set(af.split)==set(f.split),
          "All chronological partitions present", "FINAL")
    check(f.loc[f.warmup_complete,"cash_lag_90d"].notna().all(),"Lag warmup complete","FINAL")
    check(y.loc[y.origin_date.eq(pd.Timestamp(m["historical_end"])),"eligible_for_supervised_learning"].eq(False).all(),
          "Latest origin kept for inference only","FINAL")
    # Explicitly separate numeric/categorical predictors from identifiers.
    meta=pd.DataFrame(DICTIONARY)
    groups=[]
    for h,g in y.groupby("horizon_days"):
        for split,z in g.groupby("split"):
            groups.append(dict(dataset="CASH",horizon_days=h,split=split,rows=len(z),
                               eligible_rows=int(z.eligible_for_supervised_learning.sum()),
                               excluded_rows=int((~z.eligible_for_supervised_learning).sum())))
    for split,z in ay.groupby("split"):
        groups.append(dict(dataset="AR",horizon_days=30,split=split,rows=len(z),
                           eligible_rows=int(z.eligible_for_supervised_learning.sum()),
                           excluded_rows=int((~z.eligible_for_supervised_learning).sum())))
    summary=pd.DataFrame(groups)
    check(summary.eligible_rows.gt(0).all(),"Every model partition has eligible rows","FINAL")
    quality=[]
    for family,table in [("cash_daily",f),("ar_invoice",af)]:
        for c in meta.loc[meta.dataset.eq(family),"feature"]:
            for split,g in table.groupby("split"):
                quality.append(dict(dataset=family,feature=c,split=split,rows=len(g),
                                    nulls=int(g[c].isna().sum()),distinct=int(g[c].nunique())))
    return meta,summary,pd.DataFrame(quality)

# =============================================================================
# 13 - VISUALIZATION: SPLIT ELIGIBILITY AND FEATURE COVERAGE
# =============================================================================
def visualize(folder,summary,f):
    plt.style.use("dark_background")
    fig,axs=plt.subplots(1,2,figsize=(13,5),layout="constrained")
    cash=summary[summary.dataset.eq("CASH")].pivot(index="horizon_days",columns="split",values="eligible_rows")
    cash[["TRAIN","VALIDATION","TEST"]].plot.bar(ax=axs[0],color=["#38bdf8","#8274f9","#14b8a6"],rot=0)
    axs[0].set(title="Eligible cash forecast origins",xlabel="Calendar horizon (days)",ylabel="Rows")
    a=summary[summary.dataset.eq("AR")].set_index("split").loc[["TRAIN","VALIDATION","TEST"]]
    axs[1].bar(a.index,a.eligible_rows,color="#38bdf8",label="Eligible")
    axs[1].bar(a.index,a.excluded_rows,bottom=a.eligible_rows,color="#64748b",label="Censored / boundary")
    axs[1].set(title="Invoice risk classification cohorts",ylabel="Invoices")
    axs[1].legend()
    fig.suptitle("Corporate Cash Flow | Point-in-time feature engineering",fontsize=15)
    path=folder/"feature_engineering_coverage.png"
    fig.savefig(path,dpi=160,bbox_inches="tight",facecolor=fig.get_facecolor())
    if SHOW_PLOTS: plt.show()
    plt.close(fig)
    return path

# =============================================================================
# 14 - EXPORT VERSIONED DATASETS AND MANIFEST
# =============================================================================
def export(m,f,y,af,ay,meta,summary,quality):
    global OUTPUT_DIR
    OUTPUT_DIR=ROOT/"OUTPUT"/"REPORTS"/"FEATURE_ENGINEERING"/f"FEATURE_{RUN_ID}"
    OUTPUT_DIR.mkdir(parents=True,exist_ok=False)
    tables={
        "01_cash_daily_features.csv":f,
        "02_cash_forward_targets.csv":y,
        "03_ar_invoice_features.csv":af,
        "04_ar_invoice_targets.csv":ay,
        "05_feature_dictionary.csv":meta,
        "06_training_partition_summary.csv":summary,
        "07_feature_quality_by_split.csv":quality,
        "08_latest_cash_inference_features.csv":f.tail(1),
        "09_feature_validation_controls.csv":pd.DataFrame(CHECKS),
    }
    files=[]
    for name,d in tables.items():
        p=OUTPUT_DIR/name
        d.to_csv(p,index=False,encoding="utf-8-sig",date_format="%Y-%m-%d")
        files.append(dict(file=name,rows=len(d),sha256=sha(p)))
        report(f"[SAVED] {name:<42} {len(d):>8,} rows")
    p=visualize(OUTPUT_DIR,summary,f)
    files.append(dict(file=p.name,sha256=sha(p),type="VISUAL"))
    keys=["eda_run","eda_manifest_sha256","kpi_run","kpi_manifest_sha256","position_run",
          "position_manifest_sha256","cashflow_run","cashflow_manifest_sha256","process_run",
          "process_manifest_sha256","reconciliation_run","reconciliation_manifest_sha256",
          "historical_start","historical_end","train_end","validation_end"]
    manifest={k:m[k] for k in keys}
    manifest.update(module="09_FEATURE_ENGINEERING",version="1.0.0",feature_run_id=RUN_ID,status="COMPLETE",
        reporting_currency="BRL",monetary_unit="integer cents",horizons_days=list(HORIZONS),
        predictor_grain="consolidated group x EOD origin; AR invoice at issuance",
        controls_passed=len(CHECKS),files=files,
        cash_feature_columns=meta.loc[meta.dataset.eq("cash_daily"),"feature"].tolist(),
        ar_feature_columns=meta.loc[meta.dataset.eq("ar_invoice"),"feature"].tolist(),
        ar_categorical_predictors=["risk_band_at_issue","invoice_currency"],
        limitations=["Synthetic data; no external macro or market inputs.",
          "Cash features are consolidated Group only; AR retains entity IDs.",
          "Cash targets are rolling-origin overlapping horizons; do not randomize.",
          "AP/AR due schedules are outstanding contractual face at issue FX, not forecasts.",
          "Budget prorated across calendar days; incomplete horizon is null.",
          "No imputation, scaling or feature selection; fit those on training only.",
          "No historical credit-facility availability used: only cutoff snapshot is authoritative.",
          "AR outcome is collection delay, not probability of default."])
    (OUTPUT_DIR/"feature_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")

# =============================================================================
# 15 - MAIN EXECUTION AND LOG
# =============================================================================
def main():
    report("="*90)
    report("CORPORATE CASH FLOW & PREDICTIVE ANALYTICS")
    report("09 - FEATURE ENGINEERING")
    report("="*90)
    m=discover()
    base=daily_base(m)
    ar,i,s=invoice_book("AR",base.index)
    ap,_,_=invoice_book("AP",base.index)
    budget=budget_features(base.index)
    f=daily_features(base,ar,ap,budget,m)
    y=cash_targets(base,m)
    af,ay=ar_classification(i,s,m)
    meta,summary,quality=audit(f,y,af,ay,m)
    export(m,f,y,af,ay,meta,summary,quality)
    report("\n"+"="*90)
    report("09 - FEATURE ENGINEERING | COMPLETE")
    report(f"Cash origin rows            : {len(f):,}")
    report(f"Cash predictor count        : {(meta.dataset=='cash_daily').sum():,}")
    report(f"Cash target/horizon rows    : {len(y):,}")
    report(f"AR invoice feature rows     : {len(af):,}")
    report(f"AR predictor count          : {(meta.dataset=='ar_invoice').sum():,}")
    report("\nEligible supervised rows by horizon and split:")
    report(summary.to_string(index=False))
    report(f"Passed controls             : {len(CHECKS)}")
    report("Critical failures           : 0")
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
        log_dir=ROOT/"LOGS"
        if log_dir.is_dir():
            (log_dir/f"09_FEATURE_ENGINEERING_{RUN_ID}.log").write_text("\n".join(LOG),encoding="utf-8")
