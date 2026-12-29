# -*- coding: utf-8 -*-
"""
PROJECT : Corporate Cash Flow & Predictive Analytics
MODULE  : 14 - PUBLICATION PACKAGE
AUTHOR  : Maxine Garcez, MBA
CONTEXT : MBA Data Science & Analytics | USP/ESALQ
VERSION : 1.0.0

PURPOSE
-------
Prepare three independent, reviewable publication packages from the validated
Module 13 dashboard and its exact Module 12 stress-testing source.
All figures are derived from synthetic financial/accounting data in BRL/USD.
No external macroeconomic inputs, account credentials, or automatic uploads.
"""

# =============================================================================
# 01 - LIBRARIES
# =============================================================================
from pathlib import Path
from datetime import datetime
import hashlib
import json
import os
import re
import shutil
import time
import tokenize
import io
import ast
import textwrap
import importlib.metadata as metadata

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =============================================================================
# 02 - PROJECT CONFIGURATION
# =============================================================================
ROOT = Path(os.environ.get("CASHFLOW_PROJECT_ROOT",
    str(Path(__file__).resolve().parents[1])))
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
RELEASE = "RELEASE_" + RUN_ID
AUTHOR = "Maxine Garcez, MBA"
PROJECT = "Corporate Cash Flow & Predictive Analytics"
COMPANY = os.environ.get("CASHFLOW_COMPANY_NAME", "").strip()
PUBLIC_URL = os.environ.get("CASHFLOW_PUBLIC_URL", "").strip()
DASHBOARD_OVERRIDE = os.environ.get("CASHFLOW_DASHBOARD_RUN", "").strip()
CHANNELS = ("GITHUB", "LINKEDIN", "INSTAGRAM")
HORIZONS = [7, 30, 91]
T0 = time.perf_counter()
CHECKS = []
BG, FG, MUTED = "#091322", "#F4F7FC", "#A9BAD0"
CYAN, PURPLE, BLUE, AMBER = "#39D6E9", "#B29CFF", "#638FFA", "#FFCA75"

# =============================================================================
# 03 - CONTROL AND TRACEABILITY FUNCTIONS
# =============================================================================
def check(condition, message):
    """Fail closed when an upstream contract or publication control is invalid."""
    ok = bool(condition)
    CHECKS.append({"control": message, "status": "PASS" if ok else "FAIL"})
    print(f"[{'PASS' if ok else 'FAIL'}] {message}", flush=True)
    if not ok:
        raise RuntimeError(message)

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")

def verify(folder, manifest, required):
    names = [f["file"] for f in manifest["files"]]
    check(len(names) == len(set(names)) and set(required) <= set(names),
          "Manifest has unique names and all required files")
    for file in manifest["files"]:
        name = file["file"]
        check(Path(name).name == name and "/" not in name and "\\" not in name,
              f"Safe manifest entry: {name}")
        p = folder / name
        check(p.is_file() and sha(p) == file["sha256"], f"{name}: SHA-256 verified")

# =============================================================================
# 04 - DISCOVER APPROVED DASHBOARD AND EXACT STRESS SOURCE
# =============================================================================
TABLES = [
    "04_kpis_annual.csv", "06_treasury_snapshot.csv",
    "07_cash_forward_forecast.csv", "08_liquidity_scenario_risk.csv",
    "09_interval_coverage.csv", "12_cash_backtest_summary.csv",
    "13_ar_test_metrics.csv", "15_dashboard_validation_controls.csv"
]
CHARTS = [
    "liquidity_scenario_distributions.png",
    "liquidity_percentiles_and_buffer.png",
    "cash_sensitivity_tornado.png",
    "holdout_interval_coverage.png",
    "monte_carlo_risk_matrix.png",
    "liquidity_stress_scenarios.png",
    "regression_stress_testing.png"
]

def discover():
    base = ROOT / "OUTPUT" / "REPORTS" / "TREASURY_FPA_DASHBOARD"
    candidates = sorted(base.glob("DASHBOARD_*"), reverse=True)
    if DASHBOARD_OVERRIDE:
        check(re.fullmatch(r"DASHBOARD_\d{8}_\d{6}_\d{6}", DASHBOARD_OVERRIDE),
              "Explicit dashboard run name is safe")
        candidates = [base / DASHBOARD_OVERRIDE]
    folder = next((p for p in candidates if (p / "dashboard_manifest.json").is_file()), None)
    check(folder is not None, "Completed dashboard manifest found")
    mp = folder / "dashboard_manifest.json"
    m = json.loads(mp.read_text(encoding="utf-8"))
    check(m["module"] == "13_TREASURY_FPA_DASHBOARD" and m["version"] == "1.1.0"
          and m["status"] == "COMPLETE" and folder.name == "DASHBOARD_" + m["dashboard_run_id"],
          "Approved Module 13 V2 identity")
    check(m["reporting_currency"] == "BRL" and m["monetary_unit"] == "integer cents",
          "BRL reporting and integer-cent contract")
    verify(folder, m, TABLES + ["treasury_fpa_dashboard.html"])
    controls = pd.read_csv(folder / TABLES[-1])
    check(len(controls) == m["controls_passed"] and controls.status.eq("PASS").all(),
          "All Module 13 controls passed")
    stress_run = m["stress_run"]
    check(re.fullmatch(r"STRESS_\d{8}_\d{6}_\d{6}", stress_run), "Safe linked stress run")
    stress = ROOT / "OUTPUT" / "REPORTS" / "MONTE_CARLO_LIQUIDITY_STRESS_TESTING" / stress_run
    sp = stress / "stress_manifest.json"
    check(sp.is_file() and sha(sp) == m["stress_manifest_sha256"], "Exact Module 12 lineage")
    sm = json.loads(sp.read_text(encoding="utf-8"))
    check(sm["version"] == "2.0.0" and sm["status"] == "COMPLETE"
          and sm["module"] == "12_MONTE_CARLO_LIQUIDITY_STRESS_TESTING"
          and stress_run == "STRESS_" + sm["stress_run_id"], "Approved Module 12 V2 identity")
    verify(stress, sm, CHARTS)
    return folder, m, stress, sm

# =============================================================================
# 05 - EXTRACT CONSOLIDATED, PUBLICATION-SAFE RESULTS
# =============================================================================
def extract(folder, m, sm):
    def read(name):
        return pd.read_csv(folder / name)
    def group(d):
        return d[(d.scope_type == "CONSOLIDATED") & (d.scope_id == "GROUP")]
    k = group(read(TABLES[0]))
    k = k[k.period_end.eq(m["historical_end"])]
    t = group(read(TABLES[1]))
    f = read(TABLES[2]).sort_values("horizon_days")
    r = read(TABLES[3])
    c = read(TABLES[4]).sort_values("horizon_days")
    b = read(TABLES[5]).sort_values("horizon_days")
    a = read(TABLES[6])
    a = a[a.model_role.eq("CHAMPION")]
    check(len(k) == len(t) == len(a) == 1, "Unique group metrics and AR champion")
    k, t, a = k.iloc[0], t.iloc[0], a.iloc[0]
    check(k.cash_brl_cents == t.d0_cash_brl_cents, "Group closing cash reconciles")
    check(all(d.horizon_days.tolist() == HORIZONS for d in (f, c, b)), "Three forecast horizons")
    check(len(r) == 12 and not r.duplicated(["horizon_days","scenario"]).any()
          and set(r.scenario) == {"OPTIMISTIC","BASE","PESSIMISTIC","SEVERE"}, "Complete risk grid")
    check(r.simulations.eq(sm["draws_per_scenario_horizon"]).all(), "Simulation counts agree")
    check(c.observed_coverage.between(0, 1).all() and c.nominal_coverage.between(0, 1).all(),
          "Coverage metrics valid")
    check(np.isfinite(b.test_relative_mae).all() and (b.test_relative_mae >= 0).all(),
          "Holdout relative MAE valid")
    check(np.allclose(b.reduction_vs_naive_pct, 100 * (1-b.test_relative_mae), atol=0.02),
          "MAE reductions reconcile to naive baseline")
    check(0 <= a.roc_auc <= 1 and 0 <= a.brier <= 1 and 0 <= a.pr_auc_average_precision <= 1,
          "AR probabilities evaluated with valid metrics")
    severe = r[(r.horizon_days == 91) & (r.scenario == "SEVERE")].iloc[0]
    money = lambda x: float(x) / 100_000_000
    s = dict(cutoff=m["historical_end"], start=m["historical_start"],
             cash=money(k.cash_brl_cents), ocf=money(k.operating_cash_flow_brl_cents),
             fcf=money(k.free_cash_flow_proxy_brl_cents), floor=money(t.minimum_cash_floor_brl_cents),
             roc=float(a.roc_auc), ap=float(a.pr_auc_average_precision), brier=float(a.brier),
             ar_algorithm=str(a.algorithm), draws=int(r.simulations.sum()),
             severe_p05=money(severe.p05_closing_cash_brl_cents),
             severe_breach=float(severe.floor_breach_probability),
             reductions=b.reduction_vs_naive_pct.astype(float).tolist(),
             coverage=(100*c.observed_coverage).tolist(),
             nominal=(100*c.nominal_coverage).tolist(),
             algorithms=b.algorithm.tolist(), forecast=[money(x) for x in f.predicted_closing_cash_brl_cents])
    check(all(np.isfinite(x) for x in [s["cash"],s["ocf"],s["fcf"],s["floor"],s["severe_p05"]]),
          "Publication monetary metrics finite")
    return s, r, b, c

# =============================================================================
# 06 - SOURCE CODE EXPORT AND PERSONAL PATH REDACTION
# =============================================================================
# Copy only explicitly selected scripts. Replace root string literals rather
# than publishing the local Windows username or academic folder structure.
# Unknown absolute paths or secret-like literal assignments require review.
def portable_source(src):
    root = str(ROOT).replace("/", "\\").casefold()
    tokens = []
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.STRING:
            try:
                value = ast.literal_eval(tok.string)
            except Exception:
                value = None
            if isinstance(value, str) and value.replace("/", "\\").casefold().rstrip("\\") == root.rstrip("\\"):
                tok = tok._replace(string="str(Path(__file__).resolve().parents[1])")
        tokens.append(tok)
    result = tokenize.untokenize(tokens)
    # Absolute local path in comments or remaining literals is not exported.
    if re.search(r"(?i)[A-Z]:[\\/]+(?:Users|MAXINE|Documents|DATA|HD Documentos)\b", result):
        raise ValueError("Unresolved private/local absolute path")
    if re.search(r'(?im)^\s*(?:[\w]*API_KEY|[\w]*PASSWORD|[\w]*SECRET|[\w]*TOKEN)\s*=\s*["\'][^"\']+["\']',result):
        raise ValueError("Potential credential literal; manual review required")
    compile(result, "<portable_publication_source>", "exec")
    return result

def export_scripts(dest):
    # Prefer corrected versions, never silently publish both implementations.
    inventory = []
    scripts = ROOT / "SCRIPTS"
    for n in range(15):
        choices = sorted(scripts.glob(f"{n:02d}_*.py"))
        choices = [p for p in choices if re.fullmatch(r"\d{2}_[A-Za-z0-9_]+\.py", p.name)]
        if n in (12, 13):
            preferred = [p for p in choices if p.stem.endswith("_V2")]
            if preferred:
                choices = preferred
        if n == 14:
            choices = [Path(__file__)]
        if len(choices) != 1:
            inventory.append(dict(module=n, file="", status="REVIEW", note="Missing or ambiguous source version"))
            continue
        p = choices[0]
        try:
            raw = p.read_text(encoding="utf-8-sig")
            if n in (12, 13) and (("2.0.0" if n == 12 else "1.1.0") not in raw):
                raise ValueError("Expected corrected module version not identified")
            content = portable_source(raw)
            write(dest / "SCRIPTS" / p.name, content)
            inventory.append(dict(module=n,file=p.name,status="EXPORTED",note="Root made portable; review before push"))
        except (ValueError, SyntaxError, tokenize.TokenError, OSError) as exc:
            inventory.append(dict(module=n,file=p.name,status="REVIEW",note=type(exc).__name__))
    pd.DataFrame(inventory).to_csv(dest / "source_inventory.csv", index=False)
    libs = ["numpy","pandas","scipy","statsmodels","scikit-learn","matplotlib","seaborn","plotly","joblib","openpyxl"]
    pins = []
    for lib in libs:
        try:
            pins.append(f"{lib}=={metadata.version(lib)}")
        except metadata.PackageNotFoundError:
            pass
    write(dest / "requirements.txt", "\n".join(pins)+"\n")
    return inventory

# =============================================================================
# 07 - GITHUB AND STATIC HOSTING PACKAGE
# =============================================================================
def github(dest, source, stress, m, s):
    docs = dest / "docs"
    docs.mkdir(parents=True)
    html = source / "treasury_fpa_dashboard.html"
    # Preserve the standalone dashboard byte for byte.
    check('id="payload"' in html.read_text(encoding="utf-8"), "Standalone dashboard payload present")
    shutil.copy2(html, docs / "index.html")
    check(sha(html) == sha(docs / "index.html"), "Hosted dashboard identical to validated HTML")
    write(docs / ".nojekyll", "")
    write(dest / "netlify.toml", '[build]\npublish = "docs"\n')
    for name in [TABLES[i] for i in (2,3,4,5,6)]:
        p = dest / "results" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, p)
    for name in CHARTS:
        p = dest / "figures" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(stress / name, p)
    inventory = export_scripts(dest)
    status = sum(x["status"] == "EXPORTED" for x in inventory)
    table = "\n".join(f"| {h} days | {alg} | {gain:.2f}% | {cov:.2f}% |"
                      for h,alg,gain,cov in zip(HORIZONS,s["algorithms"],s["reductions"],s["coverage"]))
    link = f"[Live dashboard]({PUBLIC_URL})" if PUBLIC_URL else "Live deployment pending; open docs/index.html locally."
    write(dest / "README.md", f"""# {PROJECT}

**Author:** {AUTHOR} | MBA Data Science & Analytics — USP/ESALQ

{link}

An end-to-end treasury and FP&A research prototype using entirely synthetic
corporate accounting and financial data in BRL/USD, without macroeconomic inputs.

## Architecture
Synthetic ERP and bank data → quality validation → financial engineering →
bank reconciliation → direct cash flow → daily cash position → financial KPIs →
EDA → feature engineering → predictive modeling → chronological holdout →
Monte Carlo liquidity stress testing → interactive dashboard → publication.

## Results (synthetic)
Historical window: {s['start']} to {s['cutoff']}.
Consolidated closing cash: R$ {s['cash']:.2f} million.
Annual operating cash flow: R$ {s['ocf']:.2f} million.
Cash forecast performance: untouched 2025 holdout, reduction in MAE relative
to the naive baseline (not an accuracy percentage).

| Horizon | Champion | MAE reduction | Empirical interval coverage |
|---|---|---:|---:|
{table}

AR risk champion: {s['ar_algorithm']}; holdout ROC-AUC {s['roc']:.4f},
average precision {s['ap']:.4f}, Brier score {s['brier']:.4f}.

Monte Carlo: {s['draws']:,} conditional endpoint draws across the scenario/horizon grid.
Severe 91-day closing cash P05: R$ {s['severe_p05']:.2f} million;
origin liquidity floor: R$ {s['floor']:.2f} million.

## Limitations
- Synthetic results are not evidence of real-world financial performance.
- Forecast horizons are independent endpoints, not a continuous cash path.
- Scenario stresses are assumptions, not predicted event probabilities.
- Empirical coverage is below nominal where indicated; simulated probabilities
  are not calibrated guarantees and are not intraperiod breach probabilities.
- Regression stress experiment is an accounting sensitivity, not causal inference.
- AR discrimination is distinct from cash forecasting accuracy.

## Repository contents
- docs/index.html: standalone offline dashboard (includes synthetic data).
- results/: curated model and liquidity summary tables.
- figures/: seven audited stress-testing visualizations.
- SCRIPTS/: {status}/15 source modules exported with portable root where possible.
- source_inventory.csv: omitted/ambiguous files require manual review.
- requirements.txt: selected installed dependency versions, not a full lockfile.

See DEPLOYMENT.md for local and public hosting instructions. Raw data, model
binaries, logs and machine-specific configuration are not included. The source
snapshot is for review; clean-environment reproducibility is not yet certified.
""")
    write(dest / "DEPLOYMENT.md", """# Deployment and review

1. Inspect docs/index.html, source_inventory.csv, all source files and synthetic
   data before making them public. No upload or publication has been performed.
2. Netlify manual deployment: drag the **docs** folder into the manual deploy
   interface. Its index.html is the landing page.
3. GitHub: upload this release's CONTENTS to a repository root, then enable
   GitHub Pages from the selected branch and /docs folder (if available).
4. Optionally connect the repository to Netlify; netlify.toml publishes docs.
5. Test the hosted URL and filters, then add the live URL to social captions.

For local viewing, double-click docs/index.html. No Plotly account or Python
server is required. Source scripts expect the original project architecture
(CONFIG, DATA/RAW, DATA/PROCESSED, OUTPUT/REPORTS, LOGS, SCRIPTS and any
additional folders declared by the environment check). Review source inventory
and dependencies before executing modules in order. No automated public release.
""")
    write(dest / ".gitignore", "DATA/\nOUTPUT/\nLOGS/\nCONFIG/\n*.joblib\n.env\n__pycache__/\n")
    return status

# =============================================================================
# 08 - LINKEDIN EXECUTIVE COMMUNICATION
# =============================================================================
def linkedin(dest, source, stress, s):
    gains = s["reductions"]
    link = f"\nInteractive dashboard: {PUBLIC_URL}\n" if PUBLIC_URL else ""
    write(dest / "linkedin_post_EN.txt", f"""Corporate Cash Flow & Predictive Analytics | Treasury meets Data Science

A traditional cash flow statement explains where cash went. Predictive treasury asks where liquidity could become constrained, when, and why.

I developed an end-to-end Treasury and FP&A analytics prototype integrating synthetic financial and accounting data, direct-method cash flow, multi-bank daily liquidity, Actual vs. Budget, financial KPIs, machine learning and conditional liquidity stress testing.

The consolidated historical closing cash was R$ {s['cash']:.2f} million. On the independent 2025 holdout, the cash forecasting champions reduced MAE relative to a naive baseline by:
• 7 days: {gains[0]:.2f}%
• 30 days: {gains[1]:.2f}%
• 13 weeks: {gains[2]:.2f}%

The accounts receivable risk classifier achieved ROC-AUC {s['roc']:.3f} and the liquidity framework generated {s['draws']:,} conditional Monte Carlo draws.

Importantly, interval coverage was {s['coverage'][0]:.1f}%, {s['coverage'][1]:.1f}% and {s['coverage'][2]:.1f}% across the three horizons, against nominal coverage of {s['nominal'][0]:.0f}%. Model uncertainty matters just as much as point forecast improvement.

All results are synthetic, not a live corporate deployment. Scenario estimates are conditional, not calibrated probabilities of real-world distress.
{link}
#Treasury #FPandA #CashFlow #PredictiveAnalytics #DataScience #LiquidityRisk #Python
""")
    for name in ["monte_carlo_risk_matrix.png","liquidity_stress_scenarios.png","regression_stress_testing.png"]:
        shutil.copy2(stress / name, dest / name)
    write(dest / "POSTING_GUIDE.txt", "Review the draft and figures. Add the live dashboard link after deployment if not already set. Publish manually.\n")

# =============================================================================
# 09 - INSTAGRAM CAROUSEL: EIGHT 1080 x 1350 GRAPHIC CARDS
# =============================================================================
def pt(x, digits=1):
    return f"{x:,.{digits}f}".replace(",", "_").replace(".", ",").replace("_", ".")

def instagram(dest, s, r):
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":FG,"axes.labelcolor":FG,
                         "xtick.color":MUTED,"ytick.color":MUTED,"axes.edgecolor":MUTED})
    def card(i, title, subtitle):
        f = plt.figure(figsize=(10.8,13.5), dpi=100, facecolor=BG)
        f.text(.08,.94, COMPANY or "TREASURY  /  DATA SCIENCE", fontsize=15,color=CYAN,weight="bold")
        f.text(.08,.86,title,fontsize=34,weight="bold",va="top",linespacing=1.13)
        f.text(.08,.70,textwrap.fill(subtitle,48),fontsize=18,color=MUTED,va="top",linespacing=1.45)
        f.text(.08,.065,"DADOS SINTÉTICOS  •  PROTÓTIPO ANALÍTICO",fontsize=12,color=MUTED)
        f.text(.92,.065,f"{i:02d} / 08",ha="right",fontsize=12,color=CYAN)
        return f
    def big(f, value, caption, y=.48):
        f.text(.08,y,value,fontsize=48,color=CYAN,weight="bold")
        f.text(.08,y-.072,textwrap.fill(caption,48),fontsize=20,color=FG,va="top")
    def chart(f, values, labels, limit=None, ref=None, percent=False, fmt=None):
        ax=f.add_axes([.13,.22,.74,.34],facecolor=BG)
        bars=ax.bar(labels,values,color=[CYAN,BLUE,PURPLE,AMBER][:len(values)],width=.55)
        if limit: ax.set_ylim(min(0, min(values)*1.2),limit)
        if ref is not None: ax.axhline(ref,color=AMBER,linestyle="--",linewidth=2)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.grid(axis="y",alpha=.13); ax.set_axisbelow(True)
        ax.tick_params(axis="both",labelsize=15,length=0)
        for b,v in zip(bars,values):
            label=fmt(v) if fmt else pt(v)+("%" if percent else "")
            ax.annotate(label,(b.get_x()+b.get_width()/2,v),xytext=(0,8),
                        textcoords="offset points",ha="center",fontsize=16,color=FG,weight="bold")
    def save(f,i):
        f.savefig(dest/f"{i:02d}_carousel.png",dpi=100,facecolor=BG)
        plt.close(f)
    f=card(1,"Fluxo de caixa\npreditivo","Como transformar dados financeiros em inteligência de tesouraria.")
    big(f,"13 semanas","Horizonte de planejamento de liquidez.",.46)
    f.text(.08,.20,"Corporate Cash Flow\n& Predictive Analytics",fontsize=25,color=PURPLE,weight="bold")
    save(f,1)
    f=card(2,"Do controle\nà previsão","Integração da posição de caixa, contabilidade, orçamento e previsão financeira.")
    for j,line in enumerate(["ERP e bancos","Conciliação e fluxo direto","Indicadores financeiros","Machine learning","Simulação e decisões"]):
        f.text(.10,.56-j*.081,line,fontsize=23,color=[FG,FG,CYAN,FG,PURPLE][j],weight="bold")
    save(f,2)
    f=card(3,"Liquidez\nconsolidada","Posição histórica reconciliada em BRL, incluindo contas em USD.")
    big(f,"R$ "+pt(s["cash"],2)+" mi","Saldo final em "+s["cutoff"]+".")
    f.text(.08,.24,"R$ "+pt(s["ocf"],2)+" mi",fontsize=30,color=PURPLE,weight="bold")
    f.text(.08,.19,"Geração operacional de caixa anual",fontsize=17)
    save(f,3)
    f=card(4,"A previsão\nfoi testada","Redução do erro absoluto médio (MAE) frente ao modelo ingênuo. Teste de 2025.")
    chart(f,s["reductions"],["7 dias","30 dias","91 dias"],max(100,max(s["reductions"])*1.25),percent=True)
    f.text(.08,.13,"Redução de erro ≠ percentual de acurácia.",fontsize=16,color=MUTED)
    save(f,4)
    f=card(5,"Risco de\nrecebimento","Classificação de risco de recebíveis no conjunto de teste.")
    big(f,pt(s["roc"],3),"ROC-AUC • poder de discriminação")
    f.text(.08,.24,"Brier: "+pt(s["brier"],3),fontsize=27,color=PURPLE,weight="bold")
    f.text(.08,.18,"Quanto menor o Brier, melhor.",fontsize=17,color=MUTED)
    save(f,5)
    f=card(6,"Monte Carlo\ne cenários","Simulações condicionais quantificam resultados sob hipóteses de estresse.")
    big(f,pt(s["draws"],0),"Simulações em diferentes cenários e horizontes.")
    f.text(.08,.25,"R$ "+pt(s["severe_p05"],2)+" mi",fontsize=28,color=PURPLE,weight="bold")
    f.text(.08,.19,"P05 de caixa final • cenário severo / 91 dias",fontsize=15,color=MUTED)
    save(f,6)
    f=card(7,"Incerteza\ntambém importa","Cobertura empírica dos intervalos no teste de 2025. Linha: referência nominal.")
    nominal=s["nominal"][0]
    if np.allclose(s["nominal"],nominal):
        chart(f,s["coverage"],["7 dias","30 dias","91 dias"],110,ref=nominal,percent=True)
        f.text(.08,.13,"Cobertura nominal: "+pt(nominal,0)+"%.",fontsize=16,color=AMBER)
    else:
        chart(f,s["coverage"],["7 dias","30 dias","91 dias"],110,percent=True)
        f.text(.08,.13,"Nominais: "+", ".join(pt(x,0)+"%" for x in s["nominal"]),fontsize=16,color=AMBER)
    save(f,7)
    f=card(8,"Tesouraria\ninteligente","Antecipar riscos de caixa, medir incerteza e apoiar decisões financeiras.")
    f.text(.08,.49,"Controle.\nPrevisão.\nGestão de risco.",fontsize=35,color=CYAN,weight="bold",linespacing=1.35,va="top")
    f.text(.08,.22,"Explore o dashboard interativo.",fontsize=20,color=PURPLE,weight="bold")
    f.text(.08,.16,"Resultados ilustrativos; não são garantia de desempenho.",fontsize=13,color=MUTED)
    save(f,8)
    write(dest / "instagram_caption_PT_BR.txt",f"""O fluxo de caixa tradicional explica para onde o dinheiro foi. A tesouraria preditiva busca antecipar onde ele pode faltar, quando e por quê.

Neste projeto de Corporate Cash Flow & Predictive Analytics, integramos contabilidade, finanças, conciliação bancária, indicadores, Machine Learning e simulação de Monte Carlo para estudar a liquidez corporativa.

No teste de 2025, os modelos reduziram o erro de previsão frente ao baseline ingênuo nos horizontes de 7, 30 e 91 dias. Também avaliamos risco de recebíveis e a cobertura real dos intervalos — porque entender a incerteza é tão importante quanto prever.

Dados inteiramente sintéticos. Cenários ilustrativos, não garantias de desempenho.
{("Dashboard: "+PUBLIC_URL) if PUBLIC_URL else "Conheça o projeto e seu dashboard interativo."}

#Tesouraria #FluxoDeCaixa #FPandA #DataScience #MachineLearning #GestaoFinanceira #RiscoDeLiquidez
""")
    write(dest / "POSTING_GUIDE.txt","Review brand, caption and all eight images. Upload 01 through 08 in order. "
          "Add the approved dashboard link to the company profile or caption as appropriate. No automatic publishing.\n")

# =============================================================================
# 10 - RELEASE VALIDATION AND MANIFEST
# =============================================================================
def main():
    print("="*90+"\n"+PROJECT.upper()+"\n14 - PUBLICATION PACKAGE\n"+"="*90)
    source, m, stress, sm = discover()
    s,r,b,c = extract(source,m,sm)
    public = ROOT / "PUBLICATION"
    paths = {k:public/k/RELEASE for k in CHANNELS}
    for p in paths.values():
        p.mkdir(parents=True,exist_ok=False)
        write(p / "REVIEW_REQUIRED.txt","Draft package. Review all files prior to public release.\n")
    count = github(paths["GITHUB"],source,stress,m,s)
    linkedin(paths["LINKEDIN"],source,stress,s)
    instagram(paths["INSTAGRAM"],s,r)
    check(len(list(paths["INSTAGRAM"].glob("*_carousel.png")))==8,"Eight carousel cards exported")
    for p in paths["INSTAGRAM"].glob("*_carousel.png"):
        pixels=plt.imread(p)
        check(pixels.shape[:2]==(1350,1080),f"{p.name}: 1080 x 1350 pixels")
    check((paths["GITHUB"]/"docs"/"index.html").is_file(),"Static site ready")
    for channel,p in paths.items():
        files=[dict(file=q.relative_to(p).as_posix(),sha256=sha(q),bytes=q.stat().st_size)
               for q in sorted(p.rglob("*")) if q.is_file()]
        manifest=dict(module="14_PUBLICATION_PACKAGE",version="1.0.0",status="READY_FOR_REVIEW",
                      channel=channel,release=RELEASE,dashboard_run=source.name,
                      dashboard_manifest_sha256=sha(source/"dashboard_manifest.json"),
                      stress_run=stress.name,synthetic_data=True,automatically_published=False,files=files)
        write(p/"publication_manifest.json",json.dumps(manifest,indent=2))
    print("\n"+"="*90+"\n14 - PUBLICATION PACKAGE | COMPLETE (DRAFTS ONLY)")
    for channel,p in paths.items():
        print(f"{channel:<12}: {p}")
    print(f"Source modules exported      : {count}/15 (review source_inventory.csv)")
    print("Instagram carousel           : 8 cards")
    print(f"Validation controls          : {len(CHECKS)}")
    print("Automatic publications       : 0")
    print(f"Netlify upload folder        : {paths['GITHUB']/'docs'}")
    print(f"Execution seconds            : {time.perf_counter()-T0:.2f}")
    print("="*90)

if __name__ == "__main__":
    main()
