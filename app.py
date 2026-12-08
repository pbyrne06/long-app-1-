"""
ALPHA MATRIX  |  ACCT 3343 Long Analysis App
Forensic & valuation analytics with a point-in-time backtest lab.
Reads: universe.csv, history.csv, prices.csv.gz, data_manifest.json  (all produced by build_data.py)
"""
import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from matplotlib.colors import LinearSegmentedColormap

import scoring as sc

st.set_page_config(page_title="Alpha Matrix | ACCT 3343", page_icon="◆", layout="wide",
                   initial_sidebar_state="expanded")

# =============================================================== DESIGN SYSTEM
BLUE, CYAN, VIOLET = "#2F7BFF", "#19D3FF", "#7C5CFF"
RED, GREEN, AMBER, MUTED, GRID = "#FF4D6A", "#22D39A", "#FFB020", "#8A97B8", "#141C33"
RISK_SCALE = [[0, CYAN], [0.5, "#4B45C9"], [1, RED]]
RISK_CMAP = LinearSegmentedColormap.from_list("risk", ["#0F4D38", "#7A5A10", "#A3213A"])
GOOD_CMAP = LinearSegmentedColormap.from_list("good", ["#A3213A", "#7A5A10", "#0F4D38"])

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');
html, body, [class*="css"], .stApp {font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif;}
.stApp {background: radial-gradient(1200px 520px at 78% -10%, rgba(47,123,255,0.14), transparent 60%), #05070D;}
.block-container {padding-top: 1.1rem; max-width: 1480px;}
header[data-testid="stHeader"] {background: transparent;}
[data-testid="stSidebar"] {background: #080C16; border-right: 1px solid #141C33;}
h1, h2, h3, h4 {letter-spacing: -0.02em; color: #E6ECFA;}
p, li, label, span {color: #C7D2EA;}

/* top bar */
.topbar {display:flex; justify-content:space-between; align-items:center; padding: 6px 0 14px 0; border-bottom: 1px solid #141C33;}
.brand {display:flex; align-items:center; gap:12px;}
.mark {width:14px; height:14px; background: linear-gradient(135deg, #19D3FF, #2F7BFF); transform: rotate(45deg);
       box-shadow: 0 0 14px rgba(47,123,255,0.9); display:inline-block;}
.bname {font-weight:800; letter-spacing:0.22em; font-size:0.95rem; color:#F1F5FF;}
.bsub {color:#6F7C9E; font-size:0.78rem; letter-spacing:0.04em; margin-left:6px;}
.chip {font-family:'JetBrains Mono', monospace; font-size:0.72rem; color:#8FB4FF; border:1px solid #1E2C52;
       background: rgba(47,123,255,0.08); padding: 5px 10px; border-radius: 3px;}
.chip.bad {color:#FF8DA0; border-color:#5A1F2C; background: rgba(255,77,106,0.08);}

/* hero */
.hero {padding: 26px 0 8px 0;}
.eyebrow {font-family:'JetBrains Mono', monospace; font-size:0.72rem; letter-spacing:0.18em; text-transform:uppercase; color:#2F7BFF;}
.hero h1 {font-size: 2.35rem; font-weight: 800; line-height: 1.12; margin: 8px 0 8px 0; color:#F4F7FF; max-width: 900px;}
.hero h1 span {color:#2F7BFF;}
.hero p {color:#8A97B8; max-width: 820px; font-size: 1.0rem; margin:0;}

/* KPI cards */
.kpi {background: linear-gradient(180deg, #0B1020, #080C18); border:1px solid #1A2440; border-radius:4px;
      padding: 14px 16px; position:relative; min-height: 96px;}
.kpi::before {content:""; position:absolute; left:0; top:0; bottom:0; width:3px; background: var(--c);}
.kl {color:#6F7C9E; font-size:0.68rem; text-transform:uppercase; letter-spacing:0.14em; font-weight:600;}
.kv {font-family:'JetBrains Mono', monospace; color:#F4F7FF; font-size:1.85rem; font-weight:500; line-height:1.25;}
.ks {color:#6F7C9E; font-size:0.78rem;}

/* readable explanation panel */
.note {background: #0A1224; border:1px solid #1A2440; border-left: 3px solid #2F7BFF; border-radius:4px;
       padding: 14px 18px; margin: 10px 0 18px 0; color:#C7D2EA; font-size:0.93rem; line-height:1.6;}
.note b, .note strong {color:#8FB4FF;}
.note .t {display:block; font-family:'JetBrains Mono', monospace; font-size:0.7rem; letter-spacing:0.16em;
          text-transform:uppercase; color:#2F7BFF; margin-bottom:6px;}
.note.warn {border-left-color:#FFB020;} .note.warn .t {color:#FFB020;}
.note.alert {border-left-color:#FF4D6A;} .note.alert .t {color:#FF4D6A;}

/* section headers */
.sec {margin: 22px 0 6px 0;}
.sec .e {font-family:'JetBrains Mono', monospace; font-size:0.68rem; letter-spacing:0.18em; color:#2F7BFF; text-transform:uppercase;}
.sec .h {font-size:1.35rem; font-weight:700; color:#F1F5FF; margin-top:2px;}

/* tabs */
.stTabs [data-baseweb="tab-list"] {gap: 4px; border-bottom: 1px solid #141C33;}
.stTabs [data-baseweb="tab"] {height: 44px; padding: 0 16px; background: transparent; color:#8A97B8; font-weight:600; font-size:0.9rem;}
.stTabs [aria-selected="true"] {color:#F4F7FF !important;}
.stTabs [data-baseweb="tab-highlight"] {background-color:#2F7BFF !important; height:2px;}

/* grade cards */
.grades {display:grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 6px 0 14px 0;}
.grade {background:#0B1020; border:1px solid #1A2440; border-radius:4px; padding:14px 16px;}
.grade .gl {color:#6F7C9E; font-size:0.68rem; text-transform:uppercase; letter-spacing:0.12em; font-weight:600;}
.grade .gv {font-family:'JetBrains Mono', monospace; font-size:2.4rem; font-weight:600; line-height:1.1;}
.grade .gs {color:#8A97B8; font-size:0.78rem; font-family:'JetBrains Mono', monospace;}

/* checklist + compare table */
.test {padding: 6px 0; border-bottom: 1px solid #141C33; font-size:0.9rem; display:flex; justify-content:space-between;}
.ok {color:#22D39A; font-family:'JetBrains Mono', monospace;} .no {color:#FF4D6A; font-family:'JetBrains Mono', monospace;}
.na {color:#6F7C9E; font-family:'JetBrains Mono', monospace;}
.vs {width:100%; border-collapse:collapse; font-size:0.92rem;}
.vs th {text-align:left; color:#6F7C9E; font-size:0.68rem; letter-spacing:0.12em; text-transform:uppercase; padding:8px 10px; border-bottom:1px solid #1A2440;}
.vs td {padding:9px 10px; border-bottom:1px solid #141C33; color:#C7D2EA; font-family:'JetBrains Mono', monospace;}
.vs td.lab {font-family:'Inter', sans-serif; color:#8A97B8;}
.vs td.win {color:#22D39A; font-weight:600; background: rgba(34,211,154,0.09);}

.badge {display:inline-block; padding:3px 10px; border-radius:3px; font-family:'JetBrains Mono', monospace; font-size:0.74rem; letter-spacing:0.1em; font-weight:600;}
.b-sell {background:rgba(255,77,106,0.14); color:#FF8DA0; border:1px solid #5A1F2C;}
.b-buy {background:rgba(25,211,255,0.12); color:#7DE3FF; border:1px solid #124A5C;}
.b-neu {background:rgba(138,151,184,0.12); color:#A9B4D0; border:1px solid #2A3550;}

.stButton>button {border-radius:3px; border:1px solid #2F7BFF; background:#0B1A3A; color:#E6ECFA; font-weight:600;}
.stButton>button:hover {background:#2F7BFF; color:white; border-color:#19D3FF;}
</style>
""", unsafe_allow_html=True)


def note(title, body, kind=""):
    st.markdown(f"<div class='note {kind}'><span class='t'>{title}</span>{body}</div>", unsafe_allow_html=True)


def section(eyebrow, title):
    st.markdown(f"<div class='sec'><div class='e'>{eyebrow}</div><div class='h'>{title}</div></div>", unsafe_allow_html=True)


def kpi(label, value, sub="", color=BLUE):
    return (f"<div class='kpi' style='--c:{color}'><div class='kl'>{label}</div>"
            f"<div class='kv'>{value}</div><div class='ks'>{sub}</div></div>")


def show(fig, h=420):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      height=h, margin=dict(l=8, r=8, t=50, b=8),
                      font=dict(family="Inter, sans-serif", color="#C7D2EA", size=12),
                      colorway=[BLUE, CYAN, VIOLET, AMBER, GREEN, RED],
                      title=dict(font=dict(size=14, color="#E6ECFA")), legend=dict(bgcolor="rgba(0,0,0,0)"))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor="#1E2A4A", linecolor="#1A2440")
    fig.update_yaxes(gridcolor=GRID, zerolinecolor="#1E2A4A", linecolor="#1A2440")
    try:
        st.plotly_chart(fig, use_container_width=True)
    except Exception:
        st.plotly_chart(fig, width="stretch")


def show_df(obj, **kw):
    try:
        st.dataframe(obj, use_container_width=True, hide_index=True, **kw)
    except Exception:
        st.dataframe(obj, width="stretch", hide_index=True, **kw)


def pct(x, d=1):
    return "–" if pd.isna(x) else f"{x * 100:.{d}f}%"


def fnum(x, d=2):
    return "–" if pd.isna(x) else f"{x:.{d}f}"


# =============================================================== DATA + PROVENANCE GATE
@st.cache_data
def load_all():
    uni = pd.read_csv("universe.csv")
    hist = pd.read_csv("history.csv")
    prices = pd.read_csv("prices.csv.gz", index_col=0, parse_dates=True) if os.path.exists("prices.csv.gz") else None
    man = json.load(open("data_manifest.json")) if os.path.exists("data_manifest.json") else None
    return uni, hist, prices, man


REQUIRED = ["Ticker", "Company", "Sector", "M_Score", "F_Score", "EBIT_TEV", "FCF_Yield", "FCFA_Avg", "ROA_Avg", "GM_Std", "Market_Cap"]
if not (os.path.exists("universe.csv") and os.path.exists("history.csv")):
    st.error("Data files not found. Run build_data.py in Colab, then upload universe.csv, history.csv, "
             "prices.csv.gz and data_manifest.json next to app.py.")
    st.stop()

uni_raw, hist, prices, manifest = load_all()

problems = []
if any(c not in uni_raw.columns for c in REQUIRED) or "Formation_Date" not in hist.columns:
    problems.append("the data files are missing required columns (they were not produced by the current build_data.py)")
if (uni_raw["Company"].astype(str) == uni_raw["Ticker"].astype(str) + " Corp").mean() > 0.5:
    problems.append("company names are all '<TICKER> Corp', the signature of generated placeholder data")
if prices is None or len(prices) < 250:
    problems.append("prices.csv.gz is missing or has under one year of daily prices")
if problems:
    st.markdown("<div class='note alert'><span class='t'>Data integrity check failed</span>"
                "This app only runs on real Yahoo Finance data. Detected: <b>" + "; ".join(problems) +
                ".</b><br>Run <code>build_data.py</code> in Colab (it downloads real statements and prices) and upload the "
                "four files it produces.</div>", unsafe_allow_html=True)
    st.stop()

# =============================================================== SIDEBAR
for k, v in sc.DEFAULTS.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("preset", "Balanced (default)")
st.session_state.setdefault("exclude", "")
st.session_state.setdefault("sectors", sorted(uni_raw["Sector"].unique()))
st.session_state.setdefault("min_cap", 0)


def apply_preset():
    over = sc.PRESETS[st.session_state["preset"]]
    for k, v in {**sc.DEFAULTS, **over}.items():
        if k != "scope":
            st.session_state[k] = v


sb = st.sidebar
sb.markdown("<div class='eyebrow'>Control panel</div>", unsafe_allow_html=True)
sb.selectbox("Strategy preset", list(sc.PRESETS.keys()), key="preset", on_change=apply_preset)
with sb.expander("Universe and peer group", expanded=True):
    st.multiselect("Sectors included", sorted(uni_raw["Sector"].unique()), key="sectors")
    st.select_slider("Minimum market cap ($B)", options=[0, 1, 5, 10, 25, 50, 100, 250], key="min_cap")
    st.text_input("Exclude tickers (comma-separated)", key="exclude", help="e.g. your 60-second-pitch company")
    st.radio("Peer group for percentile scoring", ["Whole universe", "Within sector"], key="scope",
             help="'Within sector' ranks each firm against its own industry, the industry-deviation control.")
with sb.expander("Pillar weights"):
    st.slider("Manipulation (Beneish M-Score)", 0, 100, step=5, key="w_m")
    st.slider("Quality decay (Piotroski F-Score)", 0, 100, step=5, key="w_q")
    st.slider("Valuation stretch (EBIT/TEV, FCF yield)", 0, 100, step=5, key="w_v")
    st.slider("Franchise weakness (FCF/Assets, ROA, margins)", 0, 100, step=5, key="w_f")
with sb.expander("SELL rules", expanded=True):
    st.slider("Composite risk score >=", 30, 95, key="comp_cut", help="0 = safest in peer group, 100 = riskiest")
    st.slider("A pillar is 'red' when its score >=", 50, 95, key="red_cut")
    st.slider("Minimum red pillars (of 4)", 0, 4, key="min_red")
    st.slider("Minimum textbook red flags (of 3)", 0, 3, key="min_acad")
    st.slider("Flag if Beneish M-Score >", -4.0, 1.0, step=0.01, key="m_thr", help="Beneish (1999): -1.78. Stricter: -2.22.")
    st.slider("Flag if Piotroski F-Score <=", 0, 9, key="f_thr", help="0-3 is the weak band in Piotroski (2000).")
    st.slider("Flag if EBIT/TEV below (%)", 0.0, 10.0, step=0.5, key="ey_thr", help="3% = paying about 33x EBIT.")
with sb.expander("BUY rules (quality at a fair price)"):
    st.slider("Composite risk score <=", 5, 60, key="buy_comp")
    st.slider("Minimum F-Score", 0, 9, key="buy_f")
    st.slider("Minimum EBIT/TEV (%)", 0.0, 15.0, step=0.5, key="buy_ey")

P = {k: st.session_state[k] for k in sc.DEFAULTS}
within = P["scope"] == "Within sector"

excl = [t.strip().upper() for t in st.session_state["exclude"].split(",") if t.strip()]
uni = uni_raw[~uni_raw["Ticker"].isin(excl)].copy()
scored = sc.score_frame(uni, P, within)
mask = scored["Sector"].isin(st.session_state["sectors"]) & \
       (scored["Market_Cap"].fillna(0) / 1e9 >= st.session_state["min_cap"])
view = scored[mask].copy()
sell = view[view["Sell"]].sort_values("Composite", ascending=False)
buy = view[view["Buy"]].sort_values("Composite", ascending=True)

# =============================================================== HEADER
src = f"{manifest['source']} · built {manifest['built_utc']} UTC · {manifest['n_companies']} companies" if manifest \
    else "provenance file missing · rebuild with build_data.py"
st.markdown(f"""
<div class="topbar"><div class="brand"><span class="mark"></span><span class="bname">ALPHA MATRIX</span>
<span class="bsub">Forensic and valuation analytics · ACCT 3343</span></div>
<div class="chip {'' if manifest else 'bad'}">DATA  {src}</div></div>
<div class="hero"><div class="eyebrow">Earnings quality · Valuation · Point-in-time backtesting</div>
<h1>Find what the market may be <span>mispricing</span>, then test it honestly.</h1>
<p>Four forensic pillars from <i>Quantitative Value</i> score every company against its peers. A blind backtest lab then
checks whether those scores predicted returns using only information that was public at the time.</p></div>
""", unsafe_allow_html=True)

if view.empty:
    st.warning("No companies left after the universe filters. Widen the sector or market-cap filter in the sidebar.")
    st.stop()

k1, k2, k3, k4, k5 = st.columns(5)
k1.markdown(kpi("Companies screened", f"{len(view)}", f"{view['Sector'].nunique()} sectors", BLUE), unsafe_allow_html=True)
k2.markdown(kpi("SELL candidates", f"{len(sell)}", f"{len(sell) / len(view) * 100:.0f}% of universe", RED), unsafe_allow_html=True)
k3.markdown(kpi("BUY candidates", f"{len(buy)}", f"{len(buy) / len(view) * 100:.0f}% of universe", CYAN), unsafe_allow_html=True)
k4.markdown(kpi("Median risk score", f"{view['Composite'].median():.0f}", "0 safest · 100 riskiest", VIOLET), unsafe_allow_html=True)
k5.markdown(kpi("Scoring basis", "Sector" if within else "Universe", "peer group for percentiles", AMBER), unsafe_allow_html=True)
st.write("")

tabs = st.tabs(["Signals", "Company profile", "Head-to-head", "Valuation and stress test", "Backtest lab", "Method and data audit"])


# =============================================================== TAB 1: SIGNALS
def make_table(d):
    return pd.DataFrame({
        "Ticker": d["Ticker"], "Company": d["Company"], "Sector": d["Sector"], "Risk score": d["Composite"],
        "Manipulation": d["Manipulation"], "Quality decay": d["Quality Decay"], "Valuation": d["Valuation Stretch"],
        "Franchise": d["Franchise Weakness"], "M-Score": d["M_Score"], "F-Score": d["F_Score"],
        "EBIT/TEV %": d["EBIT_TEV"] * 100, "FCF yield %": d["FCF_Yield"] * 100, "Red pillars": d["Red_Pillars"],
        "Why flagged": d["Why"]})


def style_table(t):
    risk_cols = ["Risk score", "Manipulation", "Quality decay", "Valuation", "Franchise"]
    try:
        return (t.style.background_gradient(cmap=RISK_CMAP, subset=risk_cols, vmin=0, vmax=100)
                .background_gradient(cmap=RISK_CMAP, subset=["M-Score"], vmin=-4, vmax=1)
                .background_gradient(cmap=GOOD_CMAP, subset=["F-Score"], vmin=0, vmax=9)
                .background_gradient(cmap=GOOD_CMAP, subset=["EBIT/TEV %", "FCF yield %"], vmin=-2, vmax=10)
                .format({"Risk score": "{:.0f}", "Manipulation": "{:.0f}", "Quality decay": "{:.0f}", "Valuation": "{:.0f}",
                         "Franchise": "{:.0f}", "M-Score": "{:.2f}", "F-Score": "{:.0f}", "EBIT/TEV %": "{:.1f}",
                         "FCF yield %": "{:.1f}"}, na_rep="–"))
    except Exception:
        return t


with tabs[0]:
    note("How to read this screen",
         f"Each company receives four risk percentiles (0 = safest, 100 = riskiest in its peer group). It becomes a "
         f"<b>SELL candidate</b> when its weighted risk score is at least <b>{P['comp_cut']}</b>, at least <b>{P['min_red']}</b> "
         f"pillar(s) score {P['red_cut']} or higher, and it breaches at least <b>{P['min_acad']}</b> textbook cut-off(s): "
         f"Beneish M-Score above {P['m_thr']}, Piotroski F-Score at or below {P['f_thr']}, or EBIT/TEV below {P['ey_thr']}%. "
         f"Every slider in the control panel recomputes every table and chart.")
    section("Short list", f"SELL candidates ({len(sell)})")
    if sell.empty:
        st.info("No companies meet all three SELL conditions with the current settings. Lower the composite cut-off, "
                "require fewer red pillars, or choose the 'Aggressive' preset.")
    else:
        show_df(style_table(make_table(sell)))
        st.download_button("Download SELL list (CSV)", make_table(sell).to_csv(index=False),
                           file_name="sell_candidates.csv", mime="text/csv")
    section("Long list", f"BUY candidates: quality at a fair price ({len(buy)})")
    if buy.empty:
        st.info("No companies meet the BUY rules. Relax the minimum F-Score or EBIT/TEV in the control panel.")
    else:
        bt_ = make_table(buy).drop(columns=["Why flagged"])
        show_df(style_table(bt_))
        st.download_button("Download BUY list (CSV)", bt_.to_csv(index=False), file_name="buy_candidates.csv", mime="text/csv")

    section("Conflicts", "Possible value traps: cheap on paper, questionable accounting")
    traps = view[((view["EBIT_TEV"] * 100) >= 10) & view["Flag_M"]]
    if traps.empty:
        st.markdown("<div class='note'><span class='t'>Clear</span>No company combines a 10%+ EBIT/TEV yield with a Beneish "
                    "M-Score above your threshold in the current selection.</div>", unsafe_allow_html=True)
    else:
        note("Warning", "These companies look cheap (EBIT/TEV of 10% or more) but their M-Score is above your threshold. "
             "Apparent cheapness can come from inflated earnings. Sector context matters: energy and utilities carry "
             "structurally different yields and leverage than asset-light sectors.", "warn")
        show_df(style_table(make_table(traps).drop(columns=["Why flagged"])))

    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(view, x="Composite", nbins=24, color_discrete_sequence=[BLUE], title="Distribution of composite risk scores")
        fig.add_shape(type="line", x0=P["comp_cut"], x1=P["comp_cut"], y0=0, y1=1, yref="paper", line=dict(color=RED, width=2, dash="dash"))
        fig.add_annotation(x=P["comp_cut"], y=1, yref="paper", text="SELL cut-off", showarrow=False, font=dict(color=RED), yshift=12)
        fig.update_layout(xaxis_title="Composite risk score", yaxis_title="Companies", bargap=0.06)
        show(fig, 340)
    with c2:
        sens = sc.sensitivity(view, P)
        fig = go.Figure(go.Scatter(x=sens["Composite cut-off"], y=sens["SELL flags"], mode="lines+markers",
                                   line=dict(color=CYAN, width=3), marker=dict(size=7)))
        fig.add_shape(type="line", x0=P["comp_cut"], x1=P["comp_cut"], y0=0, y1=1, yref="paper", line=dict(color=RED, dash="dash"))
        fig.update_layout(title="Sensitivity: SELL flags vs. composite cut-off", xaxis_title="Composite cut-off", yaxis_title="Companies flagged")
        show(fig, 340)

# =============================================================== TAB 2: COMPANY PROFILE
M_COEF = dict(DSRI=0.920, GMI=0.528, AQI=0.404, SGI=0.892, DEPI=0.115, SGAI=-0.172, LVGI=-0.327, TATA=4.679)
M_NAME = dict(DSRI="Receivables vs sales", GMI="Gross-margin decline", AQI="Asset-quality drift", SGI="Sales growth",
              DEPI="Depreciation slowdown", SGAI="SG&A intensity", LVGI="Leverage change", TATA="Accruals / assets")
F_NAME = {"F1_ROA_pos": "Positive ROA", "F2_CFO_pos": "Positive operating cash flow", "F3_dROA_pos": "ROA improving",
          "F4_CFO_gt_NI": "Cash flow exceeds net income", "F5_dLeverage_neg": "Leverage falling",
          "F6_dCurrentRatio_pos": "Current ratio improving", "F7_No_Dilution": "No share dilution",
          "F8_dGrossMargin_pos": "Gross margin improving", "F9_dAssetTurnover_pos": "Asset turnover improving"}
GRADE_COLOR = {"A+": CYAN, "A": CYAN, "B": BLUE, "C": "#A9B4D0", "D": AMBER, "F": RED, "N/A": "#6F7C9E"}

with tabs[1]:
    names = scored.sort_values("Ticker")
    labels = {r.Ticker: f"{r.Ticker}  |  {r.Company}" for r in names.itertuples()}
    default_t = sell["Ticker"].iloc[0] if len(sell) else names["Ticker"].iloc[0]
    tk = st.selectbox("Choose a company", list(labels.keys()), index=list(labels.keys()).index(default_t),
                      format_func=lambda x: labels[x], key="profile_ticker")
    r = scored[scored["Ticker"] == tk].iloc[0]
    verdict = ("<span class='badge b-sell'>SELL CANDIDATE</span>" if r["Sell"] else
               "<span class='badge b-buy'>BUY CANDIDATE</span>" if r["Buy"] else "<span class='badge b-neu'>NEUTRAL</span>")
    st.markdown(f"<h3 style='margin-bottom:2px'>{r['Company']} <span style='color:#6F7C9E'>({tk})</span> &nbsp; {verdict}</h3>",
                unsafe_allow_html=True)
    st.caption(f"{r['Sector']} · fiscal year ended {r['FY_End']} · composite risk score "
               f"{'–' if pd.isna(r['Composite']) else f'{r.Composite:.0f}'} / 100 · {r['Why'] or 'no textbook red flags'}")

    # letter grades vs sector (z-score)
    coh = scored[scored["Sector"] == r["Sector"]]
    gdefs = [("Piotroski F-Score", "F_Score", 1), ("Beneish earnings quality", "M_Score", -1),
             ("EBIT/TEV yield", "EBIT_TEV", 1), ("FCF yield", "FCF_Yield", 1)]
    cards = ""
    for lab, col, sgn in gdefs:
        val, mu, sd = r[col], coh[col].mean(), coh[col].std()
        z = sgn * (val - mu) / sd if pd.notna(val) and pd.notna(sd) and sd > 0 else np.nan
        g = sc.letter_grade(z)
        shown = "–" if pd.isna(val) else (f"{val:.2f}" if col == "M_Score" else f"{val:.0f}" if col == "F_Score" else f"{val * 100:.1f}%")
        sub = "no data" if pd.isna(z) else f"{z:+.2f}σ vs sector · value {shown}"
        cards += f"<div class='grade'><div class='gl'>{lab}</div><div class='gv' style='color:{GRADE_COLOR[g]}'>{g}</div><div class='gs'>{sub}</div></div>"
    st.markdown(f"<div class='grades'>{cards}</div>", unsafe_allow_html=True)
    st.caption("Grades compare the company with its own GICS sector (A+ is 1.5σ or more above the sector average, F is more "
               "than 1σ below). For the M-Score the sign is flipped because lower is better.")

    g1, g2, g3 = st.columns([1.1, 1, 1])
    with g1:
        peers = scored[scored["Sector"] == r["Sector"]] if within else scored
        med = peers[sc.PILLARS].median()
        vals = [0 if pd.isna(r[p_]) else r[p_] for p_ in sc.PILLARS]
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(r=list(med.fillna(0)) + [med.fillna(0).iloc[0]], theta=sc.PILLARS + [sc.PILLARS[0]],
                                      name="Peer median", line=dict(color=MUTED, dash="dot")))
        fig.add_trace(go.Scatterpolar(r=vals + [vals[0]], theta=sc.PILLARS + [sc.PILLARS[0]], fill="toself", name=tk,
                                      line=dict(color=RED if r["Sell"] else BLUE),
                                      fillcolor="rgba(255,77,106,0.22)" if r["Sell"] else "rgba(47,123,255,0.25)"))
        fig.update_layout(title="Risk pillars vs. peer median (higher = riskier)",
                          polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(range=[0, 100], gridcolor=GRID),
                                     angularaxis=dict(gridcolor=GRID)), legend=dict(orientation="h", y=-0.1))
        show(fig, 400)
    with g2:
        m = r["M_Score"]
        if pd.isna(m):
            st.info("Beneish M-Score unavailable (a required line item is missing in Yahoo's free data).")
        else:
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=float(np.clip(m, -6, 2)), number=dict(valueformat=".2f"),
                title=dict(text="Beneish M-Score"),
                gauge=dict(axis=dict(range=[-6, 2]), bar=dict(color="#F4F7FF", thickness=0.25), bgcolor="rgba(0,0,0,0)",
                           steps=[dict(range=[-6, -2.22], color="#0F4D38"), dict(range=[-2.22, -1.78], color="#7A5A10"),
                                  dict(range=[-1.78, 2], color="#7A1F3A")],
                           threshold=dict(line=dict(color=AMBER, width=4), value=P["m_thr"]))))
            show(fig, 400)
            st.caption("Green: unlikely manipulator · amber: grey zone · red: likely. Amber line = your threshold.")
    with g3:
        fs = r["F_Score"]
        st.markdown(f"**Piotroski F-Score: {'–' if pd.isna(fs) else int(fs)} / 9**")
        rows = ""
        for key, label in F_NAME.items():
            v = r.get(key, np.nan)
            mark = "<span class='na'>n/a</span>" if pd.isna(v) else ("<span class='ok'>PASS</span>" if v == 1 else "<span class='no'>FAIL</span>")
            rows += f"<div class='test'><span>{label}</span>{mark}</div>"
        st.markdown(rows, unsafe_allow_html=True)

    h1, h2 = st.columns(2)
    with h1:
        comps = {k: r.get(k, np.nan) for k in M_COEF}
        if all(pd.notna(v) for v in comps.values()):
            cs = pd.Series({M_NAME[k]: M_COEF[k] * (comps[k] - (0.0 if k == "TATA" else 1.0)) for k in M_COEF}).sort_values()
            fig = go.Figure(go.Bar(x=cs.values, y=cs.index, orientation="h", marker_color=[RED if v > 0 else CYAN for v in cs.values]))
            fig.update_layout(title="What drives the M-Score? (vs. a neutral company, M = -2.48)",
                              xaxis_title="Contribution to M-Score (red pushes toward manipulation)")
            show(fig, 400)
        else:
            st.info("M-Score component breakdown unavailable for this company.")
    with h2:
        hh = hist[hist["Ticker"] == tk].sort_values("FY_End")
        if len(hh) >= 2:
            fig = go.Figure()
            for col, nm, colr in (("ROA", "ROA %", BLUE), ("Gross_Margin", "Gross margin %", CYAN), ("FCFA_Avg", "Avg FCF / Assets %", VIOLET)):
                fig.add_trace(go.Scatter(x=hh["FY_End"], y=hh[col] * 100, name=nm, mode="lines+markers", line=dict(color=colr, width=3)))
            fig.update_layout(title="Franchise trend by fiscal year", yaxis_title="%", legend=dict(orientation="h", y=-0.15))
            show(fig, 400)

    if tk in prices.columns:
        pp = prices[[tk] + (["SPY"] if "SPY" in prices.columns else [])].dropna()
        pp = pp.loc[pp.index >= pp.index.max() - pd.DateOffset(years=4)]
        if len(pp) > 10:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=pp.index, y=pp[tk] / pp[tk].iloc[0] * 100, name=tk, line=dict(color=BLUE, width=2.5)))
            if "SPY" in pp.columns:
                fig.add_trace(go.Scatter(x=pp.index, y=pp["SPY"] / pp["SPY"].iloc[0] * 100, name="SPY", line=dict(color=MUTED, width=1.5, dash="dot")))
            for d in pd.to_datetime(hist.loc[hist["Ticker"] == tk, "Formation_Date"]):
                if pp.index.min() <= d <= pp.index.max():
                    fig.add_shape(type="line", x0=d, x1=d, y0=0, y1=1, yref="paper", line=dict(color=AMBER, width=1, dash="dash"))
            fig.update_layout(title="Price vs. S&P 500 ETF, rebased to 100 (dashed = dates a score would have become public)")
            show(fig, 360)

# =============================================================== TAB 3: HEAD-TO-HEAD
with tabs[2]:
    note("Compare two companies", "Pick any two companies. Cells in green mark the better value on each measure "
         "(higher is better except for the M-Score and the risk scores, where lower is better).")
    tl = sorted(scored["Ticker"].unique())
    ca, cb = st.columns(2)
    ta = ca.selectbox("Company A", tl, index=tl.index(sell["Ticker"].iloc[0]) if len(sell) else 0, key="hh_a")
    tb = cb.selectbox("Company B", tl, index=tl.index(buy["Ticker"].iloc[0]) if len(buy) else min(1, len(tl) - 1), key="hh_b")
    ra, rb = scored[scored["Ticker"] == ta].iloc[0], scored[scored["Ticker"] == tb].iloc[0]
    spec = [("Company", "Company", None, "{}"), ("Sector", "Sector", None, "{}"), ("Composite risk score", "Composite", -1, "{:.0f}"),
            ("Piotroski F-Score (0-9)", "F_Score", 1, "{:.0f}"), ("Beneish M-Score", "M_Score", -1, "{:.2f}"),
            ("EBIT / TEV (%)", "EBIT_TEV", 1, "pct"), ("FCF yield (%)", "FCF_Yield", 1, "pct"),
            ("Average ROA (%)", "ROA_Avg", 1, "pct"), ("Average FCF / assets (%)", "FCFA_Avg", 1, "pct"),
            ("Gross-margin volatility", "GM_Std", -1, "{:.3f}")]

    def fmt(v, f):
        if f == "{}":
            return str(v)
        if pd.isna(v):
            return "–"
        return f"{v * 100:.1f}%" if f == "pct" else f.format(v)

    body = ""
    for lab, col, sgn, f in spec:
        va, vb = ra[col], rb[col]
        wa = wb = ""
        if sgn and pd.notna(va) and pd.notna(vb) and va != vb:
            if (va - vb) * sgn > 0:
                wa = "win"
            else:
                wb = "win"
        body += f"<tr><td class='lab'>{lab}</td><td class='{wa}'>{fmt(va, f)}</td><td class='{wb}'>{fmt(vb, f)}</td></tr>"
    st.markdown(f"<table class='vs'><tr><th>Measure</th><th>{ta}</th><th>{tb}</th></tr>{body}</table>", unsafe_allow_html=True)
    st.write("")
    # green = lower composite risk, red = higher; neutral if tied or unscored
    ka, kb = ra["Composite"], rb["Composite"]
    col_a, col_b = (GREEN, RED) if ka < kb else (RED, GREEN) if kb < ka else (BLUE, MUTED)
    st.caption("Chart colours: green has the lower composite risk score, red the higher.")
    d1, d2 = st.columns(2)
    with d1:
        fig = go.Figure()
        for t_, rr, colr in ((ta, ra, col_a), (tb, rb, col_b)):
            fig.add_trace(go.Bar(x=sc.PILLARS, y=[rr[p_] for p_ in sc.PILLARS], name=t_, marker_color=colr))
        fig.update_layout(barmode="group", title="Risk pillars (lower is safer)", yaxis=dict(range=[0, 100]))
        show(fig, 380)
    with d2:
        if ta in prices.columns and tb in prices.columns:
            pp = prices[[ta, tb]].dropna()
            pp = pp.loc[pp.index >= pp.index.max() - pd.DateOffset(years=3)]
            fig = go.Figure()
            for t_, colr in ((ta, col_a), (tb, col_b)):
                fig.add_trace(go.Scatter(x=pp.index, y=pp[t_] / pp[t_].iloc[0] * 100, name=t_, line=dict(color=colr, width=2.5)))
            fig.update_layout(title="Price performance, last 3 years (rebased to 100)")
            show(fig, 380)

# =============================================================== TAB 4: VALUATION AND STRESS TEST
with tabs[3]:
    section("Part 1", "Is a given yield cheap or expensive? It depends on the sector")
    note("How to read the chart",
         "Each row is a sector. The box covers the middle 50% of companies, the line inside is the median, and dots are outliers. "
         "A box sitting further right means companies in that sector offer more operating earnings per dollar of enterprise value "
         "(cheaper). Sectors are sorted from priciest at the top to cheapest at the bottom.")
    vv = view.dropna(subset=["EBIT_TEV"]).copy()
    vv["EBIT/TEV %"] = vv["EBIT_TEV"] * 100
    if vv["Sector"].nunique() >= 1 and len(vv) > 3:
        sec_med = vv.groupby("Sector")["EBIT/TEV %"].median().sort_values()
        fig = px.box(vv, y="Sector", x="EBIT/TEV %", orientation="h", points="outliers", color_discrete_sequence=[BLUE],
                     category_orders={"Sector": list(sec_med.index[::-1])}, title="EBIT/TEV yield by sector")
        fig.update_layout(xaxis=dict(range=[-5, 25], title="EBIT/TEV yield (%)"), yaxis_title="")
        show(fig, 400)
        st.markdown(f"<div class='note'><span class='t'>Takeaway</span>The priciest sector here is <b>{sec_med.index[0]}</b> "
                    f"(median yield {sec_med.iloc[0]:.1f}%) and the cheapest is <b>{sec_med.index[-1]}</b> (median {sec_med.iloc[-1]:.1f}%). "
                    f"A single yield cut-off therefore treats sectors very differently, which is why the app offers sector-relative scoring.</div>",
                    unsafe_allow_html=True)
        hurdle = st.slider("Yield hurdle (%): what share of each sector clears it?", 0.0, 15.0, 5.0, 0.5, key="hurdle")
        share = vv.assign(ok=vv["EBIT/TEV %"] >= hurdle).groupby("Sector")["ok"].mean().mul(100).sort_values()
        fig = go.Figure(go.Bar(x=share.values, y=share.index, orientation="h", marker_color=BLUE,
                               text=[f"{v:.0f}%" for v in share.values], textposition="outside"))
        fig.update_layout(title=f"Share of companies with EBIT/TEV of at least {hurdle:.1f}%", xaxis=dict(range=[0, 105], title="% of sector"))
        show(fig, 360)

    section("Part 2", "Stress tester: how many companies survive your rules?")
    note("How to use it",
         "Set three quality and value rules. The funnel shows how many companies survive each rule in turn, the bar chart shows "
         "which sectors they come from, and the grid shows how fragile the result is if you tighten or loosen the rules. "
         "Companies with a missing value fail the rule (nothing is zero-filled). The scope follows the sector filter in the control panel. "
         "To see whether such a portfolio actually earned returns, use the Backtest lab.")
    s1, s2, s3, s4 = st.columns(4)
    st_f = s1.slider("Minimum F-Score", 1, 9, 6, key="st_f")
    st_m = s2.slider("Maximum M-Score", -4.0, 1.0, -1.78, 0.01, key="st_m")
    st_y = s3.slider("Minimum EBIT/TEV (%)", 0.0, 15.0, 4.0, 0.5, key="st_y")
    st_c = s4.checkbox("Require positive FCF yield", value=True, key="st_c")
    steps, surv = sc.stress_funnel(view, st_f, st_m, st_y, st_c)
    n0, n1 = steps[0][1], steps[-1][1]
    f1, f2 = st.columns([1.1, 1])
    with f1:
        fig = go.Figure(go.Funnel(y=[s[0] for s in steps], x=[s[1] for s in steps], textinfo="value+percent initial",
                                  marker=dict(color=[BLUE, "#2B6BE0", "#2559C0", VIOLET, CYAN][:len(steps)])))
        fig.update_layout(title="Survivors after each rule")
        show(fig, 380)
    with f2:
        if len(surv):
            bysec = surv.groupby("Sector").size().sort_values()
            fig = go.Figure(go.Bar(x=bysec.values, y=bysec.index, orientation="h", marker_color=CYAN,
                                   text=bysec.values, textposition="outside"))
            fig.update_layout(title="Where the survivors come from", xaxis_title="Companies")
            show(fig, 380)
        else:
            st.info("No company survives all rules. Loosen one of the sliders.")
    f_levels, ey_levels = list(range(3, 10)), [0, 2, 4, 6, 8, 10, 12]
    grid = sc.stress_grid(view, st_m, st_c, f_levels, ey_levels)
    fig = go.Figure(go.Heatmap(z=grid, x=[f"{e}%" for e in ey_levels], y=[f"F >= {f}" for f in f_levels], text=grid,
                               texttemplate="%{text}", colorscale=[[0, "#0B1A3A"], [1, CYAN]], showscale=False))
    fig.update_layout(title="Sensitivity grid: survivors for each F-Score and EBIT/TEV rule (M-Score and FCF rules held fixed)",
                      xaxis_title="Minimum EBIT/TEV", yaxis=dict(autorange="reversed"))
    show(fig, 360)
    up = len(sc.stress_funnel(view, min(st_f + 1, 9), st_m, st_y, st_c)[1])
    st.markdown(f"<div class='note'><span class='t'>Verdict</span><b>{n1}</b> of <b>{n0}</b> companies "
                f"({(n1 / n0 * 100) if n0 else 0:.0f}%) survive all your rules. Tightening the F-Score rule by one point would "
                f"leave roughly <b>{up}</b> (see the grid, one row down).</div>", unsafe_allow_html=True)
    if len(surv):
        show_df(style_table(make_table(surv.sort_values("EBIT_TEV", ascending=False).head(15)).drop(columns=["Why flagged"])))

# =============================================================== TAB 5: BACKTEST LAB
with tabs[4]:
    hh_ = sc.prep_hist(hist)
    cohort_years = [int(y) for y in sorted(hh_["Cohort"].unique())]
    note("What makes this a true backtest",
         "Every score in this lab uses only financial statements that were public at the formation date (fiscal year-end plus "
         f"{manifest['lag_days'] if manifest else 90} days), valuations at the share price on that date, and prior fiscal years only. "
         "Returns after the formation date are used for grading and are never shown before you commit to a decision. "
         "Yahoo's free tier holds about four fiscal years, so the formation years available are "
         f"<b>{', '.join(str(y) for y in cohort_years)}</b>.")
    mode = st.radio("Mode", ["Blind challenge", "Strategy test"], horizontal=True, key="bt_mode")
    horizons = {"3M": "3 months", "6M": "6 months", "12M": "12 months", "ToDate": "To date"}
    bc1, bc2 = st.columns(2)
    coh_opts = cohort_years if mode == "Blind challenge" else ["All years pooled"] + cohort_years
    coh = bc1.selectbox("Formation year (the year the scores became public)", coh_opts,
                        index=max(0, len(coh_opts) - 2), key="bt_coh")
    hz = bc2.radio("Holding period after formation", list(horizons.keys()), index=2, horizontal=True,
                   format_func=lambda x: horizons[x], key="bt_hz")

    if mode == "Blind challenge":
        c1, c2, c3 = st.columns(3)
        n_names = c1.slider("Companies in the table", 8, 40, 20, key="bt_n")
        seed = c2.number_input("Round number (changes the random sample)", 1, 9999, 1, key="bt_seed")
        show_sector = c3.checkbox("Reveal sector hints", value=False, key="bt_sector")
        samp = sc.blind_sample(hist, P, within, int(coh), hz, n_names, seed)
        if samp is None:
            st.warning("No companies have a completed return for this year and holding period yet. "
                       "Try a shorter holding period or an earlier formation year.")
        else:
            sig = f"{coh}|{hz}|{n_names}|{seed}|{within}"
            note("Your task",
                 "Below are anonymous companies described only by their numbers at the formation date. "
                 "Choose BUY, SELL (short) or Pass for each, then press <b>Reveal</b>. You will see the real tickers and what "
                 "the stocks did over the holding period compared with the S&amp;P 500 ETF.")
            tbl = pd.DataFrame({"ID": samp["ID"], "Your call": "Pass"})
            if show_sector:
                tbl["Sector"] = samp["Sector"]
            tbl["Mkt cap ($B)"] = samp["Market_Cap"] / 1e9
            tbl["Sales growth %"] = samp["Rev_Growth"] * 100
            tbl["ROA %"] = samp["ROA"] * 100
            tbl["Gross margin %"] = samp["Gross_Margin"] * 100
            tbl["Debt/Assets %"] = samp["Debt_Assets"] * 100
            tbl["Current ratio"] = samp["Current_Ratio"]
            tbl["M-Score"] = samp["M_Score"]
            tbl["F-Score"] = samp["F_Score"]
            tbl["EBIT/TEV %"] = samp["EBIT_TEV"] * 100
            tbl["FCF yield %"] = samp["FCF_Yield"] * 100
            tbl["Avg FCF/assets %"] = samp["FCFA_Avg"] * 100
            tbl["Risk score"] = samp["Composite"]
            numfmt = {c: st.column_config.NumberColumn(c, format="%.2f" if c in ("M-Score", "Current ratio") else "%.1f")
                      for c in tbl.columns if c not in ("ID", "Your call", "Sector")}
            cfg = {"Your call": st.column_config.SelectboxColumn("Your call", options=["BUY", "Pass", "SELL"], required=True), **numfmt}
            if not st.checkbox("Show the model's risk score (turn off to decide on the raw numbers only)", value=False, key="bt_showscore"):
                tbl = tbl.drop(columns=["Risk score"])
                cfg.pop("Risk score", None)
            locked = [c for c in tbl.columns if c != "Your call"]
            try:
                edited = st.data_editor(tbl, column_config=cfg, disabled=locked, hide_index=True,
                                        use_container_width=True, key=f"editor_{sig}")
            except Exception:
                edited = st.data_editor(tbl, column_config=cfg, disabled=locked, hide_index=True, width="stretch", key=f"editor_{sig}")
            st.caption("Not shown until you reveal: tickers, company names and every return after the formation date.")
            b1, b2 = st.columns([1, 5])
            if b1.button("Reveal results", type="primary", key="bt_reveal"):
                st.session_state["revealed_sig"] = sig
            if st.session_state.get("revealed_sig") == sig:
                ret_col, bench_col = f"Ret_{hz}", f"Bench_{hz}"
                res = pd.DataFrame({"ID": samp["ID"], "Ticker": samp["Ticker"], "Company": samp["Company"], "Sector": samp["Sector"],
                                    "Your call": edited["Your call"].values, "Return": samp[ret_col].values,
                                    "SPY": samp[bench_col].values})
                res["Excess"] = res["Return"] - res["SPY"]
                res["Model call"] = np.where(samp["Sell"], "SELL", np.where(samp["Buy"], "BUY", "Pass"))

                def verdict_of(call, ex):
                    if call == "Pass" or pd.isna(ex):
                        return "-"
                    return "Correct" if ((call == "BUY" and ex > 0) or (call == "SELL" and ex < 0)) else "Wrong"
                res["You"] = [verdict_of(c, e) for c, e in zip(res["Your call"], res["Excess"])]
                res["Model"] = [verdict_of(c, e) for c, e in zip(res["Model call"], res["Excess"])]
                buys, sells = res[res["Your call"] == "BUY"], res[res["Your call"] == "SELL"]
                decided = res[res["You"].isin(["Correct", "Wrong"])]
                mdecided = res[res["Model"].isin(["Correct", "Wrong"])]
                ls = (buys["Return"].mean() - sells["Return"].mean()) if len(buys) and len(sells) else np.nan
                section("Results", "Reveal")
                r1, r2, r3, r4 = st.columns(4)
                r1.markdown(kpi("Your BUY picks", pct(buys["Return"].mean()), f"{len(buys)} names · SPY {pct(res['SPY'].mean())}", CYAN), unsafe_allow_html=True)
                r2.markdown(kpi("Your SELL picks", pct(sells["Return"].mean()), f"{len(sells)} names · lower is better", RED), unsafe_allow_html=True)
                r3.markdown(kpi("Your hit rate", pct((decided["You"] == "Correct").mean(), 0) if len(decided) else "–",
                                f"{len(decided)} decided calls", BLUE), unsafe_allow_html=True)
                r4.markdown(kpi("Model hit rate", pct((mdecided["Model"] == "Correct").mean(), 0) if len(mdecided) else "–",
                                f"{len(mdecided)} model calls on the same names", VIOLET), unsafe_allow_html=True)
                st.write("")
                x1, x2 = st.columns(2)
                with x1:
                    rs = res.sort_values("Excess")
                    colmap = {"BUY": CYAN, "SELL": RED, "Pass": "#3A4668"}
                    fig = go.Figure(go.Bar(x=rs["Excess"] * 100, y=rs["Ticker"], orientation="h",
                                           marker_color=[colmap[c] for c in rs["Your call"]]))
                    fig.update_layout(title="Return vs. S&P 500 ETF by company (colour = your call)", xaxis_title="Excess return (%)",
                                      yaxis=dict(type="category"))
                    show(fig, max(360, 18 * len(rs) + 120))
                with x2:
                    fig = go.Figure()
                    for lab, sub, colr in (("Your BUY picks", buys, CYAN), ("Your SELL picks", sells, RED), ("All companies in table", res, "#6F7C9E")):
                        if len(sub):
                            idx = samp[samp["ID"].isin(sub["ID"])]
                            pth = sc.basket_path(prices, idx["Ticker"], idx["Formation_Date"])
                            if pth is not None:
                                fig.add_trace(go.Scatter(y=pth, name=f"{lab} (n={len(sub)})", line=dict(color=colr, width=3)))
                    pth = sc.basket_path(prices, ["SPY"] * len(samp), samp["Formation_Date"], min_cover=0.0)
                    if pth is not None:
                        fig.add_trace(go.Scatter(y=pth, name="SPY", line=dict(color=AMBER, dash="dot", width=2)))
                    fig.update_layout(title="Growth of 100 after the formation date", xaxis_title="Trading days after scores were public",
                                      legend=dict(orientation="h", y=-0.2))
                    show(fig, 400)
                out = res.copy()
                for c in ("Return", "SPY", "Excess"):
                    out[c] = out[c].map(lambda v: "–" if pd.isna(v) else f"{v * 100:.1f}%")
                show_df(out[["ID", "Ticker", "Company", "Sector", "Your call", "Return", "SPY", "Excess", "You", "Model call", "Model"]])
                if not np.isnan(ls):
                    st.caption(f"Your long-short spread (BUY average minus SELL average): {ls * 100:.1f} percentage points.")

    else:
        sel = None if coh == "All years pooled" else [int(coh)]
        bt = sc.backtest(hist, P, within, hz, cohorts=sel)
        if bt is None:
            st.warning("Not enough completed observations for this year and holding period. Try a shorter window or another year.")
        else:
            d = bt["data"]
            tb_ = bt["table"].set_index("Basket")
            note("What is being tested",
                 f"Using your current control-panel rules, every company is scored at the formation date. We then compare the "
                 f"<b>BUY-flagged</b> and <b>SELL-flagged</b> groups with the S&amp;P 500 ETF over the next {horizons[hz].lower()}. "
                 "If the screen works, BUY-flagged names should beat SELL-flagged names.")
            q1, q2, q3, q4 = st.columns(4)
            q1.markdown(kpi("BUY basket vs SPY", pct(tb_.loc["BUY-flagged", "Avg excess vs SPY"]), f"{int(tb_.loc['BUY-flagged', 'Names'])} stock-years", CYAN), unsafe_allow_html=True)
            q2.markdown(kpi("SELL basket vs SPY", pct(tb_.loc["SELL-flagged", "Avg excess vs SPY"]), f"{int(tb_.loc['SELL-flagged', 'Names'])} stock-years", RED), unsafe_allow_html=True)
            q3.markdown(kpi("Long-short spread", pct(bt["ls_spread"]), "BUY average minus SELL average", BLUE), unsafe_allow_html=True)
            q4.markdown(kpi("Observations", f"{len(d)}", f"{d['Cohort'].nunique()} formation year(s)", VIOLET), unsafe_allow_html=True)
            st.write("")
            y1, y2 = st.columns(2)
            with y1:
                qd = bt["quintiles"].copy()
                qd.index = [f"Q{int(i)}" + (" safest" if i == 1 else " riskiest" if i == 5 else "") for i in qd.index]
                qd.index.name = "Bucket"
                long = qd.reset_index().melt(id_vars="Bucket", var_name="Year", value_name="Return")
                long["Return %"] = long["Return"] * 100
                fig = px.bar(long, x="Bucket", y="Return %", color=long["Year"].astype(str), barmode="group",
                             title="Average forward return by risk quintile", color_discrete_sequence=[BLUE, CYAN, VIOLET, AMBER, GREEN])
                fig.update_layout(xaxis_title="", legend_title="Formation year")
                show(fig, 400)
            with y2:
                if sel is None:
                    st.info("Choose a single formation year above to see the growth-of-100 paths.")
                else:
                    fig = go.Figure()
                    for lab, sub, colr in (("BUY-flagged", d[d["Buy"]], CYAN), ("SELL-flagged", d[d["Sell"]], RED), ("Whole universe", d, "#6F7C9E")):
                        if len(sub):
                            pth = sc.basket_path(prices, sub["Ticker"], sub["Formation_Date"])
                            if pth is not None:
                                fig.add_trace(go.Scatter(y=pth, name=f"{lab} (n={len(sub)})", line=dict(color=colr, width=3)))
                    pth = sc.basket_path(prices, ["SPY"] * len(d), d["Formation_Date"], min_cover=0.0)
                    if pth is not None:
                        fig.add_trace(go.Scatter(y=pth, name="SPY", line=dict(color=AMBER, dash="dot", width=2)))
                    fig.update_layout(title=f"Growth of 100: companies scored in {coh}", xaxis_title="Trading days after scores were public",
                                      legend=dict(orientation="h", y=-0.2))
                    show(fig, 400)
            out = tb_.reset_index()
            for c in ["Avg return", "Median return", "Avg excess vs SPY", "% beat SPY"]:
                out[c] = out[c].map(lambda v: "–" if pd.isna(v) else f"{v * 100:.1f}%")
            show_df(out)
            note("Read with care",
                 "A handful of formation years and a few hundred stocks is a small sample, so results can be dominated by luck. "
                 "The universe is today's large listed companies, which introduces survivorship bias. Returns are equal-weighted and "
                 "ignore trading costs. Yahoo's statements may reflect later restatements. A SELL group that does <i>not</i> underperform "
                 "is still a legitimate finding to discuss.", "warn")

# =============================================================== TAB 6: METHOD AND DATA AUDIT
with tabs[5]:
    note("Why 9 of the 11 GICS sectors?",
         "<b>Financials and Real Estate are excluded</b> because these models were not designed for them.<br><br>"
         "<b>Example (hypothetical bank):</b> market value $20B, debt $60B, cash $70B. "
         "TEV = 20 + 60 - 70 = <b>$10B</b>. With $3B of EBIT, EBIT/TEV is <b>30%</b> and the bank looks very cheap. "
         "But that cash and debt are part of its daily business, not spare cash and ordinary financing, so the yield misleads. "
         "Banks also often lack current assets, current liabilities and gross profit, which the M-Score and F-Score need.<br><br>"
         "<b>Real Estate:</b> REITs carry large property depreciation and routinely fund property with debt and new shares, "
         "so EBIT and the leverage and dilution tests can paint a distorted picture.<br><br>"
         "<b>What this did:</b> the screen covers 9 sectors, up to 100 companies each (up to 900), "
         "and these two sectors do not affect any percentile ranking or backtest.", "warn")
    section("Methodology", "Four pillars from Quantitative Value")
    m1, m2 = st.columns(2)
    with m1:
        st.markdown("**1. Manipulation: Beneish M-Score**")
        st.latex(r"M=-4.84+0.920\,DSRI+0.528\,GMI+0.404\,AQI+0.892\,SGI+0.115\,DEPI-0.172\,SGAI+4.679\,TATA-0.327\,LVGI")
        st.markdown("Eight year-over-year indices flag the footprints of earnings manipulation. A score above -1.78 (or the stricter -2.22) "
                    "resembles firms later caught manipulating earnings. TATA (total accruals to assets) is one of the eight inputs.")
        st.markdown("**2. Quality decay: Piotroski F-Score**")
        st.markdown("Nine yes/no tests on profitability, leverage and liquidity, and operating efficiency. Scores of 0-3 are weak, 7-9 strong.")
    with m2:
        st.markdown("**3. Valuation stretch**")
        st.latex(r"\text{EBIT/TEV}=\frac{EBIT}{\text{Market cap}+\text{Debt}-\text{Cash}}\qquad \text{FCF yield}=\frac{FCF}{\text{Market cap}}")
        st.markdown("Low yields mean investors pay a lot for each dollar of operating earnings or cash.")
        st.markdown("**4. Franchise weakness**")
        st.latex(r"\overline{FCF/Assets},\quad \overline{ROA},\quad \sigma(\text{gross margin})")
        st.markdown("Multi-year cash generation and returns, plus margin instability, as a proxy for a durable competitive position.")
    st.latex(r"\text{Risk}_i=\frac{\sum_p w_p\cdot \text{Pct}_{i,p}}{\sum_p w_p}\quad(\text{available pillars; at least 3 required})")
    st.markdown("Each raw metric becomes a **percentile rank (0-100)** inside its peer group (the whole universe or the company's own sector), "
                "so extreme values cannot distort the result. A SELL needs a high composite, enough red pillars **and** a breached textbook cut-off.")

    section("Backtest integrity", "Safeguards against look-ahead bias")
    st.markdown("""
- **Information cut-off:** a fiscal year's numbers are treated as public only 90 days after fiscal year-end.
- **Prior data only:** the franchise pillar uses fiscal years up to the scoring year, never later ones.
- **Price at the time:** valuation uses the share price and share count at the formation date, not today's market cap.
- **Hidden outcomes:** in the blind challenge, tickers, names and returns stay hidden until you commit to your calls.
- **Known limits:** about four fiscal years of data, survivorship bias, equal weighting, no trading costs, possible restated statements.
""")

    section("Data audit", "Provenance and completeness")
    if manifest:
        a1, a2, a3, a4 = st.columns(4)
        a1.markdown(kpi("Source", "Yahoo", manifest["yfinance_version"] and f"yfinance {manifest['yfinance_version']}", BLUE), unsafe_allow_html=True)
        a2.markdown(kpi("Built (UTC)", manifest["built_utc"][:10], manifest["built_utc"][11:], CYAN), unsafe_allow_html=True)
        a3.markdown(kpi("Company-years", f"{manifest['n_company_years']}", f"{manifest['n_companies']} companies", VIOLET), unsafe_allow_html=True)
        a4.markdown(kpi("Prices through", manifest["price_last_date"], f"{len(manifest.get('failed_tickers', []))} tickers skipped", AMBER), unsafe_allow_html=True)
        st.write("")
    cov_cols = {"M_Score": "Beneish M-Score", "F_Score": "Piotroski F-Score", "EBIT_TEV": "EBIT/TEV", "FCF_Yield": "FCF yield",
                "FCFA_Avg": "FCF/Assets (avg)", "ROA_Avg": "ROA (avg)", "GM_Std": "Margin volatility"}
    cov = scored.groupby("Sector")[list(cov_cols)].apply(lambda g: g.notna().mean() * 100)
    fig = go.Figure(go.Heatmap(z=cov.values, x=list(cov_cols.values()), y=list(cov.index), text=np.round(cov.values).astype(int),
                               texttemplate="%{text}%", colorscale=[[0, "#3A0F1E"], [0.6, "#4B2C8F"], [1, CYAN]], zmin=0, zmax=100, showscale=False))
    fig.update_layout(title="Data completeness: % of companies with a value, by sector and metric")
    show(fig, 380)
    show_df(pd.DataFrame({
        "Metric": ["Beneish M-Score", "Piotroski F-Score", "EBIT/TEV and FCF yield", "Forward returns"],
        "Why a value can be missing": [
            "Yahoo omits a required line item (receivables, SG&A, long-term debt) or the prior-year comparative.",
            "Fewer than 8 of the 9 tests could be computed (for example no operating cash flow line).",
            "Total debt, cash or share count missing, or enterprise value is not positive.",
            "The holding period has not finished yet, or Yahoo has no price for that date."]}))
    st.caption("Missing values are left blank, never filled with zeros. Companies with blanks fail rules that need those values. "
               "This is a classroom screening tool, not investment advice.")
