"""
scoring.py - pure-pandas scoring, screening and backtest engine (no Streamlit inside,
so it can be tested on its own).  app.py imports everything from here.
"""
import warnings
import numpy as np
import pandas as pd

PILLARS = ["Manipulation", "Quality Decay", "Valuation Stretch", "Franchise Weakness"]
MIN_PEERS = 5      # a sector needs >= 5 valid values to be used as its own peer group
MIN_PILLARS = 3    # a company needs >= 3 of 4 pillars to receive a composite score

DEFAULTS = dict(
    w_m=25, w_q=25, w_v=30, w_f=20,
    scope="Whole universe",
    m_thr=-1.78, f_thr=3, ey_thr=3.0,
    comp_cut=65, red_cut=75, min_red=2, min_acad=1,
    buy_comp=35, buy_f=6, buy_ey=4.0,
)

PRESETS = {
    "Balanced (default)": {},
    "Conservative - fewer, stronger flags": dict(comp_cut=75, red_cut=80, min_red=2, min_acad=2, m_thr=-1.5, f_thr=2),
    "Aggressive - cast a wide net": dict(comp_cut=55, red_cut=65, min_red=1, min_acad=1, m_thr=-2.22, f_thr=4),
    "Forensic - manipulation focus": dict(w_m=55, w_q=20, w_v=10, w_f=15, comp_cut=60, min_red=1, min_acad=1, m_thr=-2.22),
    "Valuation hawk - priced for perfection": dict(w_m=10, w_q=20, w_v=55, w_f=15, comp_cut=60, ey_thr=4.0, min_red=1),
}


# ---------------------------------------------------------------- percentile ranks
def _rank(tmp, col, within_sector):
    s = tmp[col]
    uni = s.rank(pct=True)
    if not within_sector:
        return uni * 100
    sec = s.groupby(tmp["Sector"]).rank(pct=True)
    cnt = s.groupby(tmp["Sector"]).transform("count")
    return sec.where(cnt >= MIN_PEERS, uni) * 100


def pillar_scores(df, within_sector=False):
    """0-100 risk percentile per pillar (100 = worst in peer group)."""
    tmp = pd.DataFrame({
        "Sector": df["Sector"],
        "m": df["M_Score"],            # high M-Score = worse
        "q": -df["F_Score"],           # low F-Score = worse
        "v1": -df["EBIT_TEV"],         # low earnings yield = more expensive
        "v2": -df["FCF_Yield"],        # low FCF yield = more expensive
        "f1": -df["FCFA_Avg"],         # low FCF/Assets = weaker franchise
        "f2": -df["ROA_Avg"],          # low ROA = weaker franchise
        "f3": df["GM_Std"],            # unstable gross margin = weaker franchise
    }, index=df.index)
    r = lambda c: _rank(tmp, c, within_sector)
    out = pd.DataFrame(index=df.index)
    out["Manipulation"] = r("m")
    out["Quality Decay"] = r("q")
    out["Valuation Stretch"] = pd.concat([r("v1"), r("v2")], axis=1).mean(axis=1)
    out["Franchise Weakness"] = pd.concat([r("f1"), r("f2"), r("f3")], axis=1).mean(axis=1)
    return out


def explain(r):
    parts = []
    if r["Flag_M"]:
        parts.append(f"M-Score {r['M_Score']:.2f} (manipulation zone)")
    if r["Flag_F"]:
        parts.append(f"F-Score {int(r['F_Score'])}/9 (weak)")
    if r["Flag_V"]:
        parts.append(f"EBIT/TEV {r['EBIT_TEV'] * 100:.1f}% (expensive)")
    top = r[PILLARS].astype(float).dropna().sort_values(ascending=False)
    if len(top):
        parts.append(f"worst pillar: {top.index[0]} ({top.iloc[0]:.0f})")
    return "; ".join(parts)


def score_frame(df, p, within_sector=False):
    """Add pillar scores, composite, flags and SELL / BUY decisions to a frame."""
    d = df.copy().reset_index(drop=True)
    d[PILLARS] = pillar_scores(d, within_sector)
    w = pd.Series({"Manipulation": p["w_m"], "Quality Decay": p["w_q"],
                   "Valuation Stretch": p["w_v"], "Franchise Weakness": p["w_f"]}, dtype=float)
    if w.sum() == 0:
        w[:] = 1.0
    avail = d[PILLARS].notna()
    num = (d[PILLARS].fillna(0) * w).sum(axis=1)
    den = (avail * w).sum(axis=1).replace(0, np.nan)
    d["Composite"] = (num / den).where(avail.sum(axis=1) >= MIN_PILLARS)
    d["Red_Pillars"] = (d[PILLARS] >= p["red_cut"]).sum(axis=1)

    d["Flag_M"] = d["M_Score"] > p["m_thr"]
    d["Flag_F"] = d["F_Score"] <= p["f_thr"]
    d["Flag_V"] = (d["EBIT_TEV"] * 100) < p["ey_thr"]
    d["Academic_Flags"] = d[["Flag_M", "Flag_F", "Flag_V"]].sum(axis=1)

    d["Sell"] = ((d["Composite"] >= p["comp_cut"]) & (d["Red_Pillars"] >= p["min_red"])
                 & (d["Academic_Flags"] >= p["min_acad"]))
    d["Buy"] = ((d["Composite"] <= p["buy_comp"]) & (d["F_Score"] >= p["buy_f"])
                & ((d["EBIT_TEV"] * 100) >= p["buy_ey"]))
    d["Why"] = d.apply(explain, axis=1)
    return d


def sensitivity(df_scored, p, cuts=range(40, 100, 5)):
    """How many SELL flags would result at each composite cut-off (other filters held fixed)."""
    out = []
    for c in cuts:
        n = ((df_scored["Composite"] >= c) & (df_scored["Red_Pillars"] >= p["min_red"])
             & (df_scored["Academic_Flags"] >= p["min_acad"])).sum()
        out.append({"Composite cut-off": c, "SELL flags": int(n)})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- backtest
def backtest(hist, p, within_sector=False, horizon="12M", cohorts=None):
    """Point-in-time test: score each cohort with only information public at formation,
    then look at what the stocks did over the NEXT `horizon`."""
    col, bcol = f"Ret_{horizon}", f"Bench_{horizon}"
    h = hist.copy()
    h["Formation_Date"] = pd.to_datetime(h["Formation_Date"])
    h["Cohort"] = h["Formation_Date"].dt.year
    if cohorts is not None:
        h = h[h["Cohort"].isin(cohorts)]
    parts = []
    for coh, g in h.groupby("Cohort"):
        if len(g) < 15:
            continue
        s = score_frame(g, p, within_sector)
        s["Cohort"] = coh
        parts.append(s)
    if not parts:
        return None
    a = pd.concat(parts, ignore_index=True)
    a = a[a[col].notna() & a["Composite"].notna()].copy()
    if a.empty:
        return None
    a["Ret"] = a[col]
    a["Bench"] = a[bcol]
    a["Excess"] = a["Ret"] - a["Bench"]
    a["Quintile"] = a.groupby("Cohort")["Composite"].transform(
        lambda x: (pd.qcut(x.rank(method="first"), 5, labels=False) + 1) if len(x) >= 10 else np.nan)

    quint = a.pivot_table(index="Quintile", columns="Cohort", values="Ret", aggfunc="mean")
    quint["Pooled"] = a.groupby("Quintile")["Ret"].mean()

    def basket(mask, label):
        s = a[mask]
        if s.empty:
            return {"Basket": label, "Names": 0, "Avg return": np.nan, "Median return": np.nan,
                    "Avg excess vs SPY": np.nan, "% beat SPY": np.nan}
        return {"Basket": label, "Names": len(s), "Avg return": s["Ret"].mean(), "Median return": s["Ret"].median(),
                "Avg excess vs SPY": s["Excess"].mean(), "% beat SPY": (s["Excess"] > 0).mean()}

    table = pd.DataFrame([
        basket(a["Buy"], "BUY-flagged"),
        basket(a["Sell"], "SELL-flagged"),
        basket(~a["Sell"], "Not flagged"),
        basket(a["Quintile"] == 1, "Lowest-risk quintile (Q1)"),
        basket(a["Quintile"] == 5, "Highest-risk quintile (Q5)"),
        basket(pd.Series(True, index=a.index), "Whole universe (equal-weight)"),
    ])
    bench_avg = a["Bench"].mean()
    q = quint["Pooled"]
    spread = (q.get(5, np.nan) - q.get(1, np.nan)) if len(q) else np.nan
    b_ret = a.loc[a["Buy"], "Ret"].mean()
    s_ret = a.loc[a["Sell"], "Ret"].mean()
    return {"data": a, "quintiles": quint, "table": table, "bench": bench_avg, "spread": spread,
            "ls_spread": (b_ret - s_ret) if pd.notna(b_ret) and pd.notna(s_ret) else np.nan}


def basket_path(prices, tickers, form_dates, n=252, min_cover=0.8):
    """Average rebased (=100) price path, aligned on 'trading days since formation'."""
    arr = []
    for t, fd in zip(tickers, form_dates):
        if t not in prices.columns:
            continue
        s = prices[t].dropna()
        i = s.index.searchsorted(pd.Timestamp(fd))
        if i >= len(s):
            continue
        seg = s.iloc[i:i + n + 1].values.astype(float)
        seg = seg / seg[0] * 100
        arr.append(np.pad(seg, (0, n + 1 - len(seg)), constant_values=np.nan))
    if not arr:
        return None
    m = np.vstack(arr)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        path = np.nanmean(m, axis=0)
    cover = (~np.isnan(m)).sum(axis=0) / len(arr)
    path[cover < min_cover] = np.nan
    return path


# ---------------------------------------------------------------- helpers for the new tabs
def prep_hist(hist):
    h = hist.copy()
    h["Formation_Date"] = pd.to_datetime(h["Formation_Date"])
    h["Cohort"] = h["Formation_Date"].dt.year
    return h


def blind_sample(hist, p, within_sector, cohort, horizon, n, seed):
    """Random, point-in-time sample of one formation year.  Scores use ONLY information that was
    public at the formation date; the forward-return columns stay in the frame but are never shown
    until the user presses 'Reveal'."""
    h = prep_hist(hist)
    g = h[h["Cohort"] == cohort]
    if len(g) < 15:
        return None
    s = score_frame(g, p, within_sector)
    pool = s[s[f"Ret_{horizon}"].notna() & s["Composite"].notna()]
    if pool.empty:
        return None
    samp = pool.sample(min(n, len(pool)), random_state=int(seed)).reset_index(drop=True)
    samp.insert(0, "ID", [f"C{i + 1:02d}" for i in range(len(samp))])
    return samp


def letter_grade(z):
    if pd.isna(z):
        return "N/A"
    for cut, g in [(1.5, "A+"), (1.0, "A"), (0.5, "B"), (-0.5, "C"), (-1.0, "D")]:
        if z >= cut:
            return g
    return "F"


def stress_funnel(df, min_f, max_m, min_ey, need_fcf):
    """Sequential filters. Companies with a missing value FAIL the filter (never zero-filled)."""
    steps = [("Universe", len(df))]
    d = df[df["F_Score"] >= min_f]
    steps.append((f"F-Score >= {min_f}", len(d)))
    d = d[d["M_Score"] <= max_m]
    steps.append((f"M-Score <= {max_m:.2f}", len(d)))
    d = d[(d["EBIT_TEV"] * 100) >= min_ey]
    steps.append((f"EBIT/TEV >= {min_ey:.1f}%", len(d)))
    if need_fcf:
        d = d[d["FCF_Yield"] > 0]
        steps.append(("FCF yield > 0", len(d)))
    return steps, d


def stress_grid(df, max_m, need_fcf, f_levels, ey_levels):
    F, M = df["F_Score"].values, df["M_Score"].values
    EY, FY = (df["EBIT_TEV"] * 100).values, df["FCF_Yield"].values
    base = (M <= max_m) & (~np.isnan(M))
    if need_fcf:
        base = base & (FY > 0)
    grid = np.zeros((len(f_levels), len(ey_levels)), dtype=int)
    for i, f in enumerate(f_levels):
        for j, e in enumerate(ey_levels):
            grid[i, j] = int((base & (F >= f) & (EY >= e)).sum())
    return grid
