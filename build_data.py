"""
build_data.py  -  ACCT 3343 Long Analysis App  |  REAL-DATA PIPELINE (Yahoo Finance via yfinance)
=====================================================================================================
Run in Google Colab (or locally).  Every number comes from Yahoo Finance.  NOTHING is simulated.

Outputs (upload all four to GitHub next to app.py):
    universe.csv        latest fiscal year per company, valued at today's market cap
    history.csv         one row per company per fiscal year, point-in-time, with forward returns
    prices.csv.gz       daily adjusted closes (every ticker + SPY benchmark)
    data_manifest.json  provenance stamp (source, build time, counts) shown inside the app

Resumable: raw statements are cached in ./cache, so if Yahoo rate-limits you or Colab disconnects,
just run the cell again and it continues where it stopped.

Models (all from the course framework): Beneish M-Score, Piotroski F-Score, EBIT/TEV + FCF yield,
multi-year franchise power.  Missing inputs stay NaN (no fillna(0)).
"""
import os
import json
import time
import pickle
import warnings
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# CONFIGURATION  (edit these)
# --------------------------------------------------------------------------
PITCH_TICKERS = []        # <-- your 60-second-pitch ticker(s), e.g. ['NVDA']
LAG_DAYS = 90             # filing delay assumed between fiscal year-end and "public" (prevents look-ahead)
BENCHMARK = "SPY"
MAX_TICKERS = None        # e.g. 20 for a quick trial run
SLEEP = 1.0               # seconds between NEW downloads (free Yahoo tier rate-limits)
STRICT_NAN = True         # True = metric is NaN if ANY required input is missing
CACHE_DIR = "cache"

PER_SECTOR = 100
# GICS sector name -> Yahoo Finance sector name. Financials and Real Estate are left out on
# purpose: M-Score / F-Score / TEV are missing or misleading for them.
SECTORS = {
    "Information Technology": "Technology", "Health Care": "Healthcare",
    "Consumer Discretionary": "Consumer Cyclical", "Consumer Staples": "Consumer Defensive",
    "Industrials": "Industrials", "Energy": "Energy",
    "Communication Services": "Communication Services", "Materials": "Basic Materials",
    "Utilities": "Utilities",
}


def build_universe():
    """Largest US-listed, USD-reporting companies per sector, from Yahoo's screener.
    The list is saved so that re-runs use the same tickers."""
    path = "ticker_list.json"
    if os.path.exists(path):
        with open(path) as f:
            return {k: v for k, v in json.load(f).items() if k in SECTORS}
    out, seen = {}, set()
    for gics, yahoo in SECTORS.items():
        q = yf.EquityQuery("and", [
            yf.EquityQuery("eq", ["sector", yahoo]),
            yf.EquityQuery("is-in", ["exchange", "NMS", "NYQ", "NGM", "NCM", "ASE"])])
        picks, offset = [], 0
        while len(picks) < PER_SECTOR:
            quotes = yf.screen(q, offset=offset, size=250, sortField="intradaymarketcap",
                               sortAsc=False).get("quotes", [])
            if not quotes:
                break
            for x in quotes:
                name = x.get("longName") or x.get("shortName") or x["symbol"]
                if (x.get("quoteType", "EQUITY") != "EQUITY" or name in seen   # one share class only
                        or x.get("financialCurrency", "USD") != "USD"):        # avoid currency mismatch
                    continue
                seen.add(name)
                picks.append(x["symbol"])
                if len(picks) == PER_SECTOR:
                    break
            offset += 250
            time.sleep(SLEEP)
        print(f"  {gics}: {len(picks)} tickers")
        out[gics] = picks
    with open(path, "w") as f:
        json.dump(out, f)
    return out


# --------------------------------------------------------------------------
# SMALL HELPERS
# --------------------------------------------------------------------------
def safe_div(a, b):
    """a / b, or NaN if anything is missing or the denominator is 0."""
    try:
        if pd.isna(a) or pd.isna(b) or b == 0:
            return np.nan
        return float(a) / float(b)
    except Exception:
        return np.nan


def pick(df, names, col):
    """First non-NaN value among alternative Yahoo row names for one column."""
    if df is None or df.empty or col is None:
        return np.nan
    for n in names:
        if n in df.index:
            v = df.loc[n, col]
            if isinstance(v, pd.Series):
                v = v.iloc[0]
            if pd.notna(v):
                return float(v)
    return np.nan


def nearest_col(df, date, tol_days):
    """Column of df whose date is closest to `date` (within tolerance)."""
    if df is None or df.empty:
        return None
    cols = pd.to_datetime(df.columns)
    diffs = np.abs((cols - pd.Timestamp(date)).days)
    j = int(np.argmin(diffs))
    return df.columns[j] if diffs[j] <= tol_days else None


def mean_if(vals, min_n):
    v = [x for x in vals if pd.notna(x)]
    return float(np.mean(v)) if len(v) >= min_n else np.nan


def std_if(vals, min_n):
    v = [x for x in vals if pd.notna(x)]
    return float(np.std(v, ddof=1)) if len(v) >= min_n else np.nan


# --------------------------------------------------------------------------
# STEP 1: pull one fiscal year of raw line items
# --------------------------------------------------------------------------
def extract_year(bs, fin, cf, date):
    cb, ci, cc = nearest_col(bs, date, 10), nearest_col(fin, date, 45), nearest_col(cf, date, 45)
    d = {"Date": pd.Timestamp(date)}
    # balance sheet
    d["TA"] = pick(bs, ["Total Assets"], cb)
    d["CA"] = pick(bs, ["Current Assets"], cb)
    d["CL"] = pick(bs, ["Current Liabilities"], cb)
    d["PPE"] = pick(bs, ["Net PPE", "Property Plant Equipment Net"], cb)
    d["REC"] = pick(bs, ["Accounts Receivable", "Receivables", "Gross Accounts Receivable"], cb)
    d["LTD"] = pick(bs, ["Long Term Debt", "Long Term Debt And Capital Lease Obligation"], cb)
    d["TD"] = pick(bs, ["Total Debt"], cb)
    d["CASH"] = pick(bs, ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"], cb)
    d["SHARES"] = pick(bs, ["Ordinary Shares Number", "Share Issued"], cb)
    # income statement
    d["REV"] = pick(fin, ["Total Revenue", "Operating Revenue"], ci)
    cogs = pick(fin, ["Cost Of Revenue", "Reconciled Cost Of Revenue"], ci)
    gp = pick(fin, ["Gross Profit"], ci)
    d["GP"] = gp if pd.notna(gp) else (d["REV"] - cogs if pd.notna(d["REV"]) and pd.notna(cogs) else np.nan)
    sga = pick(fin, ["Selling General And Administration"], ci)
    if pd.isna(sga):                                   # fallback: selling/marketing + G&A reported separately
        sm = pick(fin, ["Selling And Marketing Expense"], ci)
        ga = pick(fin, ["General And Administrative Expense"], ci)
        sga = sm + ga if pd.notna(sm) and pd.notna(ga) else np.nan
    d["SGA"] = sga
    d["NI"] = pick(fin, ["Net Income", "Net Income Common Stockholders"], ci)
    nico = pick(fin, ["Net Income From Continuing Operation Net Minority Interest", "Net Income Continuous Operations"], ci)
    d["NICO"] = nico if pd.notna(nico) else d["NI"]
    d["EBIT"] = pick(fin, ["EBIT", "Operating Income"], ci)
    dep = pick(cf, ["Depreciation And Amortization", "Depreciation Amortization Depletion", "Depreciation"], cc)
    d["DEP"] = dep if pd.notna(dep) else pick(fin, ["Reconciled Depreciation"], ci)
    # cash flow
    d["CFO"] = pick(cf, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"], cc)
    fcf = pick(cf, ["Free Cash Flow"], cc)
    capex = pick(cf, ["Capital Expenditure"], cc)
    d["FCF"] = fcf if pd.notna(fcf) else (d["CFO"] + capex if pd.notna(d["CFO"]) and pd.notna(capex) else np.nan)
    return d


# --------------------------------------------------------------------------
# STEP 2: the textbook models
# --------------------------------------------------------------------------
def beneish(c, p):
    """Beneish (1999) 8-variable M-Score.  Higher = more likely earnings manipulation."""
    comp = {}
    comp["DSRI"] = safe_div(safe_div(c["REC"], c["REV"]), safe_div(p["REC"], p["REV"]))
    comp["GMI"] = safe_div(safe_div(p["GP"], p["REV"]), safe_div(c["GP"], c["REV"]))
    comp["AQI"] = safe_div(1 - safe_div(c["CA"] + c["PPE"], c["TA"]),
                           1 - safe_div(p["CA"] + p["PPE"], p["TA"]))
    comp["SGI"] = safe_div(c["REV"], p["REV"])
    comp["DEPI"] = safe_div(safe_div(p["DEP"], p["DEP"] + p["PPE"]),
                            safe_div(c["DEP"], c["DEP"] + c["PPE"]))
    comp["SGAI"] = safe_div(safe_div(c["SGA"], c["REV"]), safe_div(p["SGA"], p["REV"]))
    comp["LVGI"] = safe_div(safe_div(c["CL"] + c["LTD"], c["TA"]),
                            safe_div(p["CL"] + p["LTD"], p["TA"]))
    comp["TATA"] = safe_div(c["NICO"] - c["CFO"], c["TA"])
    vals = pd.Series(comp)
    if STRICT_NAN and vals.isna().any():
        m = np.nan
    else:
        v = vals.fillna({"TATA": 0.0}).fillna(1.0)       # only reachable if STRICT_NAN=False
        m = (-4.84 + 0.920 * v["DSRI"] + 0.528 * v["GMI"] + 0.404 * v["AQI"] + 0.892 * v["SGI"]
             + 0.115 * v["DEPI"] - 0.172 * v["SGAI"] + 4.679 * v["TATA"] - 0.327 * v["LVGI"])
    comp["M_Score"] = m
    return comp


def piotroski(c, p):
    """Piotroski (2000) F-Score: nine 0/1 tests.  Higher = stronger / improving firm."""
    def debt(y):
        return y["LTD"] if pd.notna(y["LTD"]) else y["TD"]

    roa_c, roa_p = safe_div(c["NI"], c["TA"]), safe_div(p["NI"], p["TA"])
    lev_c, lev_p = safe_div(debt(c), c["TA"]), safe_div(debt(p), p["TA"])
    cr_c, cr_p = safe_div(c["CA"], c["CL"]), safe_div(p["CA"], p["CL"])
    gm_c, gm_p = safe_div(c["GP"], c["REV"]), safe_div(p["GP"], p["REV"])
    at_c, at_p = safe_div(c["REV"], c["TA"]), safe_div(p["REV"], p["TA"])

    def t(cond_inputs, fn):
        return float(fn()) if all(pd.notna(x) for x in cond_inputs) else np.nan

    tests = {
        "F1_ROA_pos": t([roa_c], lambda: roa_c > 0),
        "F2_CFO_pos": t([c["CFO"]], lambda: c["CFO"] > 0),
        "F3_dROA_pos": t([roa_c, roa_p], lambda: roa_c > roa_p),
        "F4_CFO_gt_NI": t([c["CFO"], c["NI"]], lambda: c["CFO"] > c["NI"]),
        "F5_dLeverage_neg": t([lev_c, lev_p], lambda: lev_c < lev_p),
        "F6_dCurrentRatio_pos": t([cr_c, cr_p], lambda: cr_c > cr_p),
        "F7_No_Dilution": t([c["SHARES"], p["SHARES"]], lambda: c["SHARES"] <= p["SHARES"] * 1.005),
        "F8_dGrossMargin_pos": t([gm_c, gm_p], lambda: gm_c > gm_p),
        "F9_dAssetTurnover_pos": t([at_c, at_p], lambda: at_c > at_p),
    }
    s = pd.Series(tests)
    n = s.notna().sum()
    tests["F_Score"] = round(float(s.sum()) * 9 / n) if n >= 8 else np.nan   # >=8 of 9 tests required
    return tests


def franchise(years, i):
    """Franchise power from all fiscal years up to and including year i (no look-ahead)."""
    past = years[i:]
    fcfa = [safe_div(y["FCF"], y["TA"]) for y in past]
    roa = [safe_div(y["NI"], y["TA"]) for y in past]
    gm = [safe_div(y["GP"], y["REV"]) for y in past]
    return {"FCFA_Avg": mean_if(fcfa, 2), "ROA_Avg": mean_if(roa, 2), "GM_Std": std_if(gm, 3)}


def valuation(c, mcap):
    tev = (mcap + c["TD"] - c["CASH"]) if all(pd.notna(x) for x in (mcap, c["TD"], c["CASH"])) else np.nan
    return {
        "Market_Cap": mcap,
        "TEV": tev,
        "EBIT_TEV": safe_div(c["EBIT"], tev) if pd.notna(tev) and tev > 0 else np.nan,
        "FCF_Yield": safe_div(c["FCF"], mcap) if pd.notna(mcap) and mcap > 0 else np.nan,
    }


# --------------------------------------------------------------------------
# STEP 3: prices
# --------------------------------------------------------------------------
def download_prices(symbols):
    """Download in batches of 100 to reduce rate-limit failures."""
    parts = []
    for k in range(0, len(symbols), 100):
        parts.append(_download_batch(symbols[k:k + 100]))
        time.sleep(5)
    return pd.concat(parts, axis=1).sort_index()


def _download_batch(symbols):
    start = pd.Timestamp.today().normalize() - pd.DateOffset(years=5, months=6)
    raw = yf.download(symbols, start=start, auto_adjust=True, progress=False, threads=True)
    px = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    if isinstance(px, pd.Series):
        px = px.to_frame(symbols[0])
    px.index = pd.to_datetime(px.index).tz_localize(None)
    return px.sort_index().dropna(how="all")


def price_on_or_after(px, symbol, date):
    if symbol not in px.columns:
        return np.nan, pd.NaT
    s = px[symbol].dropna()
    i = s.index.searchsorted(pd.Timestamp(date))
    if i >= len(s):
        return np.nan, pd.NaT
    return float(s.iloc[i]), s.index[i]


def forward_returns(px, symbol, form_date):
    """3M / 6M / 12M / to-date returns from the first trading day on/after form_date."""
    out = {}
    p0, d0 = price_on_or_after(px, symbol, form_date)
    last_date = px[symbol].dropna().index.max() if symbol in px.columns and px[symbol].notna().any() else pd.NaT
    for label, months in (("3M", 3), ("6M", 6), ("12M", 12)):
        end = pd.Timestamp(form_date) + pd.DateOffset(months=months)
        if pd.notna(p0) and pd.notna(last_date) and end <= last_date:
            p1, _ = price_on_or_after(px, symbol, end)
            out[f"Ret_{label}"] = p1 / p0 - 1 if pd.notna(p1) else np.nan
        else:
            out[f"Ret_{label}"] = np.nan
    if pd.notna(p0) and pd.notna(last_date) and (last_date - pd.Timestamp(form_date)).days > 30:
        out["Ret_ToDate"] = float(px[symbol].dropna().iloc[-1]) / p0 - 1
    else:
        out["Ret_ToDate"] = np.nan
    return out, p0


# --------------------------------------------------------------------------
# STEP 4: fetch (cached) + assemble
# --------------------------------------------------------------------------
def current_mcap(t):
    try:
        fi = t.fast_info
        for k in ("market_cap", "marketCap"):
            try:
                v = fi[k]
                if v is not None and float(v) > 0:
                    return float(v)
            except Exception:
                pass
    except Exception:
        pass
    return np.nan


def fetch_raw(symbol, retries=4):
    """Download (or load from cache) the raw statements for one ticker."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"{symbol}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f), False
    err = None
    for a in range(retries):
        try:
            t = yf.Ticker(symbol)
            bs, fin, cf = t.balance_sheet, t.financials, t.cashflow
            if bs is None or bs.empty or fin is None or fin.empty or cf is None or cf.empty:
                raise ValueError("empty statements (ticker delisted / renamed / no data)")
            try:
                name = (t.info or {}).get("shortName") or symbol
            except Exception:
                name = symbol
            raw = {"bs": bs.sort_index(axis=1, ascending=False), "fin": fin.sort_index(axis=1, ascending=False),
                   "cf": cf.sort_index(axis=1, ascending=False), "name": name, "mcap": current_mcap(t)}
            with open(path, "wb") as f:
                pickle.dump(raw, f)
            return raw, True
        except ValueError as e:                       # empty statements: retrying will not help
            err = e
            break
        except Exception as e:
            err = e
            msg = str(e).lower()
            wait = 45 if ("too many" in msg or "429" in msg or "rate" in msg) else 3 * (a + 1)
            print(f"      retry in {wait}s ({str(e)[:60]})")
            time.sleep(wait)
    raise err


def main():
    pairs, seen = [], set()
    universe_map = build_universe()
    for sector, tks in universe_map.items():
        for tk in tks:
            if tk in PITCH_TICKERS or tk in seen:
                continue
            seen.add(tk)
            pairs.append((sector, tk))
    if MAX_TICKERS:
        pairs = pairs[:MAX_TICKERS]
    print(f"Universe: {len(pairs)} tickers across {len(universe_map)} sectors (pitch tickers excluded: {PITCH_TICKERS})")

    print("Downloading prices ...")
    px = download_prices([t for _, t in pairs] + [BENCHMARK])
    print(f"  price table: {px.shape[0]} days x {px.shape[1]} tickers, last date {px.index.max().date()}")

    hist_rows, uni_rows, failed = [], [], []
    for n, (sector, sym) in enumerate(pairs, 1):
        try:
            raw, fresh = fetch_raw(sym)
            print(f"[{n}/{len(pairs)}] {sym:6s} {'downloaded' if fresh else 'from cache'}")
            bs, fin, cf = raw["bs"], raw["fin"], raw["cf"]
            years = [extract_year(bs, fin, cf, d) for d in pd.to_datetime(bs.columns)]
            years = [y for y in years if pd.notna(y["TA"]) or pd.notna(y["REV"])]      # drop empty trailing columns
            if len(years) < 2:
                raise ValueError("fewer than 2 usable fiscal years")
            last_price = float(px[sym].dropna().iloc[-1]) if sym in px.columns and px[sym].notna().any() else np.nan

            for i in range(len(years) - 1):
                c, p = years[i], years[i + 1]
                form_date = c["Date"] + pd.Timedelta(days=LAG_DAYS)
                rets, p0 = forward_returns(px, sym, form_date)
                bench, _ = forward_returns(px, BENCHMARK, form_date)
                mcap_form = p0 * c["SHARES"] if pd.notna(p0) and pd.notna(c["SHARES"]) else np.nan

                row = {"Ticker": sym, "Company": raw["name"], "Sector": sector,
                       "FY_End": c["Date"].date(), "Formation_Date": form_date.date(),
                       "Revenue": c["REV"], "EBIT": c["EBIT"], "Net_Income": c["NI"], "CFO": c["CFO"],
                       "Total_Assets": c["TA"], "Gross_Margin": safe_div(c["GP"], c["REV"]),
                       "ROA": safe_div(c["NI"], c["TA"]),
                       "Rev_Growth": safe_div(c["REV"], p["REV"]) - 1 if pd.notna(safe_div(c["REV"], p["REV"])) else np.nan,
                       "Debt_Assets": safe_div(c["TD"], c["TA"]), "Current_Ratio": safe_div(c["CA"], c["CL"])}
                row.update(beneish(c, p))
                row.update(piotroski(c, p))
                row.update(franchise(years, i))
                row.update(valuation(c, mcap_form))
                row.update(rets)
                row.update({f"Bench_{k[4:]}": v for k, v in bench.items()})
                hist_rows.append(row)

                if i == 0:                                         # latest FY, valued at TODAY's market cap
                    cur_cap = raw["mcap"] if pd.notna(raw["mcap"]) else (last_price * c["SHARES"]
                                                                          if pd.notna(last_price) and pd.notna(c["SHARES"]) else np.nan)
                    urow = dict(row)
                    urow.update(valuation(c, cur_cap))
                    urow["Last_Price"] = last_price
                    uni_rows.append(urow)
            if fresh:
                time.sleep(SLEEP)
        except Exception as e:
            failed.append((sym, str(e)[:70]))
            print(f"   !! {sym} skipped: {str(e)[:70]}")

    if not uni_rows:
        raise SystemExit("No data downloaded - check your internet / Yahoo rate limit and run the cell again.")
    universe, history = pd.DataFrame(uni_rows), pd.DataFrame(hist_rows)
    universe.to_csv("universe.csv", index=False)
    history.to_csv("history.csv", index=False)
    px.round(2).to_csv("prices.csv.gz", index_label="Date")

    manifest = {"source": "Yahoo Finance (yfinance)", "yfinance_version": getattr(yf, "__version__", "?"),
                "built_utc": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M"),
                "n_companies": int(len(universe)), "n_company_years": int(len(history)),
                "price_last_date": str(px.index.max().date()), "lag_days": LAG_DAYS,
                "formation_years": sorted({int(pd.Timestamp(d).year) for d in history["Formation_Date"]}),
                "failed_tickers": [s for s, _ in failed], "simulated": False}
    with open("data_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print("\n================ DATA QUALITY REPORT ================")
    print(f"companies: {len(universe)} | company-years: {len(history)} | failed/skipped: {len(failed)}")
    print(f"formation years available: {manifest['formation_years']}")
    cover = universe[["M_Score", "F_Score", "EBIT_TEV", "FCF_Yield", "FCFA_Avg", "ROA_Avg", "GM_Std"]].notna().mean() * 100
    print("Coverage (% of companies with a value):")
    print(cover.round(0).astype(int).to_string())
    print("\nCompanies per sector:")
    print(universe["Sector"].value_counts().to_string())
    if failed:
        print("\nSkipped tickers: " + ", ".join(f"{s}" for s, _ in failed))

    try:                                                            # Colab convenience
        from google.colab import files
        for f in ("universe.csv", "history.csv", "prices.csv.gz", "data_manifest.json"):
            files.download(f)
    except Exception:
        print("\n(Not in Colab - the four files are in the working folder.)")


if __name__ == "__main__":
    main()
