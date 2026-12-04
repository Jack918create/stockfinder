# -*- coding: utf-8 -*-
"""Demand Zone Trade Finder - Streamlit app (deploy on Streamlit Community Cloud)."""
import datetime
import io
import time

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Demand Zone Trade Finder", page_icon="📈", layout="wide")

OHLC = ["Open", "High", "Low", "Close"]
AGG = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
RANK = {"Daily": 0, "Weekly": 1, "Monthly": 2, "Quarterly": 3, "Half-Yearly": 4, "Yearly": 5}
ALL_TFS = ["Yearly", "Half-Yearly", "Quarterly", "Monthly", "Weekly", "Daily"]


# ============================ ZONE ENGINE ====================================
def find_zones(df, cfg):
    """Runs the Pine logic bar by bar on COMPLETED candles (last candle is still forming)."""
    o, h, l, c = (df[x].to_numpy(float) for x in OHLC)
    n_bars = len(df)
    MAX_BASE, MIN_BASE = cfg["MAX_BASE"], cfg["MIN_BASE"]
    if n_bars < MAX_BASE + 6:
        return []
    prev_c = np.r_[np.nan, c[:-1]]
    tr = np.where(np.isnan(prev_c), h - l,
                  np.maximum(h - l, np.maximum(abs(h - prev_c), abs(l - prev_c))))
    atr = pd.Series(tr).ewm(alpha=1.0 / cfg["ATR_LEN"], adjust=False).mean().to_numpy()
    body, rng = abs(c - o), h - l
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(rng > 0, body / rng, 0.0)
    exc = (rng > 0) & (ratio > cfg["EXC_BODY"])
    bse = (rng == 0) | (ratio < cfg["BASE_BODY"]) | (body < cfg["BASE_SMALL_ATR"] * atr)
    grn = c > o
    gap = np.r_[np.nan, o[1:] - h[:-1]]

    zones = []
    last_done = n_bars - 2
    for i in range(MAX_BASE + 3, last_done + 1):
        for z in zones:
            if not z["active"]:
                continue
            if c[i] < z["dist"]:
                z["active"] = False
                continue
            if z["first"]:
                z["first"] = False
                if exc[i] and grn[i] and z["strength"] < 2:
                    z["strength"] = 2.0
            touching = l[i] <= z["prox"]
            if touching and not z["inside"]:
                z["tests"] += 1
                z["inside"] = True
            elif not touching:
                z["inside"] = False

        n = 0
        for k in range(1, MAX_BASE + 2):
            if bse[i - k]:
                n += 1
            else:
                break
        if not (MIN_BASE <= n <= MAX_BASE):
            continue
        li = i - n - 1
        li_body = abs(c[li] - o[li])
        li_ok = (exc[li] or not bse[li]) and li_body >= cfg["LEGIN_MIN_ATR"] * atr[i]
        li_red, li_green = c[li] < o[li], c[li] > o[li]
        if not (li_ok and (li_red or li_green)):
            continue
        gap_now = (not np.isnan(gap[i])) and gap[i] > 0 and gap[i] >= cfg["GAP_MIN_ATR"] * atr[i]
        lo_exc = exc[i] and grn[i] and body[i] >= cfg["LEGOUT_MIN_ATR"] * atr[i]
        lo_gap = gap_now and c[i] >= o[i]
        if not (lo_exc or lo_gap):
            continue
        need = {"top": max(o[li], c[li]), "midpoint": (o[li] + c[li]) / 2,
                "close": c[li], "off": -np.inf}[cfg["CLOSE_RULE"]]
        if c[i] <= need:
            continue
        if n > cfg["MULTI_FROM"] and not (lo_gap or (grn[i] and body[i] >= cfg["MULTI_LEGOUT_ATR"] * atr[i])):
            continue
        base = range(i - n, i)
        prox = max(max(o[j], c[j]) for j in base)
        dist = min(l[j] for j in base)
        exc_mode = cfg["EXCEPTIONAL"]
        if exc_mode == "legin":
            dist = min(dist, l[li])
        elif exc_mode == "legout":
            dist = min(dist, l[i])
        elif exc_mode == "auto":
            dist = min(dist, l[li], l[i])
        if prox <= dist:
            continue
        zones.append(dict(prox=prox, dist=dist, tests=0, inside=False, active=True, first=True,
                          strength=2.0 if gap_now else 1.0,
                          base_sc=2.0 if n <= 3 else (1.0 if n <= 5 else 0.0),
                          pattern="DBR" if li_red else "RBR",
                          left=df.index[i - n].date()))
    return [z for z in zones if z["active"]]


def zone_score(z):
    fresh = 3.0 if z["tests"] == 0 else (1.5 if z["tests"] == 1 else 0.0)
    return fresh + z["strength"] + z["base_sc"]


def classify(z, low, close, cfg):
    top_r = z["prox"] * (1 + cfg["REACT_PCT"] / 100)
    if low <= top_r and close >= z["dist"]:
        return "REACTING", 0.0
    if top_r < close <= z["prox"] * (1 + cfg["APPROACH_PCT"] / 100):
        return "APPROACHING", (close - z["prox"]) / close * 100
    return None, None


# ============================== DATA LAYER ===================================
def parse_symbol_df(df):
    df.columns = [c.strip().upper() for c in df.columns]
    if "SYMBOL" in df.columns:
        if "SERIES" in df.columns:
            df = df[df["SERIES"].astype(str).str.strip() == "EQ"]
        return df["SYMBOL"].astype(str).str.strip().tolist()
    return df.iloc[:, 0].astype(str).str.strip().tolist()


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def download_nse_list():
    r = requests.get("https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
                     headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    r.raise_for_status()
    return parse_symbol_df(pd.read_csv(io.StringIO(r.text)))


@st.cache_data(ttl=3600, show_spinner=False)
def dl(tickers, interval, period):
    for _ in range(3):
        try:
            return yf.download(list(tickers), period=period, interval=interval, group_by="ticker",
                               auto_adjust=False, threads=True, progress=False)
        except Exception:
            time.sleep(3)
    return None


def pick(d, tk):
    if d is None or len(d) == 0:
        return None
    try:
        x = d[tk] if isinstance(d.columns, pd.MultiIndex) else d
    except KeyError:
        return None
    x = x[OHLC + ["Volume"]].dropna(subset=OHLC)
    if x.empty:
        return None
    x.index = pd.to_datetime(x.index).tz_localize(None)
    return x


def build_frames(mo, wk, dy):
    m = mo[OHLC]
    g = m.groupby([m.index.year, (m.index.month > 6).astype(int)])
    half = g.agg(AGG).dropna()
    half.index = g.apply(lambda x: x.index[0]).values
    return {"Monthly": m,
            "Quarterly": m.resample("QS").agg(AGG).dropna(),
            "Half-Yearly": half,
            "Yearly": m.resample("YS").agg(AGG).dropna(),
            "Weekly": wk[OHLC], "Daily": dy[OHLC]}


def evaluate(sym, mo, wk, dy, cfg):
    if len(mo) < 12 or len(wk) < 30 or len(dy) < 30:
        return None
    close, low = float(dy["Close"].iloc[-1]), float(dy["Low"].iloc[-1])
    turnover = float((dy["Close"] * dy["Volume"]).tail(60).mean()) / 1e7
    if close < cfg["MIN_PRICE"] or turnover < cfg["MIN_TURNOVER_CR"]:
        return None
    fr = build_frames(mo, wk, dy)
    tfs = cfg["SCAN_TFS"]

    cands = {}
    for tf in tfs:
        lst = []
        for z in find_zones(fr[tf], cfg):
            if z["tests"] > cfg["MAX_TESTS"]:
                continue
            st_, dp = classify(z, low, close, cfg)
            if st_ in cfg["STATUS_OK"]:
                lst.append((st_, z, dp))
        if lst:
            lst.sort(key=lambda t: (t[0] == "REACTING", -t[1]["tests"], zone_score(t[1])), reverse=True)
            cands[tf] = lst
    if not cands:
        return None
    best = {tf: lst[0] for tf, lst in cands.items()}

    conf = {}
    for tf, (_, hz, _) in best.items():
        lows = [t for t in cands if RANK[t] < RANK[tf] and
                any(z["dist"] <= hz["prox"] and z["prox"] >= hz["dist"] for _, z, _ in cands[t])]
        if lows:
            conf[tf] = lows

    f = lambda s: 1.0 if s == "REACTING" else cfg["APPROACH_FACTOR"]
    pts = sum(f(s) * (cfg["WEIGHT"][tf] + (1 if z["tests"] == 0 else 0)) for tf, (s, z, _) in best.items())
    if conf:
        pts += cfg["CONFIRM_BONUS"]
    last, prev = dy.iloc[-1], dy.iloc[-2]
    bullish = bool(last["Close"] > last["Open"] and last["Close"] > prev["Close"])
    pts += 1 if bullish else 0

    top = max(best, key=lambda t: RANK[t])
    tst, tz, _ = best[top]
    if top in conf and tz["tests"] == 0 and tst == "REACTING":
        grade = "A"
    elif top in conf or (tz["tests"] == 0 and tst == "REACTING"):
        grade = "B"
    else:
        grade = "C"

    row = dict(Stock=sym, Price=round(close, 2), Grade=grade, Score=round(pts, 1),
               Zones=", ".join(sorted(best, key=lambda t: -RANK[t])), TopTF=top,
               Confirmed_by=", ".join(conf.get(top, [])) or "-",
               TopZone_low=round(tz["dist"], 2), TopZone_high=round(tz["prox"], 2),
               Risk_pct_to_SL=round((close - tz["dist"]) / close * 100, 2),
               BullishDay=bullish, TurnoverCr=round(turnover, 1))
    for tf in tfs:
        if tf in best:
            s_, z, _ = best[tf]
            row[tf] = s_[0]
            row[tf + "_tests"] = z["tests"]
            row[tf + "_zone"] = f'{z["dist"]:.2f}-{z["prox"]:.2f}'
        else:
            row[tf], row[tf + "_tests"], row[tf + "_zone"] = "", None, ""
    return row


# ================================== UI =======================================
st.title("📈 Demand Zone Trade Finder")
st.caption("Scans NSE/BSE stocks for demand zones across Yearly → Daily time frames, "
           "and ranks stocks that are reacting from / approaching those zones.")

with st.sidebar:
    st.header("⚙️ Settings")

    st.subheader("1. Stocks")
    uni = st.radio("Universe", ["All NSE EQ stocks", "My list (type / paste)", "Upload CSV"], index=1)
    my_list = ""
    upload = None
    if uni == "My list (type / paste)":
        my_list = st.text_area("Symbols (comma, space or new line separated)",
                               "RELIANCE, TCS, INFY, HDFCBANK, ICICIBANK, SBIN, ITC, LT, AXISBANK, JSL", height=110)
    elif uni == "Upload CSV":
        upload = st.file_uploader("EQUITY_L.csv or any CSV with a SYMBOL column", type="csv")
    suffix = st.selectbox("Exchange", [".NS", ".BO"], format_func=lambda x: "NSE (.NS)" if x == ".NS" else "BSE (.BO)")
    c1, c2 = st.columns(2)
    start_at = c1.number_input("Start at", 0, 10000, 0, step=50)
    end_at = c2.number_input("End at (0 = all)", 0, 10000, 0, step=50)
    batch = st.slider("Batch size", 5, 100, 50, step=5, help="Symbols downloaded per request.")

    st.subheader("2. Time frames")
    scan_tfs = st.multiselect("Scan time frames", ALL_TFS, default=ALL_TFS)
    show_only = st.multiselect("Show only stocks with a zone in…", ALL_TFS, default=[],
                               help="Empty = show everything.")

    st.subheader("3. Filters")
    status_ok = st.multiselect("Status", ["REACTING", "APPROACHING"], default=["REACTING", "APPROACHING"])
    max_tests = st.number_input("Max zone tests", 0, 99, 99, help="99 = keep all zones.")
    min_price = st.number_input("Min price (₹)", 0.0, 100000.0, 0.0)
    min_turnover = st.number_input("Min avg turnover (₹ Cr, 60d)", 0.0, 10000.0, 0.0, step=0.5)
    react_pct = st.number_input("Reacting: within % above zone top", 0.0, 20.0, 1.5, step=0.1)
    approach_pct = st.number_input("Approaching: within % of zone top", 0.0, 50.0, 5.0, step=0.5)

    with st.expander("4. Scoring"):
        w = {}
        defaults = {"Yearly": 4.0, "Half-Yearly": 3.0, "Quarterly": 3.0, "Monthly": 2.0, "Weekly": 1.5, "Daily": 1.0}
        for tf in ALL_TFS:
            w[tf] = st.number_input(f"Weight – {tf}", 0.0, 20.0, defaults[tf], step=0.5, key=f"w_{tf}")
        approach_factor = st.slider("Approaching earns this fraction of Reacting", 0.0, 1.0, 0.5, 0.05)
        confirm_bonus = st.number_input("Confirmation bonus (lower TF zone inside higher TF zone)", 0.0, 20.0, 3.0, step=0.5)

    with st.expander("5. Candle / zone rules"):
        exc_body = st.slider("EXC_BODY (exciting candle body ratio >)", 0.0, 1.0, 0.50, 0.05)
        base_body = st.slider("BASE_BODY (base candle body ratio <)", 0.0, 1.0, 0.50, 0.05)
        min_base, max_base = st.slider("Base candles (min – max)", 1, 12, (1, 8))
        atr_len = st.number_input("ATR length", 2, 100, 14)
        base_small_atr = st.number_input("BASE_SMALL_ATR (body < x ATR also counts as base)", 0.0, 5.0, 0.5, step=0.1)
        multi_from = st.number_input("MULTI_FROM (stricter legout above this many base candles)", 1, 12, 3)
        multi_legout_atr = st.number_input("MULTI_LEGOUT_ATR", 0.0, 5.0, 1.0, step=0.1)
        legin_min_atr = st.number_input("LEGIN_MIN_ATR", 0.0, 5.0, 0.0, step=0.1)
        legout_min_atr = st.number_input("LEGOUT_MIN_ATR", 0.0, 5.0, 0.0, step=0.1)
        gap_min_atr = st.number_input("GAP_MIN_ATR", 0.0, 5.0, 0.3, step=0.1)
        close_rule = st.selectbox("CLOSE_RULE (legout must close above legin…)",
                                  ["midpoint", "top", "close", "off"], index=0)
        exceptional = st.selectbox("EXCEPTIONAL (extend zone bottom to wick)",
                                   ["legout", "off", "legin", "auto"], index=0)

    run = st.button("🔍 Scan now", type="primary", use_container_width=True)

cfg = dict(
    SCAN_TFS=scan_tfs, STATUS_OK=set(status_ok), MAX_TESTS=max_tests, MIN_PRICE=min_price,
    MIN_TURNOVER_CR=min_turnover, REACT_PCT=react_pct, APPROACH_PCT=approach_pct,
    WEIGHT=w, APPROACH_FACTOR=approach_factor, CONFIRM_BONUS=confirm_bonus,
    EXC_BODY=exc_body, BASE_BODY=base_body, MIN_BASE=min_base, MAX_BASE=max_base, ATR_LEN=int(atr_len),
    BASE_SMALL_ATR=base_small_atr, MULTI_FROM=multi_from, MULTI_LEGOUT_ATR=multi_legout_atr,
    LEGIN_MIN_ATR=legin_min_atr, LEGOUT_MIN_ATR=legout_min_atr, GAP_MIN_ATR=gap_min_atr,
    CLOSE_RULE=close_rule, EXCEPTIONAL=exceptional,
)


def get_symbols():
    if uni == "My list (type / paste)":
        raw = my_list.replace(",", " ").split()
        return [s.strip().upper() for s in raw if s.strip()]
    if uni == "Upload CSV":
        if upload is None:
            st.warning("Upload a CSV first.")
            return []
        return parse_symbol_df(pd.read_csv(upload))
    try:
        return download_nse_list()
    except Exception as e:
        st.error(f"Couldn't download the NSE list automatically ({e}). "
                 "Download EQUITY_L.csv from nseindia.com and use the 'Upload CSV' option.")
        return []


if run:
    if not scan_tfs:
        st.error("Select at least one time frame.")
        st.stop()
    if not status_ok:
        st.error("Select at least one status.")
        st.stop()
    syms = get_symbols()
    syms = syms[int(start_at): (int(end_at) or None)]
    if not syms:
        st.stop()

    st.info(f"Scanning {len(syms)} symbols…")
    bar, status_box = st.progress(0.0), st.empty()
    rows, fails, t0 = [], 0, time.time()
    for b in range(0, len(syms), batch):
        chunk = syms[b:b + batch]
        tks = tuple(s + suffix for s in chunk)
        mo_all, wk_all, dy_all = dl(tks, "1mo", "max"), dl(tks, "1wk", "10y"), dl(tks, "1d", "3y")
        for s in chunk:
            try:
                mo, wk, dy = pick(mo_all, s + suffix), pick(wk_all, s + suffix), pick(dy_all, s + suffix)
                if mo is None or wk is None or dy is None:
                    fails += 1
                    continue
                r = evaluate(s, mo, wk, dy, cfg)
                if r:
                    rows.append(r)
            except Exception:
                fails += 1
        done = min(b + batch, len(syms))
        bar.progress(done / len(syms))
        status_box.write(f"{done}/{len(syms)} done · listed: {len(rows)} · no-data/errors: {fails} · {int(time.time() - t0)}s")
        time.sleep(0.5)

    df = pd.DataFrame(rows)
    if not df.empty and show_only:
        df = df[df[show_only].ne("").any(axis=1)]
    st.session_state["results"] = df
    st.session_state["scanned_at"] = datetime.datetime.now().strftime("%d %b %Y %H:%M")
    bar.empty()

df = st.session_state.get("results")
if df is None:
    st.info("👈 Set your options in the sidebar and press **Scan now**.")
elif df.empty:
    st.warning("Nothing found with these settings. Try loosening filters, or increase the approaching %.")
else:
    st.subheader(f"Results · scanned {st.session_state['scanned_at']}")
    f1, f2, f3, f4 = st.columns(4)
    grades = f1.multiselect("Grade", ["A", "B", "C"], default=["A", "B", "C"])
    min_score = f2.number_input("Min score", 0.0, 100.0, 0.0, step=1.0)
    max_risk = f3.number_input("Max risk % to SL", 0.0, 100.0, 100.0, step=1.0)
    search = f4.text_input("Search stock")

    view = df[df["Grade"].isin(grades) & (df["Score"] >= min_score) & (df["Risk_pct_to_SL"] <= max_risk)]
    if search:
        view = view[view["Stock"].str.contains(search.strip(), case=False)]
    view = view.sort_values(["Grade", "Score"], ascending=[True, False]).reset_index(drop=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Stocks listed", len(view))
    m2.metric("Grade A", int((view.Grade == "A").sum()))
    m3.metric("Grade B", int((view.Grade == "B").sum()))
    m4.metric("Grade C", int((view.Grade == "C").sum()))

    st.dataframe(view, use_container_width=True, height=520)

    stamp = datetime.date.today().isoformat()
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Download CSV", view.to_csv(index=False).encode(),
                       f"demand_zone_candidates_{stamp}.csv", "text/csv", use_container_width=True)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        view.to_excel(xw, index=False, sheet_name="Candidates")
    d2.download_button("⬇️ Download Excel", buf.getvalue(), f"demand_zone_candidates_{stamp}.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       use_container_width=True)

with st.expander("How to read the results"):
    st.markdown("""
- **Grade A** – top time frame zone is fresh (never tested), price is reacting, and a lower time frame zone confirms it.
- **Grade B** – either confirmed by a lower time frame, or fresh + reacting.
- **Grade C** – everything else that is reacting/approaching.
- **R / A** in a time frame column = Reacting / Approaching. `_tests` = times the zone was tested, `_zone` = zone low–high.
- **Risk_pct_to_SL** = distance from current price to the bottom of the top zone.
- This is a screening tool, not investment advice. Always confirm on a chart.
""")
