#!/usr/bin/env python3
"""
Weekly NSE swing screener, version 1.

Flags NSE stocks that are
  1. 0-5% above their 200-week EMA (the "200 EMA reclaim" setup), or
  2. within 3% of their all-time high after a tight base (the "ATH breakout" setup).

Writes docs/index.html (the web page) and docs/results.csv.
Runs by itself every Saturday through GitHub Actions (see .github/workflows).
"""
import datetime as dt
import io
import os
import sys
import time
from html import escape
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

# =====================================================================
# SETTINGS. Change one number at a time, or ask Claude to change them.
# =====================================================================
MIN_WEEKS = 200            # a stock needs this many weekly bars (about 4 years)
EMA_SPAN = 200             # EMA length in weeks
EMA_BAND_MIN = 0.00        # weekly close at least 0% above the 200 EMA ...
EMA_BAND_MAX = 0.05        # ... and at most 5% above it
ATH_WITHIN = 0.03          # weekly close within 3% of the all-time high
BASE_WEEKS = 10            # the "base" is the last 10 weeks
BASE_MAX_RANGE = 0.15      # a tight base: high to low range under 15%
MIN_TRADED_VALUE = 5e7     # 5 crore rupees per day, median of recent weeks
MIN_PRICE = 30.0           # skip penny stocks below this price
LIQ_WEEKS = 10             # weeks used to measure traded value
ATR_WEEKS = 14             # weekly ATR length for the stop-loss
ATR_MULT = 2.0             # stop-loss = close minus this many ATRs
RS_WEEKS = 26              # relative strength window versus the Nifty 50
MAX_STALE_DAYS = 9         # skip stocks with no trading bar this week
BATCH_SIZE = 100           # tickers downloaded per request
MAX_FAIL_SHARE = 0.35      # stop without publishing if more than this share fails to download
SPARK_WEEKS = 104          # weeks shown in each mini chart
OUT_DIR = "docs"
# =====================================================================

EMA_SETUP = "200 EMA reclaim"
ATH_SETUP = "ATH breakout"

UNIVERSE_SOURCES = [
    ("NSE equity list", "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"),
    ("Nifty Total Market list", "https://www.niftyindices.com/IndexConstituent/ind_niftytotalmarket_list.csv"),
]
BROWSER_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"),
    "Accept": "text/csv,application/csv,text/plain,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


def log(*args):
    print(*args, flush=True)


# ---------------------------------------------------------------------
# 1. Which stocks to scan
# ---------------------------------------------------------------------
def normalise_universe(raw, today):
    """Turn a downloaded or uploaded list into: symbol, name. Keeps EQ series and 4+ year old listings."""
    df = raw.copy()
    df.columns = [str(c).strip().upper() for c in df.columns]
    if "SYMBOL" not in df.columns:
        raise ValueError("the list has no SYMBOL column")
    if "SERIES" in df.columns:
        df = df[df["SERIES"].astype(str).str.strip().str.upper().eq("EQ")]
    name_col = next((c for c in ("NAME OF COMPANY", "COMPANY NAME", "NAME") if c in df.columns), None)
    out = pd.DataFrame({
        "symbol": df["SYMBOL"].astype(str).str.strip().str.upper(),
        "name": df[name_col].astype(str).str.strip() if name_col else df["SYMBOL"].astype(str).str.strip(),
    })
    if "DATE OF LISTING" in df.columns:
        listed = pd.to_datetime(df["DATE OF LISTING"].astype(str).str.strip(), format="%d-%b-%Y", errors="coerce")
        cutoff = pd.Timestamp(today) - pd.Timedelta(weeks=MIN_WEEKS - 6)
        out = out[(listed.isna() | (listed <= cutoff)).to_numpy()]
    out = out[(out["symbol"] != "") & (out["symbol"] != "NAN")]
    return out.drop_duplicates("symbol").reset_index(drop=True)


def load_universe(today):
    """Use your own tickers.csv if it exists, otherwise download the NSE list."""
    if os.path.exists("tickers.csv"):
        uni = normalise_universe(pd.read_csv("tickers.csv"), today)
        log(f"Stock list: your tickers.csv ({len(uni)} stocks)")
        return uni
    errors = []
    for label, url in UNIVERSE_SOURCES:
        try:
            session = requests.Session()
            session.headers.update(BROWSER_HEADERS)
            try:
                session.get("https://www.nseindia.com", timeout=20)  # picks up cookies
            except Exception:
                pass
            resp = session.get(url, timeout=40)
            resp.raise_for_status()
            uni = normalise_universe(pd.read_csv(io.StringIO(resp.text)), today)
            if len(uni) < 300:
                raise ValueError(f"only {len(uni)} stocks in the list")
            log(f"Stock list: {label} ({len(uni)} stocks)")
            return uni
        except Exception as exc:
            errors.append(f"{label}: {exc}")
            log(f"  could not use {label}: {exc}")
    raise SystemExit(
        "Could not download the NSE stock list.\n  " + "\n  ".join(errors) + "\n"
        "Fix: download EQUITY_L.csv from nseindia.com (Market Data > Securities available for trading), "
        "upload it to this repository renamed as tickers.csv, then run the workflow again."
    )


# ---------------------------------------------------------------------
# 2. Price data (weekly bars from Yahoo Finance)
# ---------------------------------------------------------------------
def _clean_index(df):
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df = df.copy()
    df.index = idx.normalize()
    return df


def fetch_weekly(symbols):
    import yfinance as yf
    data = {}
    tickers = [s + ".NS" for s in symbols]
    for i in range(0, len(tickers), BATCH_SIZE):
        batch = tickers[i:i + BATCH_SIZE]
        raw = None
        for attempt in range(3):
            try:
                raw = yf.download(batch, period="max", interval="1wk", auto_adjust=True,
                                  group_by="ticker", threads=True, progress=False)
                if raw is not None and len(raw) > 0:
                    break
            except Exception as exc:
                log(f"  batch {i // BATCH_SIZE + 1}, attempt {attempt + 1} failed: {exc}")
            time.sleep(5 * (attempt + 1))
        if raw is not None and len(raw) > 0:
            for t in batch:
                try:
                    df = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
                    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
                except Exception:
                    continue
                if len(df):
                    data[t[:-3]] = _clean_index(df)
        log(f"  downloaded {min(i + BATCH_SIZE, len(tickers))} of {len(tickers)}")
        time.sleep(2)
    return data


def fetch_nifty_return():
    """26-week return of the Nifty 50, used for relative strength. Returns None if unavailable."""
    try:
        import yfinance as yf
        df = yf.download("^NSEI", period="2y", interval="1wk", auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        c = df["Close"].dropna()
        return float(c.iloc[-1] / c.iloc[-RS_WEEKS - 1] - 1)
    except Exception as exc:
        log(f"  Nifty return unavailable ({exc}); relative strength will score 0")
        return None


# ---------------------------------------------------------------------
# 3. The detectors
# ---------------------------------------------------------------------
def trailing_true(series):
    count = 0
    for flag in series.to_numpy(dtype=bool)[::-1]:
        if flag:
            count += 1
        else:
            break
    return count


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def analyze(symbol, name, df, nifty_ret, today):
    """Returns (list_of_rows, reason). reason explains why a stock produced no rows."""
    df = df.dropna(subset=["Close"])
    df = df[df["Close"] > 0]
    n = len(df)
    if n < MIN_WEEKS:
        return [], "short_history"
    if (pd.Timestamp(today) - df.index[-1]).days > MAX_STALE_DAYS:
        return [], "stale"

    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"].fillna(0)
    close = float(c.iloc[-1])
    if close < MIN_PRICE:
        return [], "penny"
    traded_per_day = float((c * v).tail(LIQ_WEEKS).median()) / 5.0
    if traded_per_day < MIN_TRADED_VALUE:
        return [], "illiquid"

    ema = c.ewm(span=EMA_SPAN, adjust=False).mean()
    ema_now = float(ema.iloc[-1])
    dist_ema = close / ema_now - 1

    ath_prev = float(h.iloc[:-1].max())
    ath = max(ath_prev, float(h.iloc[-1]))
    new_ath = float(h.iloc[-1]) > ath_prev
    dist_ath = close / ath - 1
    base_high = float(h.tail(BASE_WEEKS).max())
    base_low = float(l.tail(BASE_WEEKS).min())
    base_range = (base_high - base_low) / base_high

    ema_flag = EMA_BAND_MIN <= dist_ema <= EMA_BAND_MAX
    ath_flag = dist_ath >= -ATH_WITHIN and base_range <= BASE_MAX_RANGE
    if not (ema_flag or ath_flag):
        return [], "no_setup"

    # shared context
    prev_vol = float(v.iloc[-(BASE_WEEKS + 1):-1].mean())
    vol_ratio = float(v.iloc[-1]) / prev_vol if prev_vol > 0 else float("nan")
    rs = float("nan")
    if nifty_ret is not None and n > RS_WEEKS:
        rs = float(c.iloc[-1] / c.iloc[-RS_WEEKS - 1] - 1) - nifty_ret
    prev_c = c.shift(1)
    true_range = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr = float(true_range.rolling(ATR_WEEKS).mean().iloc[-1])
    stop = max(close - ATR_MULT * atr, 0.01)
    risk = close - stop
    slope8 = float(ema.iloc[-1] / ema.iloc[-9] - 1)
    above = c > ema
    weeks_above = trailing_true(above)
    window = above.iloc[max(0, n - weeks_above - 52): n - weeks_above]
    share_below = float((~window).mean()) if len(window) else 0.0

    vol_pts = 0.0 if np.isnan(vol_ratio) else 20.0 * clamp(vol_ratio, 0.0, 2.0) / 2.0
    rs_pts = 0.0 if np.isnan(rs) else 25.0 * clamp((rs + 0.10) / 0.30, 0.0, 1.0)

    spark = [round(float(x), 2) for x in c.tail(SPARK_WEEKS)]
    spark_ema = [round(float(x), 2) for x in ema.tail(SPARK_WEEKS)]

    common = {
        "symbol": symbol, "name": name, "close": close, "ema": ema_now, "ath": ath,
        "vol_ratio": vol_ratio, "rs": rs, "traded_cr": traded_per_day / 1e7,
        "stop": stop, "t1": close + risk, "t2": close + 2 * risk, "risk_pct": risk / close,
        "weeks_above": weeks_above, "slope8": slope8, "base_range": base_range, "new_ath": new_ath,
        "spark": spark, "spark_ema": spark_ema,
    }
    rows = []
    if ema_flag:
        prox = 40.0 * (1 - dist_ema / EMA_BAND_MAX)
        structure = (8.0 if slope8 >= 0 else 0.0) + (7.0 if share_below >= 0.5 else 0.0)
        rows.append(dict(common, setup=EMA_SETUP, dist=dist_ema,
                         score=round(prox + vol_pts + rs_pts + structure)))
    if ath_flag:
        prox = 40.0 * (1 - clamp(-dist_ath, 0.0, ATH_WITHIN) / ATH_WITHIN)
        structure = 15.0 * (1 - base_range / BASE_MAX_RANGE)
        rows.append(dict(common, setup=ATH_SETUP, dist=dist_ath,
                         score=round(prox + vol_pts + rs_pts + structure)))
    return rows, "flagged"


# ---------------------------------------------------------------------
# 4. The report page
# ---------------------------------------------------------------------
def money(x):
    return f"\u20b9{x:,.2f}"


def sparkline(row):
    closes, emas = row["spark"], row["spark_ema"]
    w, hgt, pad = 170, 46, 3
    is_ath = row["setup"] == ATH_SETUP
    levels = (closes + [row["ath"]]) if is_ath else (closes + emas)
    lo, hi = min(levels), max(levels)
    span = (hi - lo) or 1.0

    def pts(series):
        step = (w - 2 * pad) / max(len(series) - 1, 1)
        return " ".join(f"{pad + i * step:.1f},{hgt - pad - (val - lo) / span * (hgt - 2 * pad):.1f}"
                        for i, val in enumerate(series))

    ema_line = "" if is_ath else f'<polyline class="sp-ema" points="{pts(emas)}"/>'
    extra = ""
    if is_ath:
        y = hgt - pad - (row["ath"] - lo) / span * (hgt - 2 * pad)
        extra = f'<line class="sp-ath" x1="{pad}" x2="{w - pad}" y1="{y:.1f}" y2="{y:.1f}"/>'
    return (f'<svg class="spark" viewBox="0 0 {w} {hgt}" role="img" '
            f'aria-label="Two year weekly chart of {escape(row["symbol"])}{"" if is_ath else " with its 200 week EMA"}">'
            f'{extra}{ema_line}'
            f'<polyline class="sp-px" points="{pts(closes)}"/></svg>')


def row_html(rank, r):
    sym = r["symbol"]
    link = "https://in.tradingview.com/chart/?interval=W&symbol=" + quote("NSE:" + sym, safe="")
    if r["setup"] == EMA_SETUP:
        dist = f'+{r["dist"] * 100:.1f}% above EMA'
        fresh = "Fresh reclaim, " if r["weeks_above"] <= 4 else ""
        notes = [f'{fresh}{r["weeks_above"]}w above', "EMA rising" if r["slope8"] >= 0 else "EMA still falling"]
    else:
        dist = "New ATH this week" if r["new_ath"] else f'{r["dist"] * 100:.1f}% from ATH'.replace("-", "\u2212")
        notes = [f'Base {r["base_range"] * 100:.0f}% over {BASE_WEEKS}w']
    chips = "".join(f'<span class="chip m">{escape(x)}</span>' for x in notes)
    vol = "n/a" if np.isnan(r["vol_ratio"]) else f'{r["vol_ratio"]:.1f}\u00d7'
    rs = "n/a" if np.isnan(r["rs"]) else f'{r["rs"] * 100:+.0f}%'.replace("-", "\u2212")
    rs_cls = "" if np.isnan(r["rs"]) else ("gain" if r["rs"] >= 0 else "loss")
    slug = "ema" if r["setup"] == EMA_SETUP else "ath"
    return f"""<tr data-setup="{slug}">
<td class="num ph nox" data-label="Rank">{rank}</td>
<td class="co" data-label="Stock"><a class="nm" href="{link}" target="_blank" rel="noopener noreferrer">{escape(sym)}</a>
<div class="sub">{escape(r["name"])}</div><div class="meta"><span class="chip">{r["setup"]}</span>{chips}</div></td>
<td class="num r" data-label="Score"><span class="score">{r["score"]}</span></td>
<td class="num r" data-label="Close">{money(r["close"])}<small>{dist}</small></td>
<td class="num r" data-label="Volume vs 10w avg">{vol}</td>
<td class="num r {rs_cls}" data-label="Vs Nifty, 26w">{rs}</td>
<td class="num r" data-label="Liquidity">\u20b9{r["traded_cr"]:.1f} Cr/day</td>
<td class="plan" data-label="Risk plan"><div class="pb"><div><span>Stop</span><b>{money(r["stop"])}</b><i class="loss">\u2212{r["risk_pct"] * 100:.1f}%</i></div>
<div><span>1:1</span><b>{money(r["t1"])}</b></div><div><span>1:2</span><b>{money(r["t2"])}</b></div></div></td>
<td data-label="2 year chart">{sparkline(r)}</td></tr>"""


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>Weekly swing screener</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,700&family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap">
<style>
:root{--bg:#F1F4F6;--surface:#FFFFFF;--surface2:#F6F8F9;--ink:#14212B;--ink2:#46586A;--ink3:#6B7C8E;--line:#DFE5EA;
--accent:#0E6B8A;--accent-soft:#E0F0F5;--gain:#12805A;--loss:#C63F2E;--warn:#9A6208;--warn-soft:#FAEFD8;
--f-head:'Bricolage Grotesque','Segoe UI',system-ui,sans-serif;--f-body:'IBM Plex Sans','Segoe UI',system-ui,sans-serif;--f-num:'IBM Plex Mono',ui-monospace,Menlo,Consolas,monospace}
@media (prefers-color-scheme:dark){:root{--bg:#0D1317;--surface:#151D24;--surface2:#1A242C;--ink:#E6ECF1;--ink2:#A5B4C1;--ink3:#8596A6;--line:#25313B;
--accent:#5DB7D4;--accent-soft:#143240;--gain:#4EC693;--loss:#F0806F;--warn:#E3A84D;--warn-soft:#382C12;color-scheme:dark}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 var(--f-body);padding-bottom:48px}
.gut{max-width:1360px;margin:0 auto;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
header.top{background:var(--surface);border-bottom:1px solid var(--line);padding-block:18px}
h1{font:700 26px/1.15 var(--f-head);letter-spacing:-.015em;margin:0}
.lede{color:var(--ink2);margin:6px 0 0;max-width:70ch}
.band{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:1px;background:var(--line);border:1px solid var(--line);border-radius:8px;overflow:hidden;margin-top:20px}
.band>div{background:var(--surface);padding:12px 16px}
.k{font-size:11px;letter-spacing:.07em;text-transform:uppercase;color:var(--ink3)}
.v{font:500 22px/1.25 var(--f-num);margin-top:2px}
.sub{font-size:12px;color:var(--ink3)}
.bar{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:22px 0 10px}
.bar button{font:500 13px var(--f-body);border:1px solid var(--line);background:var(--surface);color:var(--ink2);padding:6px 12px;border-radius:6px;cursor:pointer}
.bar button.on{background:var(--ink);border-color:var(--ink);color:var(--bg)}
.bar .count{margin-left:auto;font-size:12px;color:var(--ink3)}
.tw{border:1px solid var(--line);border-radius:8px;background:var(--surface);overflow-x:auto}
table{border-collapse:collapse;width:100%;min-width:1080px}
th{font-size:11px;letter-spacing:.07em;text-transform:uppercase;color:var(--ink3);text-align:left;padding:10px 12px;border-bottom:1px solid var(--line);background:var(--surface2);white-space:nowrap}
td{padding:12px;border-bottom:1px solid var(--line);vertical-align:top}
tr:last-child td{border-bottom:0}
th.r,td.r{text-align:right}
.num{font-family:var(--f-num);white-space:nowrap}
td small{display:block;font:12px var(--f-body);color:var(--ink3)}
.nm{font-weight:600;font-size:15px;color:var(--accent);text-decoration:none}
.nm:hover{text-decoration:underline}
.meta{display:flex;flex-wrap:wrap;gap:4px 6px;margin-top:6px}
.chip{display:inline-block;font-size:11px;font-weight:500;padding:0 6px;border-radius:4px;background:var(--accent-soft);color:var(--accent);white-space:nowrap}
.chip.m{background:var(--surface2);color:var(--ink2);border:1px solid var(--line)}
.score{display:inline-block;min-width:34px;text-align:center;font:500 15px var(--f-num);padding:2px 6px;border-radius:6px;background:var(--accent-soft);color:var(--accent)}
.gain{color:var(--gain)}.loss{color:var(--loss)}.ph{color:var(--ink3)}
.plan{min-width:170px}
.pb div{display:flex;gap:8px;align-items:baseline;font-family:var(--f-num);font-size:13px;line-height:1.7}
.pb span{width:34px;font:11px var(--f-body);letter-spacing:.05em;text-transform:uppercase;color:var(--ink3)}
.pb i{font-style:normal;font-size:12px}
.spark{display:block;width:170px;height:46px}
.sp-px{fill:none;stroke:var(--accent);stroke-width:1.6;stroke-linejoin:round}
.sp-ema{fill:none;stroke:var(--ink3);stroke-width:1.2;stroke-dasharray:3 3}
.sp-ath{stroke:var(--gain);stroke-width:1;opacity:.6}
.empty{padding:28px 20px;text-align:center;color:var(--ink2)}
.note{margin-top:20px;padding:12px 16px;border-radius:8px;background:var(--warn-soft);color:var(--ink);font-size:13px}
.how{margin-top:22px;color:var(--ink2);font-size:13px;max-width:90ch}
.how h2{font:700 16px var(--f-head);margin:0 0 6px;color:var(--ink)}
.how p{margin:0 0 8px}
[hidden]{display:none!important}
@media (max-width:820px){
 .tw{border:0;background:none;overflow:visible}
 table{min-width:0}thead{display:none}table,tbody{display:block}
 tr{display:block;border:1px solid var(--line);border-radius:8px;background:var(--surface);margin-bottom:12px;padding:6px 14px}
 td{display:flex;justify-content:space-between;align-items:flex-start;gap:14px;padding:8px 0;border:0;text-align:right}
 td::before{content:attr(data-label);flex:none;font-size:11px;letter-spacing:.07em;text-transform:uppercase;color:var(--ink3);padding-top:2px;text-align:left}
 td.co{display:block;text-align:left;border-bottom:1px solid var(--line);padding-bottom:10px}td.co::before{display:none}
 td.nox{display:none}td small{text-align:right}.pb div{justify-content:flex-end}
}
</style></head><body>
<header class="top"><div class="gut"><h1>Weekly swing screener</h1>
<p class="lede">NSE stocks near their weekly 200 EMA or their all-time high. A shortlist to review on the chart, not a list to buy blindly.</p></div></header>
<main class="gut">
<section class="band" aria-label="Scan summary">
<div><div class="k">Week ending</div><div class="v">__WEEK__</div><div class="sub">scanned __WHEN__ IST</div></div>
<div><div class="k">Stocks scanned</div><div class="v">__SCANNED__</div><div class="sub">__PASSED__ passed the filters</div></div>
<div><div class="k">200 EMA reclaim</div><div class="v">__N_EMA__</div><div class="sub">0 to 5% above the EMA</div></div>
<div><div class="k">ATH breakout</div><div class="v">__N_ATH__</div><div class="sub">within 3% of the high</div></div>
</section>
<div class="bar" role="group" aria-label="Filter by setup">
<button type="button" class="on" data-f="all">All</button><button type="button" data-f="ema">200 EMA reclaim</button><button type="button" data-f="ath">ATH breakout</button>
<span class="count" id="count"></span></div>
__BODY__
<section class="how"><h2>How to read this</h2>
<p><b>Score (0 to 100)</b> adds up how close the price is to the trigger (40), volume this week against the last 10 weeks (20), strength against the Nifty 50 over 26 weeks (25), and structure (15): a rising EMA after months below it, or a tight base.</p>
<p><b>Risk plan</b> is a starting point only. Stop is 2 weekly ATRs below the last close. 1:1 and 1:2 are the levels where that risk is repaid once and twice, which fits selling half at 1:1 and letting the rest run.</p>
<p><b>Filters:</b> at least __MINW__ weekly bars, median traded value of \u20b9__LIQ__ Cr a day, price above \u20b9__PRICE__. Dropped: __DROPPED__.</p></section>
</main>
<script>
(function(){var rows=[].slice.call(document.querySelectorAll('tbody tr[data-setup]')),btns=[].slice.call(document.querySelectorAll('.bar button')),count=document.getElementById('count');
function apply(f){var n=0;rows.forEach(function(r){var show=f==='all'||r.getAttribute('data-setup')===f;r.hidden=!show;if(show)n++});
btns.forEach(function(b){b.classList.toggle('on',b.getAttribute('data-f')===f)});count.textContent=n+(n===1?' stock':' stocks');}
btns.forEach(function(b){b.addEventListener('click',function(){apply(b.getAttribute('data-f'))})});apply('all');})();
</script></body></html>"""


def build_page(rows, meta, today):
    rows = sorted(rows, key=lambda r: (-r["score"], r["symbol"]))
    if rows:
        body = ('<div class="tw"><table><thead><tr><th>#</th><th>Stock</th><th class="r">Score</th>'
                '<th class="r">Close</th><th class="r">Volume</th><th class="r">Vs Nifty 26w</th>'
                '<th class="r">Liquidity</th><th>Risk plan</th><th>2 year chart</th></tr></thead><tbody>'
                + "".join(row_html(i + 1, r) for i, r in enumerate(rows)) + "</tbody></table></div>")
    else:
        body = '<div class="tw"><div class="empty">Nothing matched this week. That is normal in some markets.</div></div>'
    dropped = (f'{meta["short_history"]} with under {MIN_WEEKS} weeks of history, {meta["illiquid"]} illiquid, '
               f'{meta["penny"]} under \u20b9{MIN_PRICE:.0f}, {meta["stale"]} not trading, {meta["no_data"]} with no data')
    week_end = pd.Timestamp(today) - pd.Timedelta(days=(pd.Timestamp(today).weekday() - 4) % 7)
    when = dt.datetime.now(IST).strftime("%d %b %Y, %H:%M")
    n_ema = sum(1 for r in rows if r["setup"] == EMA_SETUP)
    n_ath = sum(1 for r in rows if r["setup"] == ATH_SETUP)
    html = PAGE
    for key, val in {
        "__WEEK__": week_end.strftime("%d %b %Y"), "__WHEN__": when, "__SCANNED__": f'{meta["scanned"]:,}',
        "__PASSED__": f'{meta["passed"]:,}', "__N_EMA__": str(n_ema), "__N_ATH__": str(n_ath), "__BODY__": body,
        "__MINW__": str(MIN_WEEKS), "__LIQ__": f"{MIN_TRADED_VALUE / 1e7:.0f}", "__PRICE__": f"{MIN_PRICE:.0f}",
        "__DROPPED__": dropped,
    }.items():
        html = html.replace(key, val)
    return html


def write_outputs(rows, meta, today):
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "index.html"), "w", encoding="utf-8") as fh:
        fh.write(build_page(rows, meta, today))
    cols = ["symbol", "name", "setup", "score", "close", "dist", "ema", "ath", "vol_ratio", "rs",
            "traded_cr", "stop", "t1", "t2", "risk_pct"]
    table = pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)
    table = table.sort_values(["score", "symbol"], ascending=[False, True]).round(4)
    table.to_csv(os.path.join(OUT_DIR, "results.csv"), index=False)


# ---------------------------------------------------------------------
# 5. Put it together
# ---------------------------------------------------------------------
def run_scan(universe, data, nifty_ret, today):
    meta = {"scanned": len(universe), "no_data": 0, "short_history": 0, "stale": 0,
            "penny": 0, "illiquid": 0, "no_setup": 0, "flagged": 0, "passed": 0}
    rows = []
    for symbol, name in zip(universe["symbol"], universe["name"]):
        df = data.get(symbol)
        if df is None:
            meta["no_data"] += 1
            continue
        found, reason = analyze(symbol, name, df, nifty_ret, today)
        meta[reason] = meta.get(reason, 0) + 1
        rows.extend(found)
    meta["passed"] = meta["no_setup"] + meta["flagged"]
    return rows, meta


def main():
    started = time.time()
    today = dt.datetime.now(IST).date()
    universe = load_universe(today)
    log("Downloading weekly prices (this takes a while)...")
    data = fetch_weekly(universe["symbol"].tolist())
    missing = 1 - len(data) / max(len(universe), 1)
    if missing > MAX_FAIL_SHARE:
        raise SystemExit(f"Only {len(data)} of {len(universe)} stocks downloaded ({missing:.0%} failed). "
                         "Yahoo Finance is probably limiting requests. Nothing was published; run it again later.")
    nifty_ret = fetch_nifty_return()
    rows, meta = run_scan(universe, data, nifty_ret, today)
    write_outputs(rows, meta, today)
    log(f"Done in {(time.time() - started) / 60:.1f} min. {meta['flagged']} stocks flagged, "
        f"{len(rows)} setups. Dropped: {meta}")


if __name__ == "__main__":
    main()
