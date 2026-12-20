#!/usr/bin/env python3
"""
Weekly NSE swing screener, version 3.

Flags NSE stocks that are
  1. waiting for a breakout after a bullish confirmation candle above their 200-week EMA
     (the "200 EMA reclaim" setup: price touched or traded around the EMA, then a later bullish candle
     closed above it; the entry is a break above that candle's high), or
  2. within 3% of their all-time high after a tight base (the "ATH breakout" setup).

It also replays the 200 EMA strategy on every past week of every liquid stock (the backtest).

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
BT_MAX_HOLD_WEEKS = 16     # backtest: leave at the close of week 16 (about 4 months) if nothing else happened
BT_MIN_TRADES = 5          # a stock with fewer past trades than this is marked "small sample"
# --- 200 EMA strategy: entry ---
EMA_TOUCH_TOL = 0.02       # a week "touches" the 200 EMA when its high-low range comes within 2% of it
ZONE_LOOKBACK = 12         # look at the 12 weeks before the confirmation candle ...
ZONE_MIN_BARS = 2          # ... at least 2 of them must touch or trade around the EMA (need not be adjacent)
CONF_MAX_ABOVE = 0.08      # the confirmation candle closes above the EMA, but not more than 8% above it
TRIGGER_WEEKS = 4          # the break above the confirmation candle's high must come within 4 weeks
# --- 200 EMA strategy: exit (the stop-loss is the ATR stop above) ---
RES_PIVOT = 4              # a resistance is a swing high: the highest week of 4 weeks on each side
RES_LOOKBACK = 156         # resistance levels are searched in the last 156 weeks (3 years)
MIN_RR_RESISTANCE = 1.5    # the target is the nearest resistance that pays at least 1.5x the risk (closer ones are skipped)
FALLBACK_RR = 2.0          # otherwise the target is 1:2
WATCH_BELOW = 0.05          # "watching" list: close at most 5% under the EMA (and at most CONF_MAX_ABOVE over it)
LOG_ROWS = 30              # trades listed on the report page (all of them go to backtest_trades.csv)
OUT_DIR = "docs"
# =====================================================================

EMA_SETUP = "200 EMA reclaim"
ATH_SETUP = "ATH breakout"
WATCH_SETUP = "200 EMA watch"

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
                raw = yf.download(batch, period="max", interval="1wk", auto_adjust=False,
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


def fetch_nifty_close():
    """Weekly closes of the Nifty 50, used for relative strength now and in the backtest. None if unavailable."""
    try:
        import yfinance as yf
        df = yf.download("^NSEI", period="max", interval="1wk", auto_adjust=False, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        c = _clean_index(df)["Close"].dropna().sort_index()
        c = c[~c.index.duplicated(keep="last")]
        return c if len(c) > RS_WEEKS + 1 else None
    except Exception as exc:
        log(f"  Nifty data unavailable ({exc}); relative strength will score 0")
        return None


def nifty_return(close):
    if close is None or len(close) <= RS_WEEKS:
        return None
    return float(close.iloc[-1] / close.iloc[-RS_WEEKS - 1] - 1)


# ---------------------------------------------------------------------
# 3. The setups and the backtest
# ---------------------------------------------------------------------
def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def vol_points(vol_ratio):
    return 0.0 if np.isnan(vol_ratio) else 20.0 * clamp(vol_ratio, 0.0, 2.0) / 2.0


def rs_points(rs):
    return 0.0 if np.isnan(rs) else 25.0 * clamp((rs + 0.10) / 0.30, 0.0, 1.0)


def score_ema(dist, vol_ratio, rs, slope8, share_below):
    """Score of a 200 EMA setup, 0 to 100, measured on the confirmation candle.
    Used for today's list and for the backtest."""
    prox = 40.0 * (1 - clamp(dist / CONF_MAX_ABOVE, 0.0, 1.0))
    structure = (8.0 if slope8 >= 0 else 0.0) + (7.0 if share_below >= 0.5 else 0.0)
    return round(prox + vol_points(vol_ratio) + rs_points(rs) + structure)


def clean(df):
    df = df.dropna(subset=["Close"])
    return df[df["Close"] > 0]


def mark_confirmations(p):
    """Marks every weekly bar that is a bullish confirmation candle for the 200 EMA setup.

    A confirmation candle is a bullish bar (close above open) that closes above the 200 EMA, but not more than
    CONF_MAX_ABOVE above it, after the price touched or traded around the EMA (a bar whose range came within
    EMA_TOUCH_TOL of it) in at least ZONE_MIN_BARS of the previous ZONE_LOOKBACK weeks. The touches do not have
    to be right before the candle. Each bar looks only at itself and earlier bars."""
    o, h, l, c, e = p["o"], p["h"], p["l"], p["c"], p["ema"]
    touch = (l <= e * (1 + EMA_TOUCH_TOL)) & (h >= e * (1 - EMA_TOUCH_TOL))
    zone = (pd.Series(touch.astype(float)).shift(1).rolling(ZONE_LOOKBACK, min_periods=1).sum()
            .fillna(0).to_numpy())
    conf = (c > o) & (c > e) & (c <= e * (1 + CONF_MAX_ABOVE)) & (zone >= ZONE_MIN_BARS)
    conf[:MIN_WEEKS - 1] = False          # the EMA needs about 200 weeks to settle
    p["touch"], p["conf"] = touch, conf


def prepare(df, nifty_close):
    """Clean weekly bars plus every indicator the setups use, as arrays lined up with the bars."""
    df = clean(df)
    cs, hs, ls = df["Close"], df["High"], df["Low"]
    vs = df["Volume"].fillna(0)
    ema = cs.ewm(span=EMA_SPAN, adjust=False).mean()
    prev_c = cs.shift(1)
    true_range = pd.concat([hs - ls, (hs - prev_c).abs(), (ls - prev_c).abs()], axis=1).max(axis=1)
    atr = true_range.rolling(ATR_WEEKS).mean()
    vol_ratio = vs / vs.shift(1).rolling(BASE_WEEKS).mean().replace(0, np.nan)
    ret = cs / cs.shift(RS_WEEKS) - 1
    if nifty_close is not None and len(nifty_close):
        nc = nifty_close.reindex(df.index, method="ffill")
        rs = ret - (nc / nc.shift(RS_WEEKS) - 1)
    else:
        rs = pd.Series(np.nan, index=df.index)
    slope8 = ema / ema.shift(8) - 1
    above = cs > ema
    streak = above.groupby((~above).cumsum()).cumsum()
    p = {
        "n": len(df), "index": df.index, "close": cs, "vol": vs, "ema_s": ema,
        "o": df["Open"].to_numpy(dtype=float), "h": hs.to_numpy(dtype=float),
        "l": ls.to_numpy(dtype=float), "c": cs.to_numpy(dtype=float), "ema": ema.to_numpy(dtype=float),
        "atr": atr.to_numpy(dtype=float), "vol_ratio": vol_ratio.to_numpy(dtype=float),
        "rs": rs.to_numpy(dtype=float), "slope8": slope8.to_numpy(dtype=float),
        "above": above.to_numpy(dtype=bool), "streak": streak.to_numpy(dtype=float),
    }
    mark_confirmations(p)
    return p


def score_at(p, t):
    """Score of the setup whose confirmation candle is bar t."""
    w = int(p["streak"][t])
    window = p["above"][max(0, t + 1 - w - 52): t + 1 - w]
    share_below = float((~window).mean()) if len(window) else 0.0
    dist = float(p["c"][t] / p["ema"][t] - 1)
    return score_ema(dist, float(p["vol_ratio"][t]), float(p["rs"][t]), float(p["slope8"][t]), share_below)


def nearest_resistance(h, upto, floor):
    """The lowest swing high at or above `floor`, or None. A swing high is a week whose high is the highest of
    RES_PIVOT weeks on each side. Only bars up to index `upto` count, so nothing from the future is used."""
    k_pivot = RES_PIVOT
    best = None
    for k in range(max(k_pivot, upto - RES_LOOKBACK), upto - k_pivot + 1):
        level = h[k]
        if level >= floor and level >= h[k - k_pivot:k + k_pivot + 1].max():
            if best is None or level < best:
                best = float(level)
    return best


def trade_plan(h, upto, entry, stop):
    """Target for a breakout entry: the nearest resistance above the entry that pays at least MIN_RR_RESISTANCE
    times the risk (swing highs closer than that are skipped). With none, the target is FALLBACK_RR times the risk.
    Returns (resistance, target, basis). When the target is 1:2, `resistance` is just the nearest swing high above
    the entry, shown for information (None if there is none)."""
    risk = entry - stop
    suitable = nearest_resistance(h, upto, entry + MIN_RR_RESISTANCE * risk)
    if suitable is not None:
        return suitable, suitable, "resistance"
    return nearest_resistance(h, upto, np.nextafter(entry, np.inf)), entry + FALLBACK_RR * risk, "1:%g" % FALLBACK_RR


def simulate_breakout(o, h, l, c, j, entry, stop, target):
    """Trade a breakout that was entered during week j. One exit only: the stop, the target, or the close of week
    BT_MAX_HOLD_WEEKS (the entry week is week 1). When one weekly bar could have hit both the stop and the target,
    the stop is assumed. A gap through the stop or the target fills at that week's open.
    Returns None when the data ends before the trade is finished."""
    n = len(c)
    risk = entry - stop
    if not (stop > 0 and risk > 0 and target > entry):
        return None
    last = j + BT_MAX_HOLD_WEEKS - 1

    def done(k, kind, price):
        return {"entry_idx": j, "exit_idx": k, "weeks": k - j + 1, "exit_price": float(price),
                "r": float((price - entry) / risk), "outcome": kind}

    for k in range(j, min(last, n - 1) + 1):
        op, hi, lo, cl = float(o[k]), float(h[k]), float(l[k]), float(c[k])
        if k > j and op <= stop:
            return done(k, "stop", op)
        if lo <= stop:
            return done(k, "stop", stop)
        if k > j and op >= target:
            return done(k, "target", op)
        if hi >= target:
            return done(k, "target", target)
        if k == last:
            return done(k, "time", cl)
    return None


def replay(p):
    """Walks through a stock's weekly history and returns (trades, waiting, in_trade).

    Week t closes as a confirmation candle. In any of the next TRIGGER_WEEKS weeks, the first time the price trades
    above its high we buy, at that high, or at the open if the week opens above it. The setup is cancelled if a
    week closes below the 200 EMA first. While one confirmation candle is waiting, later bullish candles are not
    counted as new ones. Trades are one at a time. The stop is the confirmation close minus ATR_MULT weekly ATRs.
    `waiting` is the confirmation candle (a bar index) that is still waiting for its breakout after the last
    bar, or None. `in_trade` is True when a trade entered and is still open at the end of the data;
    that trade is not in `trades`."""
    n = p["n"]
    o, h, l, c, ema, atr, conf = (p[k] for k in ("o", "h", "l", "c", "ema", "atr", "conf"))
    idx = p["index"]
    trades, pending = [], []
    in_trade = False
    j = MIN_WEEKS - 1
    while j < n:
        pending = [t for t in pending if j <= t + TRIGGER_WEEKS and c[j - 1] >= ema[j - 1]]
        hit = [t for t in pending if h[j] > h[t]]
        if hit:
            t = min(hit, key=lambda x: h[x])
            entry = max(float(o[j]), float(h[t]))
            stop = float(c[t] - ATR_MULT * atr[t])
            if stop > 0 and entry > stop:
                res, target, basis = trade_plan(h, j - 1, entry, stop)
                sim = simulate_breakout(o, h, l, c, j, entry, stop, target)
                if sim is None:
                    pending = []
                    in_trade = True
                    break
                risk = entry - stop
                if sim["outcome"] == "stop":
                    reason = "Stop-loss"
                elif sim["outcome"] == "time":
                    reason = "Time exit (%d weeks)" % BT_MAX_HOLD_WEEKS
                else:
                    reason = "Target (resistance)" if basis == "resistance" else "Target (%s)" % basis
                sim.update({
                    "signal_idx": t, "signal_date": idx[t], "entry_date": idx[j], "exit_date": idx[sim["exit_idx"]],
                    "trigger": float(h[t]), "entry": entry, "stop": stop, "risk_pct": risk / entry,
                    "resistance": float("nan") if res is None else res, "target": float(target),
                    "target_basis": basis, "rr": float((target - entry) / risk), "exit_reason": reason,
                    "score": score_at(p, t),
                })
                trades.append(sim)
                pending = []
                j = sim["exit_idx"] + 1
                continue
            pending = [x for x in pending if x != t]
        if conf[j] and not pending:
            pending.append(j)
        j += 1
    waiting = [t for t in pending if n <= t + TRIGGER_WEEKS and c[n - 1] >= ema[n - 1]]
    return trades, (waiting[0] if waiting else None), in_trade


def history_trades(df, nifty_close):
    p = prepare(df, nifty_close)
    if p["n"] < MIN_WEEKS + 2:
        return []
    return replay(p)[0]


def analyze(symbol, name, df, nifty_close, today):
    """Returns (list_of_rows, reason). reason explains why a stock produced no rows."""
    if len(clean(df)) < MIN_WEEKS:
        return [], "short_history"
    p = prepare(df, nifty_close)
    n = p["n"]
    if (pd.Timestamp(today) - p["index"][-1]).days > MAX_STALE_DAYS:
        return [], "stale"

    h, l, c = p["h"], p["l"], p["c"]
    close = float(c[-1])
    if close < MIN_PRICE:
        return [], "penny"
    traded_per_day = float((p["close"] * p["vol"]).tail(LIQ_WEEKS).median()) / 5.0
    if traded_per_day < MIN_TRADED_VALUE:
        return [], "illiquid"

    # 200 EMA setup: a confirmation candle that is still waiting for its breakout
    plan = None
    t, in_trade = None, False
    if n >= MIN_WEEKS + 2:
        _, t, in_trade = replay(p)
    if t is not None:
        trigger = float(h[t])
        stop_e = float(c[t] - ATR_MULT * p["atr"][t])
        if stop_e > 0 and trigger > stop_e:
            res, target, basis = trade_plan(h, n - 1, trigger, stop_e)
            plan = (trigger, stop_e, res, target, basis)

    # ATH setup
    ath_prev = float(h[:-1].max())
    ath = max(ath_prev, float(h[-1]))
    new_ath = float(h[-1]) > ath_prev
    dist_ath = close / ath - 1
    base_high = float(h[-BASE_WEEKS:].max())
    base_low = float(l[-BASE_WEEKS:].min())
    base_range = (base_high - base_low) / base_high
    ath_flag = dist_ath >= -ATH_WITHIN and base_range <= BASE_MAX_RANGE

    # watching: around the 200 EMA, but no confirmation candle waiting yet
    ema_last = float(p["ema"][-1])
    touches = int(p["touch"][-ZONE_LOOKBACK:].sum())
    dist_now = close / ema_last - 1
    watch = (plan is None and not in_trade and touches >= ZONE_MIN_BARS
             and -WATCH_BELOW <= dist_now <= CONF_MAX_ABOVE)
    if plan is None and not ath_flag and not watch:
        return [], "no_setup"

    base = {
        "symbol": symbol, "name": name, "close": close, "ema": float(p["ema"][-1]), "ath": ath,
        "traded_cr": traded_per_day / 1e7, "new_ath": new_ath, "base_range": base_range,
        "spark": [round(float(x), 2) for x in p["close"].tail(SPARK_WEEKS)],
        "spark_ema": [round(float(x), 2) for x in p["ema_s"].tail(SPARK_WEEKS)],
    }
    rows = []
    if plan is not None:
        trigger, stop_e, res, target, basis = plan
        risk = trigger - stop_e
        rows.append(dict(
            base, setup=EMA_SETUP, dist=float(c[t] / p["ema"][t] - 1), score=score_at(p, t),
            vol_ratio=float(p["vol_ratio"][t]), rs=float(p["rs"][t]), slope8=float(p["slope8"][t]),
            signal_date=p["index"][t], weeks_ago=n - 1 - t, trigger=trigger, stop=stop_e,
            risk_pct=risk / trigger, t1=trigger + risk, t2=trigger + 2 * risk,
            resistance=float("nan") if res is None else res, target=target, target_basis=basis,
            plan_rr=(target - trigger) / risk))
    if ath_flag:
        vol_ratio, rs = float(p["vol_ratio"][-1]), float(p["rs"][-1])
        atr = float(p["atr"][-1])
        stop = max(close - ATR_MULT * atr, 0.01)
        risk = close - stop
        prox = 40.0 * (1 - clamp(-dist_ath, 0.0, ATH_WITHIN) / ATH_WITHIN)
        structure = 15.0 * (1 - base_range / BASE_MAX_RANGE)
        rows.append(dict(
            base, setup=ATH_SETUP, dist=dist_ath, score=round(prox + vol_points(vol_ratio) + rs_points(rs) + structure),
            vol_ratio=vol_ratio, rs=rs, slope8=float(p["slope8"][-1]), signal_date=p["index"][-1], weeks_ago=0,
            trigger=close, stop=stop, risk_pct=risk / close, t1=close + risk, t2=close + 2 * risk,
            resistance=float("nan"), target=close + 2 * risk, target_basis="1:2", plan_rr=2.0))
    if watch:
        rows.append(dict(
            base, setup=WATCH_SETUP, dist=dist_now, touches=touches, score=0,
            vol_ratio=float(p["vol_ratio"][-1]), rs=float(p["rs"][-1])))
    return rows, ("flagged" if (plan is not None or ath_flag) else "watching")


def summarize(trades):
    n = len(trades)
    if n == 0:
        return {"n": 0}
    r = np.array([t["r"] for t in trades], dtype=float)
    gains, losses = r[r > 0].sum(), -r[r < 0].sum()
    return {
        "n": n,
        "win": float((r > 0).mean()),
        "avg_r": float(r.mean()),
        "median_r": float(np.median(r)),
        "pf": float(gains / losses) if losses > 0 else float("inf"),
        "target": float(np.mean([t["outcome"] == "target" for t in trades])),
        "stopped": float(np.mean([t["outcome"] == "stop" for t in trades])),
        "timed": float(np.mean([t["outcome"] == "time" for t in trades])),
        "weeks": float(np.mean([t["weeks"] for t in trades])),
        "avg_rr": float(np.mean([t["rr"] for t in trades])),
        "res_share": float(np.mean([t["target_basis"] == "resistance" for t in trades])),
    }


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


def fr(x):
    return f"{x:+.2f}R".replace("-", "\u2212")


def history_cell(r):
    h = r.get("hist")
    if h is None:
        return '<span class="ph">not tested</span>'
    if h["n"] == 0:
        return '<span class="ph">no past signals</span>'
    small = '<span class="chip w">small sample</span>' if h["n"] < BT_MIN_TRADES else ""
    return (f'<span class="num">{h["n"]} trade{"" if h["n"] == 1 else "s"}</span>'
            f'<small>{h["win"] * 100:.0f}% win, avg {fr(h["avg_r"])}</small>{small}')


def plan_html(r):
    if r["setup"] == EMA_SETUP:
        res = "none above" if np.isnan(r["resistance"]) else money(r["resistance"])
        basis = "at resistance" if r["target_basis"] == "resistance" else r["target_basis"]
        return (f'<div class="pb"><div><span>Buy</span><b>{money(r["trigger"])}</b><i>and above</i></div>'
                f'<div><span>Stop</span><b>{money(r["stop"])}</b><i class="loss">\u2212{r["risk_pct"] * 100:.1f}%</i></div>'
                f'<div><span>Res.</span><b>{res}</b></div>'
                f'<div><span>Target</span><b>{money(r["target"])}</b><i>{basis}</i></div>'
                f'<div><span>R:R</span><b>1:{r["plan_rr"]:.1f}</b></div></div>')
    return (f'<div class="pb"><div><span>Stop</span><b>{money(r["stop"])}</b><i class="loss">\u2212{r["risk_pct"] * 100:.1f}%</i></div>'
            f'<div><span>1:1</span><b>{money(r["t1"])}</b></div><div><span>1:2</span><b>{money(r["t2"])}</b></div></div>')


def row_html(rank, r):
    sym = r["symbol"]
    link = "https://in.tradingview.com/chart/?interval=W&symbol=" + quote("NSE:" + sym, safe="")
    if r["setup"] == EMA_SETUP:
        ago = "this week" if r["weeks_ago"] == 0 else f'{r["weeks_ago"]}w ago'
        dist = f'Signal candle {ago}, +{r["dist"] * 100:.1f}% above EMA'
        notes = [f'Confirmed {r["signal_date"]:%d %b}', "EMA rising" if r["slope8"] >= 0 else "EMA still falling"]
    else:
        dist = "New ATH this week" if r["new_ath"] else f'{r["dist"] * 100:.1f}% from ATH'.replace("-", "\u2212")
        notes = [f'Base {r["base_range"] * 100:.0f}% over {BASE_WEEKS}w']
    chips = "".join(f'<span class="chip m">{escape(x)}</span>' for x in notes)
    vol = "n/a" if np.isnan(r["vol_ratio"]) else f'{r["vol_ratio"]:.1f}\u00d7'
    rs = "n/a" if np.isnan(r["rs"]) else f'{r["rs"] * 100:+.0f}%'.replace("-", "\u2212")
    rs_cls = "" if np.isnan(r["rs"]) else ("gain" if r["rs"] >= 0 else "loss")
    slug = "ema" if r["setup"] == EMA_SETUP else "ath"
    hist = history_cell(r)
    return f"""<tr data-setup="{slug}">
<td class="num ph nox" data-label="Rank">{rank}</td>
<td class="co" data-label="Stock"><a class="nm" href="{link}" target="_blank" rel="noopener noreferrer">{escape(sym)}</a>
<div class="sub">{escape(r["name"])}</div><div class="meta"><span class="chip">{r["setup"]}</span>{chips}</div></td>
<td class="num r" data-label="Score"><span class="score">{r["score"]}</span></td>
<td class="num r" data-label="Close">{money(r["close"])}<small>{dist}</small></td>
<td class="num r" data-label="Volume vs 10w avg">{vol}</td>
<td class="num r {rs_cls}" data-label="Vs Nifty, 26w">{rs}</td>
<td class="num r" data-label="Liquidity">\u20b9{r["traded_cr"]:.1f} Cr/day</td>
<td class="plan" data-label="Trade plan">{plan_html(r)}</td>
<td data-label="Past signals">{hist}</td>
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
table{border-collapse:collapse;width:100%;min-width:1240px}
th{font-size:11px;letter-spacing:.07em;text-transform:uppercase;color:var(--ink3);text-align:left;padding:10px 12px;border-bottom:1px solid var(--line);background:var(--surface2);white-space:nowrap}
td{padding:12px;border-bottom:1px solid var(--line);vertical-align:top}
tr:last-child td{border-bottom:0}
th.r,td.r{text-align:right}
.num{font-family:var(--f-num);white-space:nowrap}
td small{display:block;font:12px var(--f-body);color:var(--ink3);white-space:normal}
.nm{font-weight:600;font-size:15px;color:var(--accent);text-decoration:none}
.nm:hover{text-decoration:underline}
.meta{display:flex;flex-wrap:wrap;gap:4px 6px;margin-top:6px}
.chip{display:inline-block;font-size:11px;font-weight:500;padding:0 6px;border-radius:4px;background:var(--accent-soft);color:var(--accent);white-space:nowrap}
.chip.m{background:var(--surface2);color:var(--ink2);border:1px solid var(--line)}
.score{display:inline-block;min-width:34px;text-align:center;font:500 15px var(--f-num);padding:2px 6px;border-radius:6px;background:var(--accent-soft);color:var(--accent)}
.gain{color:var(--gain)}.loss{color:var(--loss)}.ph{color:var(--ink3)}
.plan{min-width:200px}
.pb div{display:flex;gap:8px;align-items:baseline;font-family:var(--f-num);font-size:13px;line-height:1.7}
.pb span{width:46px;font:11px var(--f-body);letter-spacing:.05em;text-transform:uppercase;color:var(--ink3)}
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
.bt h2.h3{font-size:16px;margin-top:26px}.bt{margin-top:30px}.bt h2{font:700 20px var(--f-head);margin:0}.bt .tw{margin-top:14px}.tw table.small{min-width:0}
.chip.w{background:var(--warn-soft);color:var(--warn)}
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
<p class="lede">NSE stocks with a bullish candle confirmed above their weekly 200 EMA, waiting for the breakout, or sitting near their all-time high. A shortlist to review on the chart, not a list to buy blindly.</p></div></header>
<main class="gut">
<section class="band" aria-label="Scan summary">
<div><div class="k">Week ending</div><div class="v">__WEEK__</div><div class="sub">scanned __WHEN__ IST</div></div>
<div><div class="k">Stocks scanned</div><div class="v">__SCANNED__</div><div class="sub">__PASSED__ passed the filters</div></div>
<div><div class="k">200 EMA reclaim</div><div class="v">__N_EMA__</div><div class="sub">confirmed, waiting for the breakout</div></div>
<div><div class="k">ATH breakout</div><div class="v">__N_ATH__</div><div class="sub">within 3% of the high</div></div>
<div><div class="k">Watching</div><div class="v">__N_WATCH__</div><div class="sub">around the EMA, no candle yet</div></div>
</section>
<div class="bar" role="group" aria-label="Filter by setup">
<button type="button" class="on" data-f="all">All</button><button type="button" data-f="ema">200 EMA reclaim</button><button type="button" data-f="ath">ATH breakout</button>
<span class="count" id="count"></span></div>
__BODY__
__WATCH__
__BACKTEST__
<section class="how"><h2>How to read this</h2>
<p><b>Score (0 to 100)</b> adds up how close the price is to the trigger (40; for the 200 EMA setup, how close the confirmation candle closed to the EMA), volume that week against the last 10 weeks (20), strength against the Nifty 50 over 26 weeks (25), and structure (15): a rising EMA after months below it, or a tight base.</p>
<p><b>200 EMA trade plan:</b> the price touched or traded around the weekly 200 EMA, then a bullish candle closed above it. Buy only when the price trades above that candle's high (the Buy level). The stop is 2 weekly ATRs below the candle's close. The target is the nearest resistance above the entry that pays at least __MINRR__ times the risk (closer swing highs are skipped), otherwise 1:__FALLRR__. The setup is dropped if no breakout comes within __TRIGW__ weeks or a week closes below the EMA first.</p>
<p><b>Watching</b> lists stocks that touched or traded around the weekly 200 EMA in at least __ZMIN__ of the last __ZLOOK__ weeks and close within __WB__% under or __CM__% over it, with no confirmation candle waiting. They are not buys. Wait for a bullish candle to close above the EMA, then buy above its high.</p>
<p><b>ATH plan</b> is a starting point only. Stop is 2 weekly ATRs below the last close. 1:1 and 1:2 are the levels where that risk is repaid once and twice.</p>
<p><b>Filters:</b> at least __MINW__ weekly bars, median traded value of \u20b9__LIQ__ Cr a day, price above \u20b9__PRICE__. Dropped: __DROPPED__.</p></section>
</main>
<script>
(function(){var rows=[].slice.call(document.querySelectorAll('tbody tr[data-setup]')),btns=[].slice.call(document.querySelectorAll('.bar button')),count=document.getElementById('count');
function apply(f){var n=0;rows.forEach(function(r){var show=f==='all'||r.getAttribute('data-setup')===f;r.hidden=!show;if(show)n++});
btns.forEach(function(b){b.classList.toggle('on',b.getAttribute('data-f')===f)});count.textContent=n+(n===1?' stock':' stocks');}
btns.forEach(function(b){b.addEventListener('click',function(){apply(b.getAttribute('data-f'))})});apply('all');})();
</script></body></html>"""


SCORE_BUCKETS = [("70 and above", 70, 101), ("55 to 69", 55, 70), ("Under 55", 0, 55)]


def backtest_html(all_trades):
    s = summarize(all_trades)
    if s["n"] == 0:
        return ('<section class="bt"><h2>Backtest report card</h2>'
                '<p class="lede">No past trades were found to replay yet.</p></section>')

    def pct(x):
        return f"{x * 100:.0f}%"

    stocks = len({t["symbol"] for t in all_trades})
    tiles = [
        ("Trades replayed", f'{s["n"]:,}', f"across {stocks:,} stocks"),
        ("Win rate", pct(s["win"]), "trades that ended in profit"),
        ("Average R", fr(s["avg_r"]), f'median {fr(s["median_r"])}'),
        ("Target hit", pct(s["target"]), f'{pct(s["stopped"])} stopped out, {pct(s["timed"])} timed out'),
        ("Average planned R:R", f'1:{s["avg_rr"]:.1f}', f'{pct(s["res_share"])} aimed at a resistance'),
        ("Average hold", f'{s["weeks"]:.0f} weeks', f"limit {BT_MAX_HOLD_WEEKS} weeks"),
    ]
    band = "".join(f'<div><div class="k">{k}</div><div class="v">{v}</div><div class="sub">{sub}</div></div>'
                   for k, v, sub in tiles)

    # how the trades ended
    groups = [
        ("Target at a resistance", lambda t: t["outcome"] == "target" and t["target_basis"] == "resistance"),
        ("Target at 1:%g" % FALLBACK_RR, lambda t: t["outcome"] == "target" and t["target_basis"] != "resistance"),
        ("Stop-loss", lambda t: t["outcome"] == "stop"),
        ("Time exit after %d weeks" % BT_MAX_HOLD_WEEKS, lambda t: t["outcome"] == "time"),
    ]
    exit_rows = ""
    for name, test in groups:
        sel = [t for t in all_trades if test(t)]
        g = summarize(sel)
        vals = ["0", "\u2013", "\u2013"] if not sel else [f'{g["n"]:,}', pct(g["n"] / s["n"]), fr(g["avg_r"])]
        cells = "".join(f'<td class="num r" data-label="{lab}">{val}</td>'
                        for lab, val in zip(["Trades", "Share", "Average R"], vals))
        exit_rows += f'<tr><td data-label="Exit reason"><b>{name}</b></td>{cells}</tr>'

    # does a higher score do better
    labels = ["Trades", "Win rate", "Average R", "Target hit"]
    body, buckets = "", []
    for name, lo, hi in SCORE_BUCKETS:
        b = summarize([t for t in all_trades if lo <= t["score"] < hi])
        buckets.append(b)
        vals = (["0", "\u2013", "\u2013", "\u2013"] if b["n"] == 0
                else [f'{b["n"]:,}', pct(b["win"]), fr(b["avg_r"]), pct(b["target"])])
        cells = "".join(f'<td class="num r" data-label="{lab}">{val}</td>' for lab, val in zip(labels, vals))
        body += f'<tr><td data-label="Score at signal"><b>{name}</b></td>{cells}</tr>'
    top, low_b = buckets[0], buckets[2]
    if top["n"] >= 30 and low_b["n"] >= 30:
        if top["avg_r"] > low_b["avg_r"] + 0.05:
            verdict = (f'Signals scoring 70 and above averaged {fr(top["avg_r"])} per trade, against '
                       f'{fr(low_b["avg_r"])} for scores under 55. In this history a higher score went with better results.')
        else:
            verdict = (f'Signals scoring 70 and above averaged {fr(top["avg_r"])} per trade, against '
                       f'{fr(low_b["avg_r"])} for scores under 55. A higher score did not clearly do better here, '
                       'so use the score to sort the list, not as a promise of accuracy.')
    else:
        verdict = "Some score groups have too few trades to say whether a higher score does better."

    # the latest trades, with the full plan of each
    latest = sorted(all_trades, key=lambda t: (t["entry_date"], t["symbol"]), reverse=True)[:LOG_ROWS]
    log_rows = ""
    for t in latest:
        res = "none above" if np.isnan(t["resistance"]) else money(t["resistance"])
        basis = "at resistance" if t["target_basis"] == "resistance" else t["target_basis"]
        cls = "gain" if t["r"] > 0 else "loss"
        log_rows += (
            f'<tr><td data-label="Stock"><b>{escape(t["symbol"])}</b></td>'
            f'<td data-label="Signal week">{t["signal_date"]:%d %b %Y}</td>'
            f'<td data-label="Entry date">{t["entry_date"]:%d %b %Y}</td>'
            f'<td class="num r" data-label="Entry price">{money(t["entry"])}</td>'
            f'<td class="num r" data-label="Stop-loss">{money(t["stop"])}<small>\u2212{t["risk_pct"] * 100:.1f}%</small></td>'
            f'<td class="num r" data-label="Nearest resistance">{res}</td>'
            f'<td class="num r" data-label="Target">{money(t["target"])}<small>{basis}</small></td>'
            f'<td class="num r" data-label="Risk:reward">1:{t["rr"]:.1f}</td>'
            f'<td data-label="Exit reason">{escape(t["exit_reason"])}<small>{t["exit_date"]:%d %b %Y}</small></td>'
            f'<td class="num r {cls}" data-label="Result">{fr(t["r"])}</td></tr>')
    return (
        '<section class="bt"><h2>Backtest report card: 200 EMA breakout strategy</h2>'
        '<p class="lede">Your 200 EMA rules replayed on the full weekly history of every NSE stock that passes the filters above.</p>'
        f'<section class="band">{band}</section>'
        '<div class="tw"><table class="small"><thead><tr><th>How trades ended</th><th class="r">Trades</th>'
        f'<th class="r">Share</th><th class="r">Average R</th></tr></thead><tbody>{exit_rows}</tbody></table></div>'
        '<div class="tw"><table class="small"><thead><tr><th>Score at signal</th><th class="r">Trades</th>'
        '<th class="r">Win rate</th><th class="r">Average R</th><th class="r">Target hit</th></tr></thead>'
        f'<tbody>{body}</tbody></table></div>'
        f'<div class="how"><p><b>{verdict}</b></p></div>'
        f'<h2 class="h3">Latest {len(latest)} trades</h2>'
        '<div class="tw"><table><thead><tr><th>Stock</th><th>Signal week</th><th>Entry date</th><th class="r">Entry price</th>'
        '<th class="r">Stop-loss</th><th class="r">Nearest resistance</th><th class="r">Target</th>'
        '<th class="r">Risk:reward</th><th>Exit reason</th><th class="r">Result</th></tr></thead>'
        f'<tbody>{log_rows}</tbody></table></div>'
        '<p class="how">Every trade is in <a href="backtest_trades.csv">backtest_trades.csv</a>.</p>'
        '<div class="how">'
        '<p><b>Entry:</b> in the 12 weeks before a candle, the price touched or traded around the weekly 200 EMA in at least 2 weeks '
        '(a week counts when its range came within 2% of the EMA; they need not be adjacent). That candle is bullish and closes above the EMA, '
        'but no more than 8% above it. It is the confirmation candle. A close above the EMA alone is not an entry. '
        f'Buy only when a later week trades above the confirmation candle\'s high, within {TRIGGER_WEEKS} weeks. The fill is that high, or the open '
        'if the week opens above it. If a week closes below the EMA first, the setup is cancelled.</p>'
        f'<p><b>Stop and exit:</b> stop is {ATR_MULT:g} weekly ATRs below the confirmation candle\'s close. The target is the nearest swing '
        f'high above the entry (the highest of {RES_PIVOT} weeks on each side, looked up in the last {RES_LOOKBACK // 52} years, using only past weeks) that '
        f'pays at least {MIN_RR_RESISTANCE:g} times the risk; closer ones are skipped. With none, the target is 1:{FALLBACK_RR:g} and the resistance column shows the nearest swing high for reference. The whole position leaves at the stop, the target, or the close of week '
        f'{BT_MAX_HOLD_WEEKS}. One trade at a time per stock. When a weekly bar could have hit both the stop and the target, the stop is assumed. '
        'A gap past the stop or the target fills at the open. R means profit divided by the risk taken, so +1R is one risk unit won.</p>'
        '<p><b>Read with care:</b> only stocks listed today are tested, so companies that failed or were delisted are missing '
        'and the results look better than real life. Brokerage, taxes and slippage are not included. '
        'Weekly bars cannot show what happened first inside a week. Past results do not promise future ones.</p></div></section>')


def watch_html(rows):
    if not rows:
        return ""
    body = ""
    for r in sorted(rows, key=lambda r: abs(r["dist"])):
        sym = r["symbol"]
        link = "https://in.tradingview.com/chart/?interval=W&symbol=" + quote("NSE:" + sym, safe="")
        side = f'{r["dist"] * 100:+.1f}%'.replace("-", "\u2212")
        cls = "gain" if r["dist"] >= 0 else "loss"
        body += (
            f'<tr><td class="co" data-label="Stock"><a class="nm" href="{link}" target="_blank" rel="noopener noreferrer">{escape(sym)}</a>'
            f'<div class="sub">{escape(r["name"])}</div></td>'
            f'<td class="num r" data-label="Close">{money(r["close"])}</td>'
            f'<td class="num r" data-label="200 EMA">{money(r["ema"])}</td>'
            f'<td class="num r {cls}" data-label="Close vs EMA">{side}</td>'
            f'<td class="num r" data-label="Weeks near the EMA">{r["touches"]} of {ZONE_LOOKBACK}</td>'
            f'<td class="num r" data-label="Liquidity">\u20b9{r["traded_cr"]:.1f} Cr/day</td>'
            f'<td data-label="Past signals">{history_cell(r)}</td>'
            f'<td data-label="2 year chart">{sparkline(r)}</td></tr>')
    return (
        '<section class="bt"><h2>Watching: around the 200 EMA, no confirmation yet</h2>'
        '<p class="lede">Price has touched or traded around the weekly 200 EMA. Wait for a bullish candle to close above it, '
        'then buy above that candle\'s high. Closest to the EMA first.</p>'
        '<div class="tw"><table><thead><tr><th>Stock</th><th class="r">Close</th><th class="r">200 EMA</th>'
        '<th class="r">Close vs EMA</th><th class="r">Weeks near the EMA</th><th class="r">Liquidity</th>'
        '<th>Past signals</th><th>2 year chart</th></tr></thead>'
        f'<tbody>{body}</tbody></table></div></section>')


def build_page(rows, meta, today, all_trades):
    watch_rows = [r for r in rows if r["setup"] == WATCH_SETUP]
    rows = sorted([r for r in rows if r["setup"] != WATCH_SETUP], key=lambda r: (-r["score"], r["symbol"]))
    if rows:
        body = ('<div class="tw"><table><thead><tr><th>#</th><th>Stock</th><th class="r">Score</th>'
                '<th class="r">Close</th><th class="r">Volume</th><th class="r">Vs Nifty 26w</th>'
                '<th class="r">Liquidity</th><th>Trade plan</th><th>Past signals</th><th>2 year chart</th></tr></thead><tbody>'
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
        "__PASSED__": f'{meta["passed"]:,}', "__N_EMA__": str(n_ema), "__N_ATH__": str(n_ath), "__N_WATCH__": str(len(watch_rows)), "__WATCH__": watch_html(watch_rows), "__BODY__": body,
        "__ZMIN__": str(ZONE_MIN_BARS), "__ZLOOK__": str(ZONE_LOOKBACK), "__WB__": f"{WATCH_BELOW * 100:.0f}", "__CM__": f"{CONF_MAX_ABOVE * 100:.0f}", "__BACKTEST__": backtest_html(all_trades),
        "__MINW__": str(MIN_WEEKS), "__MINRR__": f"{MIN_RR_RESISTANCE:g}", "__FALLRR__": f"{FALLBACK_RR:g}", "__TRIGW__": str(TRIGGER_WEEKS), "__LIQ__": f"{MIN_TRADED_VALUE / 1e7:.0f}", "__PRICE__": f"{MIN_PRICE:.0f}",
        "__DROPPED__": dropped,
    }.items():
        html = html.replace(key, val)
    return html


def write_outputs(rows, meta, today, all_trades):
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "index.html"), "w", encoding="utf-8") as fh:
        fh.write(build_page(rows, meta, today, all_trades))
    watch_rows = [r for r in rows if r["setup"] == WATCH_SETUP]
    rows = [r for r in rows if r["setup"] != WATCH_SETUP]
    wcols = ["symbol", "name", "close", "ema", "dist", "touches", "traded_cr"]
    wt = pd.DataFrame(watch_rows, columns=wcols) if watch_rows else pd.DataFrame(columns=wcols)
    wt["past_trades"] = [(r.get("hist") or {}).get("n") for r in watch_rows]
    wt["past_avg_r"] = [(r.get("hist") or {}).get("avg_r") for r in watch_rows]
    if len(wt):
        wt = wt.reindex(wt["dist"].abs().sort_values().index)
    wt.round(4).to_csv(os.path.join(OUT_DIR, "watching.csv"), index=False)
    cols = ["symbol", "name", "setup", "score", "close", "dist", "ema", "ath", "vol_ratio", "rs",
            "traded_cr", "signal_date", "trigger", "stop", "resistance", "target", "target_basis", "plan_rr",
            "t1", "t2", "risk_pct"]
    table = pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)
    hist = [r.get("hist") or {} for r in rows]
    table["past_trades"] = [h.get("n") for h in hist]
    table["past_win_rate"] = [h.get("win") for h in hist]
    table["past_avg_r"] = [h.get("avg_r") for h in hist]
    table["signal_date"] = pd.to_datetime(table["signal_date"]).dt.strftime("%Y-%m-%d")
    table = table.sort_values(["score", "symbol"], ascending=[False, True]).round(4)
    table.to_csv(os.path.join(OUT_DIR, "results.csv"), index=False)
    log_cols = ["symbol", "signal_week", "entry_date", "entry", "stop", "risk_pct", "nearest_resistance", "target",
                "target_basis", "planned_rr", "exit_date", "exit_price", "exit_reason", "result_r", "weeks_held", "score"]
    log_rows = [{
        "symbol": t["symbol"], "signal_week": t["signal_date"].date(), "entry_date": t["entry_date"].date(),
        "entry": t["entry"], "stop": t["stop"], "risk_pct": t["risk_pct"], "nearest_resistance": t["resistance"],
        "target": t["target"], "target_basis": t["target_basis"], "planned_rr": t["rr"],
        "exit_date": t["exit_date"].date(), "exit_price": t["exit_price"], "exit_reason": t["exit_reason"],
        "result_r": t["r"], "weeks_held": t["weeks"], "score": t["score"]} for t in all_trades]
    trades_df = pd.DataFrame(log_rows, columns=log_cols)
    if len(trades_df):
        trades_df = trades_df.sort_values(["entry_date", "symbol"], ascending=[False, True])
    trades_df.round(4).to_csv(os.path.join(OUT_DIR, "backtest_trades.csv"), index=False)


# ---------------------------------------------------------------------
# 5. Put it together
# ---------------------------------------------------------------------
def run_scan(universe, data, nifty_close, today):
    meta = {"scanned": len(universe), "no_data": 0, "short_history": 0, "stale": 0,
            "penny": 0, "illiquid": 0, "no_setup": 0, "flagged": 0, "watching": 0, "passed": 0}
    rows, all_trades = [], []
    for symbol, name in zip(universe["symbol"], universe["name"]):
        df = data.get(symbol)
        if df is None:
            meta["no_data"] += 1
            continue
        found, reason = analyze(symbol, name, df, nifty_close, today)
        meta[reason] = meta.get(reason, 0) + 1
        if reason in ("no_setup", "flagged", "watching"):
            trades = history_trades(df, nifty_close)
            for t in trades:
                t["symbol"] = symbol
            all_trades.extend(trades)
            stat = summarize(trades)
            for r in found:
                if r["setup"] in (EMA_SETUP, WATCH_SETUP):
                    r["hist"] = stat
        rows.extend(found)
    meta["passed"] = meta["no_setup"] + meta["flagged"] + meta["watching"]
    return rows, meta, all_trades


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
    nifty_close = fetch_nifty_close()
    rows, meta, all_trades = run_scan(universe, data, nifty_close, today)
    write_outputs(rows, meta, today, all_trades)
    log(f"Done in {(time.time() - started) / 60:.1f} min. {meta['flagged']} stocks flagged, "
        f"{len(rows)} setups, {len(all_trades)} past trades replayed. Dropped: {meta}")


if __name__ == "__main__":
    main()
