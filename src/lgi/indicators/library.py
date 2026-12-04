"""Indicator library for Groups A-E (OHLCV-computable subset of the source catalogue).

Every series at bar t depends only on bars <= t (causal). Session-based values reset at
the start of each trading session. Session boundaries use the calendar date of the bar.

Column names produced here are the names used by strategies/catalogue (see DSL docs).
Sources and formulas are documented per block; interpretation choices are in the README.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

BASE_COLUMNS = ["open", "high", "low", "close", "volume"]


# ---------------------------------------------------------------------------
# Primitive helpers
# ---------------------------------------------------------------------------
def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def wilder(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1)
    return tr.max(axis=1, skipna=False)


def sign_change(series: pd.Series) -> pd.Series:
    """+1 when the series rose versus the previous bar, -1 when it fell, 0 otherwise."""
    return np.sign(series.diff()).fillna(0.0)


def linreg_slope_r2(values: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Rolling OLS slope (per bar) and R-squared over trailing windows of length n.

    Uses numpy sliding windows; NaN in a window gives NaN output for that bar.
    """
    out_slope = np.full(len(values), np.nan)
    out_r2 = np.full(len(values), np.nan)
    if len(values) < n:
        return out_slope, out_r2
    x = np.arange(n, dtype=float)
    xc = x - x.mean()
    sxx = float(np.dot(xc, xc))
    windows = np.lib.stride_tricks.sliding_window_view(values, n)
    finite = np.isfinite(windows).all(axis=1)
    yc = windows - windows.mean(axis=1, keepdims=True)
    sxy = yc @ xc
    syy = (yc * yc).sum(axis=1)
    slope = sxy / sxx
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.where(syy > 0, (sxy * sxy) / (sxx * syy), 0.0)
    slope = np.where(finite, slope, np.nan)
    r2 = np.where(finite, r2, np.nan)
    out_slope[n - 1:] = slope
    out_r2[n - 1:] = r2
    return out_slope, out_r2


# ---------------------------------------------------------------------------
# Session helpers
# ---------------------------------------------------------------------------
def session_keys(ts: pd.Series) -> pd.Series:
    return ts.dt.date


def minute_of_day(ts: pd.Series) -> pd.Series:
    return ts.dt.hour * 60 + ts.dt.minute


def _previous_session_levels(df: pd.DataFrame, session: pd.Series) -> pd.DataFrame:
    """Previous completed session high/low/close mapped to each bar of the current session."""
    daily = pd.DataFrame({
        "session": session.to_numpy(),
        "high": df["high"].to_numpy(),
        "low": df["low"].to_numpy(),
        "close": df["close"].to_numpy(),
    }).groupby("session", sort=True).agg(high=("high", "max"), low=("low", "min"), close=("close", "last"))
    prev = daily.shift(1)
    mapped = prev.reindex(session.to_numpy())
    mapped.index = df.index
    return mapped.rename(columns={"high": "prev_high", "low": "prev_low", "close": "prev_close"})


def _previous_week_levels(df: pd.DataFrame) -> pd.DataFrame:
    iso = df["timestamp"].dt.isocalendar()
    week_key = (iso["year"].astype(int) * 100 + iso["week"].astype(int)).to_numpy()
    tmp = pd.DataFrame({"week": week_key, "high": df["high"].to_numpy(), "low": df["low"].to_numpy()})
    weekly = tmp.groupby("week", sort=False).agg(high=("high", "max"), low=("low", "min"))
    prev = weekly.shift(1)
    mapped = prev.reindex(tmp["week"])
    mapped.index = df.index
    return mapped.rename(columns={"high": "PWH", "low": "PWL"})


def _fractal_swings_per_session(high: np.ndarray, low: np.ndarray):
    """Causal 5-bar fractal swings within one session.

    A pivot high at bar j is confirmed at bar j+2 when high[j] exceeds the two bars before and
    is not below the two bars after. Outputs, per bar: latest confirmed high, latest confirmed
    low, and direction (+1 when the most recent pivot is a high, -1 when it is a low).
    """
    n = len(high)
    sw_hi = np.full(n, np.nan)
    sw_lo = np.full(n, np.nan)
    direction = np.zeros(n)
    last_hi = np.nan
    last_lo = np.nan
    last_type = 0
    for t in range(n):
        j = t - 2
        if j >= 2:
            is_hi = high[j] > high[j - 1] and high[j] > high[j - 2] and high[j] >= high[j + 1] and high[j] >= high[j + 2]
            is_lo = low[j] < low[j - 1] and low[j] < low[j - 2] and low[j] <= low[j + 1] and low[j] <= low[j + 2]
            if is_hi:
                last_hi = high[j]
                last_type = 1
            if is_lo:
                last_lo = low[j]
                last_type = -1
        sw_hi[t] = last_hi
        sw_lo[t] = last_lo
        direction[t] = last_type
    return sw_hi, sw_lo, direction


# ---------------------------------------------------------------------------
# Indicator blocks
# ---------------------------------------------------------------------------
def _block_trend(df: pd.DataFrame, out: Dict[str, pd.Series]) -> None:
    high, low, close, opn = df["high"], df["low"], df["close"], df["open"]
    tr = true_range(high, low, close)

    # ADX / DI (Wilder, 14)
    up = high.diff()
    down = -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    atr14 = wilder(tr, 14)
    pdi = 100.0 * wilder(plus_dm, 14) / atr14
    mdi = 100.0 * wilder(minus_dm, 14) / atr14
    dx = 100.0 * (pdi - mdi).abs() / (pdi + mdi)
    out["ADX_14"] = wilder(dx, 14)
    out["PDI_14"] = pdi
    out["MDI_14"] = mdi

    # Supertrend (ATR 10, multiplier 3). Final bands ratchet; trend flips on close.
    atr10 = wilder(tr, 10)
    hl2 = (high + low) / 2.0
    basic_up = (hl2 + 3.0 * atr10).to_numpy()
    basic_dn = (hl2 - 3.0 * atr10).to_numpy()
    c = close.to_numpy()
    n = len(df)
    final_up = np.full(n, np.nan)
    final_dn = np.full(n, np.nan)
    st_dir = np.zeros(n)
    st_line = np.full(n, np.nan)
    for t in range(n):
        if np.isnan(basic_up[t]) or np.isnan(basic_dn[t]):
            continue
        if t == 0 or np.isnan(final_up[t - 1]):
            final_up[t], final_dn[t] = basic_up[t], basic_dn[t]
            st_dir[t] = 1 if c[t] >= final_dn[t] else -1
        else:
            final_up[t] = basic_up[t] if (basic_up[t] < final_up[t - 1] or c[t - 1] > final_up[t - 1]) else final_up[t - 1]
            final_dn[t] = basic_dn[t] if (basic_dn[t] > final_dn[t - 1] or c[t - 1] < final_dn[t - 1]) else final_dn[t - 1]
            if st_dir[t - 1] == 1:
                st_dir[t] = -1 if c[t] < final_dn[t] else 1
            else:
                st_dir[t] = 1 if c[t] > final_up[t] else -1
        st_line[t] = final_dn[t] if st_dir[t] == 1 else final_up[t]
    out["ST_DIR"] = pd.Series(st_dir, index=df.index)
    out["ST_LINE"] = pd.Series(st_line, index=df.index)

    out["EMA9"] = ema(close, 9)
    out["EMA21"] = ema(close, 21)
    out["EMA20"] = ema(close, 20)
    out["EMA50"] = ema(close, 50)
    out["EMA13"] = ema(close, 13)
    out["EMA20_SLOPE"] = sign_change(out["EMA20"])
    out["EMA50_SLOPE"] = sign_change(out["EMA50"])

    slope20, r2_20 = linreg_slope_r2(c, 20)
    out["LRS_20"] = pd.Series(slope20, index=df.index)
    out["R2_20"] = pd.Series(r2_20, index=df.index)
    out["LRS_MA5"] = out["LRS_20"].rolling(5, min_periods=5).mean()

    # Heikin-Ashi
    ha_close = (opn + high + low + close) / 4.0
    ha_open = np.full(n, np.nan)
    o_arr, h_arr, l_arr = opn.to_numpy(), high.to_numpy(), low.to_numpy()
    hc = ha_close.to_numpy()
    if n:
        ha_open[0] = (o_arr[0] + c[0]) / 2.0
    for t in range(1, n):
        ha_open[t] = (ha_open[t - 1] + hc[t - 1]) / 2.0
    ha_high = np.maximum.reduce([h_arr, ha_open, hc])
    ha_low = np.minimum.reduce([l_arr, ha_open, hc])
    body_top = np.maximum(ha_open, hc)
    body_bot = np.minimum(ha_open, hc)
    color = np.sign(hc - ha_open)
    rng = ha_high - ha_low
    out["HA_COLOR"] = pd.Series(color, index=df.index)
    out["HA_LOWW"] = pd.Series(body_bot - ha_low, index=df.index)
    out["HA_UPW"] = pd.Series(ha_high - body_top, index=df.index)
    small = np.where(rng > 0, np.abs(hc - ha_open) < 0.2 * rng, False).astype(float)
    out["HA_SMALL"] = pd.Series(small, index=df.index)

    # Chandelier Exit (22, 3). Long stop ratchets up while price holds above it.
    atr22 = wilder(tr, 22)
    hh22 = high.rolling(22, min_periods=22).max().to_numpy()
    ll22 = low.rolling(22, min_periods=22).min().to_numpy()
    a22 = atr22.to_numpy()
    long_stop = np.full(n, np.nan)
    short_stop = np.full(n, np.nan)
    ce_dir = np.zeros(n)
    for t in range(n):
        if np.isnan(a22[t]) or np.isnan(hh22[t]):
            continue
        raw_long = hh22[t] - 3.0 * a22[t]
        raw_short = ll22[t] + 3.0 * a22[t]
        if t == 0 or np.isnan(long_stop[t - 1]):
            long_stop[t], short_stop[t] = raw_long, raw_short
            ce_dir[t] = 1 if c[t] >= raw_long else -1
            continue
        long_stop[t] = max(raw_long, long_stop[t - 1]) if c[t - 1] > long_stop[t - 1] else raw_long
        short_stop[t] = min(raw_short, short_stop[t - 1]) if c[t - 1] < short_stop[t - 1] else raw_short
        if c[t] > short_stop[t - 1]:
            ce_dir[t] = 1
        elif c[t] < long_stop[t - 1]:
            ce_dir[t] = -1
        else:
            ce_dir[t] = ce_dir[t - 1]
    out["CE_LONG"] = pd.Series(long_stop, index=df.index)
    out["CE_SHORT"] = pd.Series(short_stop, index=df.index)
    out["CE_DIR"] = pd.Series(ce_dir, index=df.index)


def _block_momentum(df: pd.DataFrame, out: Dict[str, pd.Series]) -> None:
    close = df["close"]
    delta = close.diff()
    gain = wilder(delta.clip(lower=0.0), 14)
    loss = wilder((-delta).clip(lower=0.0), 14)
    rs = gain / loss
    rsi = 100.0 - 100.0 / (1.0 + rs)
    rsi = rsi.where(loss != 0, 100.0).mask((gain == 0) & (loss == 0), 50.0)
    out["RSI_14"] = rsi

    macd = ema(close, 12) - ema(close, 26)
    sig = ema(macd, 9)
    out["MACD"] = macd
    out["MACD_SIG"] = sig
    out["MACD_HIST"] = macd - sig

    out["ROC_12"] = 100.0 * (close / close.shift(12) - 1.0)

    ema13 = out["EMA13"] if "EMA13" in out else ema(close, 13)
    ema13_up = ema13.diff() > 0
    ema13_dn = ema13.diff() < 0
    hist_up = out["MACD_HIST"].diff() > 0
    hist_dn = out["MACD_HIST"].diff() < 0
    green = ema13_up & hist_up
    red = ema13_dn & hist_dn
    state = np.where(green, 1.0, np.where(red, -1.0, 0.0))
    out["ELDER"] = pd.Series(state, index=df.index)

    k_raw = (rsi - rsi.rolling(14, min_periods=14).min()) / (
        rsi.rolling(14, min_periods=14).max() - rsi.rolling(14, min_periods=14).min()) * 100.0
    stk = k_raw.rolling(3, min_periods=3).mean()
    out["STK"] = stk
    out["STD"] = stk.rolling(3, min_periods=3).mean()


def _block_volatility(df: pd.DataFrame, out: Dict[str, pd.Series]) -> None:
    high, low, close = df["high"], df["low"], df["close"]
    tr = true_range(high, low, close)
    atr14 = wilder(tr, 14)
    atrp = 100.0 * atr14 / close
    out["ATRP_14"] = atrp
    out["ATRP_MA10"] = atrp.rolling(10, min_periods=10).mean()

    mid = close.rolling(20, min_periods=20).mean()
    sd = close.rolling(20, min_periods=20).std(ddof=0)
    bb_up, bb_lo = mid + 2.0 * sd, mid - 2.0 * sd
    bbw = 100.0 * (bb_up - bb_lo) / mid.replace(0, np.nan)
    out["BB_UP"], out["BB_MID"], out["BB_LO"] = bb_up, mid, bb_lo
    out["BBW_20"] = bbw
    out["BBW_MA10"] = bbw.rolling(10, min_periods=10).mean()

    tr_sum14 = tr.rolling(14, min_periods=14).sum()
    rng14 = high.rolling(14, min_periods=14).max() - low.rolling(14, min_periods=14).min()
    with np.errstate(divide="ignore", invalid="ignore"):
        out["CHOP_14"] = 100.0 * np.log10(tr_sum14 / rng14) / np.log10(14)

    change = (close - close.shift(10)).abs()
    volatility = close.diff().abs().rolling(10, min_periods=10).sum()
    out["KER_10"] = change / volatility.replace(0, np.nan)

    # Keltner (EMA20 +/- 1.5 ATR10) and TTM squeeze (Bollinger inside Keltner).
    kc_mid = ema(close, 20)
    atr10 = wilder(tr, 10)
    kc_up = kc_mid + 1.5 * atr10
    kc_lo = kc_mid - 1.5 * atr10
    out["KC_UP"], out["KC_MID"], out["KC_LO"] = kc_up, kc_mid, kc_lo
    sqz_on = (bb_up < kc_up) & (bb_lo > kc_lo)
    prev_on = sqz_on.shift(1, fill_value=False).astype(bool)
    release = prev_on & (~sqz_on)
    out["TTM_REL"] = release.astype(float)
    hh = high.rolling(20, min_periods=20).max()
    ll = low.rolling(20, min_periods=20).min()
    resid = close - ((hh + ll) / 2.0 + mid) / 2.0
    # TTM momentum = linear regression value of the residual at the current bar.
    x = np.arange(20, dtype=float)
    vals = resid.to_numpy(dtype=float)
    fitted = np.full(len(vals), np.nan)
    if len(vals) >= 20:
        win = np.lib.stride_tricks.sliding_window_view(vals, 20)
        xm = x.mean()
        slope = (win - win.mean(axis=1, keepdims=True)) @ (x - xm) / float(np.dot(x - xm, x - xm))
        fitted_last = win.mean(axis=1) + slope * ((19) - xm)
        fitted[19:] = np.where(np.isfinite(win).all(axis=1), fitted_last, np.nan)
    out["TTM_MOM"] = pd.Series(fitted, index=df.index)


def _block_volume(df: pd.DataFrame, out: Dict[str, pd.Series], session: pd.Series) -> None:
    high, low, close, vol = df["high"], df["low"], df["close"], df["volume"]
    tp = (high + low + close) / 3.0
    pv = (tp * vol).groupby(session).cumsum()
    cv = vol.groupby(session).cumsum()
    vwap = pv / cv.replace(0, np.nan)
    tp2v = (tp * tp * vol).groupby(session).cumsum()
    var = (tp2v / cv.replace(0, np.nan) - vwap * vwap).clip(lower=0.0)
    sd = np.sqrt(var)
    out["VWAP"] = vwap
    out["VWAP_UP1"], out["VWAP_LO1"] = vwap + sd, vwap - sd
    out["VWAP_UP2"], out["VWAP_LO2"] = vwap + 2 * sd, vwap - 2 * sd

    rng = (high - low).replace(0, np.nan)
    mfm = ((close - low) - (high - close)) / rng
    mfm = mfm.fillna(0.0)
    out["CMF_20"] = (mfm * vol).rolling(20, min_periods=20).sum() / vol.rolling(20, min_periods=20).sum().replace(0, np.nan)

    sma5 = vol.rolling(5, min_periods=5).mean()
    sma20 = vol.rolling(20, min_periods=20).mean()
    out["VOL_OSC"] = 100.0 * (sma5 - sma20) / sma20.replace(0, np.nan)
    out["RVOL_20"] = vol / sma20.replace(0, np.nan)

    mf = tp * vol
    d = tp.diff()
    pos = mf.where(d > 0, 0.0).rolling(14, min_periods=14).sum()
    neg = mf.where(d < 0, 0.0).rolling(14, min_periods=14).sum()
    ratio = pos / neg.replace(0, np.nan)
    mfi = 100.0 - 100.0 / (1.0 + ratio)
    out["MFI_14"] = mfi.mask(neg == 0, 100.0).mask((pos == 0) & (neg == 0), 50.0)

    step = np.sign(close.diff()).fillna(0.0)
    first = session.ne(session.shift(1))
    step = step.mask(first, 0.0)
    obv = (step * vol).groupby(session).cumsum()
    out["OBV"] = obv
    out["OBV_MA20"] = obv.rolling(20, min_periods=20).mean()


def _block_price_structure(df: pd.DataFrame, out: Dict[str, pd.Series], session: pd.Series) -> None:
    ts = df["timestamp"]
    mod = minute_of_day(ts)
    high, low, close, opn = df["high"], df["low"], df["close"], df["open"]

    prev = _previous_session_levels(df, session)
    pdh, pdl, prev_close = prev["prev_high"], prev["prev_low"], prev["prev_close"]
    p = (pdh + pdl + prev_close) / 3.0
    bc = (pdh + pdl) / 2.0
    tc = 2.0 * p - bc
    out["CPR_P"] = p
    out["CPR_TC"] = pd.concat([tc, bc], axis=1).max(axis=1)
    out["CPR_BC"] = pd.concat([tc, bc], axis=1).min(axis=1)
    out["PDH"], out["PDL"], out["PREV_CLOSE"] = pdh, pdl, prev_close

    rng = pdh - pdl
    out["CAM_H4"] = prev_close + 1.1 * rng / 2.0
    out["CAM_H3"] = prev_close + 1.1 * rng / 4.0
    out["CAM_L3"] = prev_close - 1.1 * rng / 4.0
    out["CAM_L4"] = prev_close - 1.1 * rng / 2.0

    weekly = _previous_week_levels(df)
    out["PWH"], out["PWL"] = weekly["PWH"], weekly["PWL"]

    session_open = opn.groupby(session).transform("first")
    out["SESSION_OPEN"] = session_open
    gap = session_open - prev_close
    gap_dir = np.sign(gap).fillna(0.0)
    out["GAP_DIR"] = gap_dir

    def opening_range(minutes_end: int, prefix_hi: str, prefix_lo: str) -> None:
        mask = mod < minutes_end
        hi_map = high.where(mask).groupby(session).max()
        lo_map = low.where(mask).groupby(session).min()
        hi = session.map(hi_map).astype(float)
        lo = session.map(lo_map).astype(float)
        available = mod >= minutes_end
        out[prefix_hi] = hi.where(available)
        out[prefix_lo] = lo.where(available)

    opening_range(9 * 60 + 30, "ORH", "ORL")          # first 15 minutes after 09:15
    out["ORMID"] = (out["ORH"] + out["ORL"]) / 2.0
    opening_range(10 * 60 + 15, "IBH", "IBL")         # first 60 minutes after 09:15
    out["IBMID"] = (out["IBH"] + out["IBL"]) / 2.0

    sw_hi = np.full(len(df), np.nan)
    sw_lo = np.full(len(df), np.nan)
    fib_dir = np.zeros(len(df))
    hi_arr, lo_arr = high.to_numpy(), low.to_numpy()
    positions = np.arange(len(df))
    for _, idx in pd.Series(positions).groupby(session.to_numpy()).groups.items():
        idx = np.asarray(idx, dtype=int)
        h_s, l_s, d_s = _fractal_swings_per_session(hi_arr[idx], lo_arr[idx])
        sw_hi[idx], sw_lo[idx], fib_dir[idx] = h_s, l_s, d_s
    out["SW_HI"] = pd.Series(sw_hi, index=df.index)
    out["SW_LO"] = pd.Series(sw_lo, index=df.index)
    out["FIB_DIR"] = pd.Series(fib_dir, index=df.index)
    span = out["SW_HI"] - out["SW_LO"]
    for f, tag in ((0.382, "382"), (0.5, "500"), (0.618, "618"), (0.786, "786")):
        out[f"FIB_UP_{tag}"] = out["SW_HI"] - span * f
        out[f"FIB_DN_{tag}"] = out["SW_LO"] + span * f


def compute_indicators(bars: pd.DataFrame) -> pd.DataFrame:
    """Compute every Group A-E series for a bar frame.

    ``bars`` must contain timestamp (datetime64, sorted ascending), open, high, low, close,
    volume. Returns a DataFrame aligned to ``bars.index``. Warm-up bars are NaN.
    """
    missing = [c for c in ["timestamp"] + BASE_COLUMNS if c not in bars.columns]
    if missing:
        raise KeyError(f"compute_indicators needs columns {missing}")
    df = bars.reset_index(drop=True)
    session = session_keys(df["timestamp"]).reset_index(drop=True)
    out: Dict[str, pd.Series] = {}
    _block_trend(df, out)
    _block_momentum(df, out)
    _block_volatility(df, out)
    _block_volume(df, out, session)
    _block_price_structure(df, out, session)
    result = pd.DataFrame(out)
    result.index = bars.index
    frame = pd.concat([bars[BASE_COLUMNS].astype(float), result], axis=1)
    frame["timestamp"] = bars["timestamp"]
    return frame


def indicator_columns() -> list:
    """Names of every computed series, derived from a tiny probe frame so the list never drifts."""
    rng = np.random.default_rng(0)
    n = 400
    ts = pd.date_range("2020-01-01 09:15", periods=n, freq="5min")
    close = 100 + np.cumsum(rng.normal(0, 0.1, n))
    df = pd.DataFrame({
        "timestamp": ts, "open": close, "high": close + 0.2, "low": close - 0.2,
        "close": close, "volume": rng.integers(100, 1000, n).astype(float),
    })
    return [c for c in compute_indicators(df).columns if c not in BASE_COLUMNS + ["timestamp"]]
