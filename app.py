import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

# Mobile-first, signal-only prototype. No exchange order placement.
API = "https://api.india.delta.exchange"
SYMBOL = "BTCUSD"
TF = "5m"
BAR = 300

st.set_page_config(page_title="BTC Signal Desk", page_icon="₿", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1rem; padding-bottom: 2rem; max-width: 1100px;}
[data-testid="stMetric"] {background: rgba(120,120,120,.08); padding: 10px; border-radius: 10px;}
.small-note {font-size: .85rem; opacity: .8;}
@media (max-width: 640px) {
  .block-container {padding-left: .7rem; padding-right: .7rem;}
  h1 {font-size: 1.55rem !important;}
}
</style>
""", unsafe_allow_html=True)

st.title("₿ BTC Signal Desk")
st.caption("Mobile-friendly • BTCUSD • 5-minute • EMA 9 + VWAP + Volume + Price Action")
with st.sidebar:
    st.subheader("Market")
    st.write("Exchange data: Delta Exchange India public candles")
    st.write("Symbol: BTCUSD")
    st.write("Timeframe: 5 minutes")
    refresh = st.button("🔄 Refresh data", use_container_width=True)
    st.info("Signal-only. This app does not place trades and does not need exchange API keys.")

@st.cache_data(ttl=15, show_spinner=False)
def fetch_candles():
    end = int(time.time())
    start = end - 2400 * BAR
    r = requests.get(
        f"{API}/v2/history/candles",
        params={"resolution": TF, "symbol": SYMBOL, "start": start, "end": end},
        headers={"Accept": "application/json", "User-Agent": "btc-signal-desk/2.0"},
        timeout=15,
    )
    r.raise_for_status()
    j = r.json()
    if not j.get("success") or not j.get("result"):
        raise RuntimeError(f"Market data response: {j}")
    d = pd.DataFrame(j["result"])
    need = ["time", "open", "high", "low", "close", "volume"]
    if not set(need).issubset(d.columns):
        raise RuntimeError(f"Unexpected candle fields: {list(d.columns)}")
    for c in need:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[need].dropna().drop_duplicates("time").sort_values("time").reset_index(drop=True)
    # Do not use the still-forming candle.
    current_bucket = int(time.time() // BAR) * BAR
    d = d[d.time < current_bucket].reset_index(drop=True)
    if len(d) < 80:
        raise RuntimeError("Not enough completed candles.")
    return d

if refresh:
    fetch_candles.clear()

def indicators(d):
    d = d.copy()
    d["ema9"] = d.close.ewm(span=9, adjust=False).mean()
    day = pd.to_datetime(d.time, unit="s", utc=True).dt.date
    typical = (d.high + d.low + d.close) / 3
    pv = typical * d.volume
    cumvol = d.volume.groupby(day).cumsum().replace(0, np.nan)
    d["vwap"] = pv.groupby(day).cumsum() / cumvol
    d["vol_avg20"] = d.volume.rolling(20).mean()
    return d

def candle_patterns(row, prev):
    body = abs(row.close - row.open)
    rng = max(row.high - row.low, 1e-9)
    upper = row.high - max(row.open, row.close)
    lower = min(row.open, row.close) - row.low
    bull_engulf = (prev.close < prev.open and row.close > row.open and
                   row.open <= prev.close and row.close >= prev.open)
    bear_engulf = (prev.close > prev.open and row.close < row.open and
                   row.open >= prev.close and row.close <= prev.open)
    bull_pin = lower >= body * 2 and upper <= body * 1.2 and row.close > row.open
    bear_pin = upper >= body * 2 and lower <= body * 1.2 and row.close < row.open
    names = []
    if bull_engulf: names.append("Bullish engulfing")
    if bear_engulf: names.append("Bearish engulfing")
    if bull_pin: names.append("Bullish pin bar")
    if bear_pin: names.append("Bearish pin bar")
    return names, bull_engulf or bull_pin, bear_engulf or bear_pin

def price_action(d):
    # Pivot highs/lows confirmed with 2 candles on each side.
    w = d.copy()
    w["pivot_high"] = (w.high == w.high.rolling(5, center=True).max())
    w["pivot_low"] = (w.low == w.low.rolling(5, center=True).min())
    ph = w.loc[w.pivot_high, ["time", "high"]].tail(8)
    pl = w.loc[w.pivot_low, ["time", "low"]].tail(8)

    structure = "Range / unclear"
    if len(ph) >= 2 and len(pl) >= 2:
        higher_high = ph.high.iloc[-1] > ph.high.iloc[-2]
        higher_low = pl.low.iloc[-1] > pl.low.iloc[-2]
        lower_high = ph.high.iloc[-1] < ph.high.iloc[-2]
        lower_low = pl.low.iloc[-1] < pl.low.iloc[-2]
        if higher_high and higher_low: structure = "Bullish structure (HH + HL)"
        elif lower_high and lower_low: structure = "Bearish structure (LH + LL)"

    last = w.iloc[-1]
    prior = w.iloc[-2]
    recent_high = float(w.high.iloc[-21:-1].max())
    recent_low = float(w.low.iloc[-21:-1].min())
    bull_sweep = last.low < recent_low and last.close > recent_low
    bear_sweep = last.high > recent_high and last.close < recent_high
    bull_bos = last.close > recent_high
    bear_bos = last.close < recent_low

    # Three-candle fair value gap (simple price-gap definition).
    bull_fvg = last.low > float(w.high.iloc[-3])
    bear_fvg = last.high < float(w.low.iloc[-3])

    # Basic order-block proxy: last opposite candle before a recent 20-bar range break.
    bull_ob = bear_ob = None
    for i in range(len(w)-2, max(2, len(w)-22), -1):
        candidate = w.iloc[i]
        later = w.iloc[i+1:]
        if candidate.close < candidate.open and (later.close > candidate.high).any():
            bull_ob = (float(candidate.low), float(candidate.high))
            break
    for i in range(len(w)-2, max(2, len(w)-22), -1):
        candidate = w.iloc[i]
        later = w.iloc[i+1:]
        if candidate.close > candidate.open and (later.close < candidate.low).any():
            bear_ob = (float(candidate.low), float(candidate.high))
            break

    patterns, bull_pattern, bear_pattern = candle_patterns(last, prior)
    return {
        "structure": structure, "recent_high": recent_high, "recent_low": recent_low,
        "bull_sweep": bool(bull_sweep), "bear_sweep": bool(bear_sweep),
        "bull_bos": bool(bull_bos), "bear_bos": bool(bear_bos),
        "bull_fvg": bool(bull_fvg), "bear_fvg": bool(bear_fvg),
        "bull_ob": bull_ob, "bear_ob": bear_ob, "patterns": patterns,
        "bull_pattern": bool(bull_pattern), "bear_pattern": bool(bear_pattern)
    }

def make_signal(d, pa):
    cur = d.iloc[-1]
    prev = d.iloc[-2]
    above = cur.close > cur.ema9 and cur.close > cur.vwap
    below = cur.close < cur.ema9 and cur.close < cur.vwap
    vol_ok = pd.notna(cur.vol_avg20) and cur.volume > cur.vol_avg20

    # Points are confluence scores, not win probabilities.
    buy = 0
    sell = 0
    buy += 20 if above else 0
    sell += 20 if below else 0
    buy += 15 if pa["structure"].startswith("Bullish") else 0
    sell += 15 if pa["structure"].startswith("Bearish") else 0
    buy += 15 if pa["bull_sweep"] else 0
    sell += 15 if pa["bear_sweep"] else 0
    buy += 15 if pa["bull_bos"] else 0
    sell += 15 if pa["bear_bos"] else 0
    buy += 10 if pa["bull_pattern"] else 0
    sell += 10 if pa["bear_pattern"] else 0
    buy += 10 if pa["bull_fvg"] else 0
    sell += 10 if pa["bear_fvg"] else 0
    buy += 10 if vol_ok else 0
    sell += 10 if vol_ok else 0

    # EMA/VWAP simultaneous close-cross, followed by break of signal candle.
    bull_cross = (prev.close <= prev.ema9 and prev.close <= prev.vwap and above)
    bear_cross = (prev.close >= prev.ema9 and prev.close >= prev.vwap and below)
    side, score, status = "WAIT", max(buy, sell), "No complete setup"
    entry = sl = t1 = t2 = None

    if bull_cross:
        entry, sl = float(cur.high), float(cur.low)
        if cur.high > prev.high and cur.close > entry:
            side, score, status = "BUY", buy, "Breakout confirmed on closed candle"
        else:
            status = "Bullish crossover: wait for signal-candle high break"
    elif bear_cross:
        entry, sl = float(cur.low), float(cur.high)
        if cur.low < prev.low and cur.close < entry:
            side, score, status = "SELL", sell, "Breakdown confirmed on closed candle"
        else:
            status = "Bearish crossover: wait for signal-candle low break"

    # Do not create a stale/chased entry. Current close breakout is not assumed intrabar.
    if side == "BUY" and entry > sl:
        risk = entry - sl
        t1, t2 = entry + 2*risk, entry + 3*risk
    elif side == "SELL" and sl > entry:
        risk = sl - entry
        t1, t2 = entry - 2*risk, entry - 3*risk
    else:
        entry = sl = t1 = t2 = None

    # Confluence only: no claim that score is probability or verified win rate.
    return {"side": side, "score": int(score), "status": status,
            "entry": entry, "sl": sl, "t1": t1, "t2": t2,
            "volume_ok": bool(vol_ok), "buy_score": int(buy), "sell_score": int(sell)}

try:
    with st.spinner("Loading completed BTC candles..."):
        raw = fetch_candles()
    d = indicators(raw)
    pa = price_action(d)
    sig = make_signal(d, pa)
    last = d.iloc[-1]
    stamp = datetime.fromtimestamp(int(last.time), timezone.utc).strftime("%d %b %Y, %H:%M UTC")

    c1, c2 = st.columns(2)
    c1.metric("BTCUSD close", f"${last.close:,.2f}")
    c2.metric("Last closed candle", stamp)

    st.subheader("Signal")
    if sig["side"] == "BUY":
        st.success(f"🟢 BUY • {sig['status']}")
    elif sig["side"] == "SELL":
        st.error(f"🔴 SELL • {sig['status']}")
    else:
        st.warning(f"🟡 WAIT • {sig['status']}")

    m1, m2, m3 = st.columns(3)
    m1.metric("EMA 9", f"${last.ema9:,.2f}")
    m2.metric("VWAP", f"${last.vwap:,.2f}")
    m3.metric("Volume", "Above 20-bar avg" if sig["volume_ok"] else "Not confirmed")

    if sig["entry"] is not None:
        st.subheader("Trade levels (reference only)")
        a, b = st.columns(2)
        a.metric("Entry trigger", f"${sig['entry']:,.2f}")
        b.metric("Stop loss", f"${sig['sl']:,.2f}")
        a.metric("Target 1 • 1:2", f"${sig['t1']:,.2f}")
        b.metric("Target 2 • 1:3", f"${sig['t2']:,.2f}")
    else:
        st.caption("No entry levels until a valid setup is confirmed. Avoid chasing old breakouts.")

    st.subheader("Price Action")
    st.write(f"**Market structure:** {pa['structure']}")
    flags = [
        ("Bullish liquidity sweep", pa["bull_sweep"]),
        ("Bearish liquidity sweep", pa["bear_sweep"]),
        ("Bullish BOS", pa["bull_bos"]),
        ("Bearish BOS", pa["bear_bos"]),
        ("Bullish FVG", pa["bull_fvg"]),
        ("Bearish FVG", pa["bear_fvg"]),
    ]
    for label, value in flags:
        st.write(("✅ " if value else "▫️ ") + label)
    st.write("**Candle pattern:** " + (", ".join(pa["patterns"]) if pa["patterns"] else "No strong pattern on latest closed candle"))
    st.write(f"**Recent range high / low:** ${pa['recent_high']:,.2f} / ${pa['recent_low']:,.2f}")
    if pa["bull_ob"]:
        st.write(f"**Bullish OB proxy:** ${pa['bull_ob'][0]:,.2f} to ${pa['bull_ob'][1]:,.2f}")
    if pa["bear_ob"]:
        st.write(f"**Bearish OB proxy:** ${pa['bear_ob'][0]:,.2f} to ${pa['bear_ob'][1]:,.2f}")

    st.subheader("5-minute chart")
    chart = go.Figure()
    chart.add_trace(go.Candlestick(
        x=pd.to_datetime(d.tail(100).time, unit="s", utc=True),
        open=d.tail(100).open, high=d.tail(100).high,
        low=d.tail(100).low, close=d.tail(100).close, name="BTC"
    ))
    chart.add_trace(go.Scatter(x=pd.to_datetime(d.tail(100).time, unit="s", utc=True),
                               y=d.tail(100).ema9, name="EMA 9", line=dict(width=1.5)))
    chart.add_trace(go.Scatter(x=pd.to_datetime(d.tail(100).time, unit="s", utc=True),
                               y=d.tail(100).vwap, name="VWAP", line=dict(width=1.5)))
    chart.update_layout(height=430, xaxis_rangeslider_visible=False,
                        margin=dict(l=5, r=5, t=20, b=5), legend_orientation="h")
    st.plotly_chart(chart, use_container_width=True)

    st.subheader("Recent signal context")
    hist = d.tail(12)[["time", "open", "high", "low", "close", "volume", "ema9", "vwap"]].copy()
    hist["time"] = pd.to_datetime(hist.time, unit="s", utc=True).dt.strftime("%d %b %H:%M")
    st.dataframe(hist.iloc[::-1], use_container_width=True, hide_index=True)

    st.caption(
        "Important: BOS, liquidity sweeps, FVG and order-block zones are rule-based approximations, "
        "not discretionary institutional order-flow data. Scores are confluence points, not win probabilities. "
        "Backtest and paper-trade before risking money. No automated orders are placed."
    )
except Exception as e:
    st.error(f"Market data or analysis error: {e}")
    st.info("Check internet access, then press Refresh data. Public exchange endpoints may occasionally be unavailable.")
