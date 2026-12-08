"""
Parent orders and the per-day inputs the engine needs.

Contract (fixed at the decision time, start of interval k0, using the underlying's last
close before it): ATM = listed strike nearest the underlying; OTM1 = strike nearest the
OTM1 bucket centre (+1% for calls, -1% for puts). Calls and puts both.
Size = pct x the 20-day average traded lots of the same kind of contract (same k0,
horizon, kind and type) on previous days; whole lots, at least 1.
"""
import numpy as np
import pandas as pd
from ..config import CFG

N_INT = CFG["intervals_per_day"]
N_MIN = N_INT * 5
OTM1_CENTRE = (CFG["buckets"]["ATM"] + CFG["buckets"]["OTM1"]) / 2   # 1.0 %


def starts():
    e = CFG["execution"]
    step = e["start_every_min"] // 5
    out = []
    for hm in e["horizons_min"]:
        n = hm // 5
        out += [(k0, n) for k0 in range(0, N_INT - n + 1, step)]
    return out


def pick_strike(strikes, s, kind, typ):
    if kind == "ATM":
        goal = s
    else:
        goal = s * (1 + OTM1_CENTRE / 100) if typ == "CE" else s * (1 - OTM1_CENTRE / 100)
    return strikes[np.argmin(np.abs(strikes - goal))]


def day_bars(mins, strike, typ, day0):
    """Arrays over the day's 375 minutes for one contract."""
    g = mins[(mins["strike"] == strike) & (mins["type"] == typ)]
    t = ((g["timestamp"] - day0).dt.total_seconds() // 60).astype(int).to_numpy()
    ok = (t >= 0) & (t < N_MIN)
    t = t[ok]
    vol = np.zeros(N_MIN); tp = np.full(N_MIN, np.nan)
    hi = np.full(N_MIN, np.nan); lo = np.full(N_MIN, np.nan); cl = np.full(N_MIN, np.nan)
    vol[t] = g["vol"].to_numpy()[ok]
    tp[t] = g["tp"].to_numpy()[ok]
    hi[t] = g["high"].to_numpy()[ok]
    lo[t] = g["low"].to_numpy()[ok]
    cl[t] = g["close"].to_numpy()[ok]
    return {"vol": vol, "tp": tp, "high": hi, "low": lo, "close": cl}


def contract_specs(mins, und5, date):
    """For one day: every (k0, n, kind, type) -> chosen strike, with realised horizon volume,
    VWAP and arrival price of that contract."""
    day0 = pd.Timestamp(date) + pd.Timedelta(hours=9, minutes=15)
    s_start = und5.set_index("k")["s_start"].reindex(range(N_INT)).ffill().bfill().to_numpy()
    out, cache = [], {}
    for typ in ("CE", "PE"):
        strikes = np.sort(mins.loc[mins["type"] == typ, "strike"].unique())
        if not len(strikes):
            continue
        for k0, n in starts():
            for kind in CFG["execution"]["contracts"]:
                K = pick_strike(strikes, s_start[k0], kind, typ)
                if (K, typ) not in cache:
                    cache[(K, typ)] = day_bars(mins, K, typ, day0)
                b = cache[(K, typ)]
                a, z = k0 * 5, (k0 + n) * 5
                v = b["vol"][a:z]
                vw = np.nansum(b["tp"][a:z] * v) / v.sum() if v.sum() > 0 else np.nan
                before = np.nonzero(b["vol"][:a] > 0)[0]
                arrival = b["close"][before[-1]] if len(before) else np.nan
                out.append({"date": pd.Timestamp(date), "k0": k0, "n": n, "kind": kind, "type": typ,
                            "strike": K, "hvol": v.sum(), "vwap": vw, "arrival": arrival})
    return out, cache
