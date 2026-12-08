"""
Feature table for one market and one horizon h.

Timing: a forecast for interval j at horizon h is made at the start of interval j-h+1,
so the last fully observed interval is c = j-h (previous rows of the same series).
Every feature below uses data at or before c, or calendar facts known in advance.
tests/test_leakage.py checks this by scrambling everything after c.
"""
import numpy as np
import pandas as pd

KEYS = ["type", "bucket"]
FLOW_FEATURES = ["sf_c", "sf_m6", "doi_c", "doi_avail"]


def _tod(raw, col, lookback):
    """Mean of col at the same interval k over the previous `lookback` days of the same kind
    (expiry or not), per series. Strictly earlier days only."""
    out = []
    for (typ, bkt, ex), g in raw.groupby(KEYS + ["expiry_day"]):
        piv = g.pivot(index="date", columns="k", values=col).sort_index()
        r = piv.rolling(lookback, min_periods=5).mean().shift(1)
        s = r.stack(future_stack=True).rename(f"tod_{col}").reset_index()
        s["type"], s["bucket"] = typ, bkt
        out.append(s)
    return pd.concat(out, ignore_index=True)


def raw_table(targets, flow=None, vix=None, events=None):
    r = targets.copy()
    if flow is not None:
        r = r.merge(flow, on=["date", "k", "type", "bucket"], how="left")
    else:
        r[["sf", "doi", "iv"]] = np.nan
    if vix is not None:
        r = r.merge(vix, on=["date", "k"], how="left")
    else:
        r["vix"] = np.nan
    r["event_day"] = r["date"].isin(events) if events else False
    r = r.sort_values(KEYS + ["date", "k"]).reset_index(drop=True)
    r["vix"] = r.groupby(KEYS)["vix"].ffill()
    return r


def build(raw, h, tod_lookback=20):
    r = raw
    g = r.groupby(KEYS, sort=False)
    f = pd.DataFrame(index=r.index)

    # identity and target
    for c in ["date", "k", "type", "bucket", "y_vol", "spread_rel", "days_to_expiry", "expiry_day",
              "event_day", "market"]:
        f[c] = r[c]
    f["h"] = h
    f["dow"] = r["date"].dt.dayofweek
    f["type_c"] = (r["type"] == "PE").astype(int)
    f["bucket_c"] = r["bucket"].map({"ATM": 0, "OTM1": 1, "OTM2": 2})

    # recent liquidity at c = j - h
    f["yv_l1"] = g["y_vol"].shift(h)
    f["yv_l2"] = g["y_vol"].shift(h + 1)
    f["yv_l3"] = g["y_vol"].shift(h + 2)
    f["yv_m6"] = g["y_vol"].transform(lambda s: s.rolling(6, min_periods=1).mean().shift(h))
    sp_ff = g["spread_rel"].ffill()
    f["sp_l1"] = sp_ff.groupby([r["type"], r["bucket"]]).shift(h)
    f["sp_m6"] = g["spread_rel"].transform(lambda s: s.rolling(6, min_periods=1).mean().shift(h))
    f["nstr_l1"] = g["n_strikes_traded"].shift(h)
    today_mean = r.groupby(KEYS + ["date"])["y_vol"].transform(lambda s: s.expanding().mean())
    f["yv_today"] = today_mean.groupby([r["type"], r["bucket"]]).shift(h)

    # HAR daily components, relative to the day of c
    date_c = g["date"].shift(h)
    dm = r.groupby(KEYS + ["date"])[["y_vol", "spread_rel"]].mean().reset_index()
    dm = dm.sort_values(KEYS + ["date"])
    gd = dm.groupby(KEYS)
    dm["yv_d1"] = gd["y_vol"].shift(1)
    dm["yv_w5"] = gd["y_vol"].transform(lambda s: s.rolling(5, min_periods=1).mean().shift(1))
    dm["sp_d1"] = gd["spread_rel"].shift(1)
    dm["sp_w5"] = gd["spread_rel"].transform(lambda s: s.rolling(5, min_periods=1).mean().shift(1))
    # if c is in the same day as the target, "previous day" = day before; if c is the
    # previous day, its own full day is also known: use the day of c's previous day (conservative)
    look = pd.DataFrame({"type": r["type"], "bucket": r["bucket"], "date": date_c})
    look = look.merge(dm[KEYS + ["date", "yv_d1", "yv_w5", "sp_d1", "sp_w5"]], on=KEYS + ["date"], how="left")
    for c in ["yv_d1", "yv_w5", "sp_d1", "sp_w5"]:
        f[c] = look[c].values

    # time-of-day curves for the target interval (previous days only)
    for col in ["y_vol", "spread_rel"]:
        tod = _tod(r, col, tod_lookback)
        m = r[KEYS + ["date", "k"]].merge(tod, on=KEYS + ["date", "k"], how="left")
        f[f"tod_{col}"] = m[f"tod_{col}"].values

    # underlying and VIX at c
    ret = np.log(r["u_close"]).groupby([r["type"], r["bucket"]]).diff()
    f["u_ret_c"] = ret.groupby([r["type"], r["bucket"]]).shift(h)
    f["u_rv_c"] = g["u_rv"].shift(h)
    f["u_rv_m6"] = g["u_rv"].transform(lambda s: s.rolling(6, min_periods=1).sum().shift(h))
    day_open = r.groupby(KEYS + ["date"])["u_open"].transform("first")
    u_from_open = np.log(r["u_close"] / day_open)
    f["u_from_open_c"] = u_from_open.groupby([r["type"], r["bucket"]]).shift(h)
    f["vix_c"] = g["vix"].shift(h)

    # order flow, OI and IV at c (vendor IV is an estimate: feature only)
    f["sf_c"] = g["sf"].shift(h)
    f["sf_m6"] = g["sf"].transform(lambda s: s.rolling(6, min_periods=1).mean().shift(h))
    f["doi_c"] = g["doi"].shift(h)
    f["doi_avail"] = f["doi_c"].notna().astype(int)
    f["iv_c"] = g["iv"].transform(lambda s: s.ffill().shift(h))
    f["iv_missing"] = f["iv_c"].isna().astype(int)
    return f


FEATURES = ["k", "h", "dow", "type_c", "bucket_c", "days_to_expiry", "expiry_day", "event_day",
            "yv_l1", "yv_l2", "yv_l3", "yv_m6", "sp_l1", "sp_m6", "nstr_l1", "yv_today",
            "yv_d1", "yv_w5", "sp_d1", "sp_w5", "tod_y_vol", "tod_spread_rel",
            "u_ret_c", "u_rv_c", "u_rv_m6", "u_from_open_c", "vix_c",
            "sf_c", "sf_m6", "doi_c", "doi_avail", "iv_c", "iv_missing"]
