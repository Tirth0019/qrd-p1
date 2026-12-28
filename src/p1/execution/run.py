"""Run the execution test for one market over a set of days."""
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from ..config import CFG, DATA, OUT
from ..io import load_days
from .orders import contract_specs, N_INT

from .fills import simulate
from .schedules import SCHEDULES
from .costs import load_costs, rates_on, cost_per_lot

HS = [1, 3, 6]


def _forecast_ctx(market, fdir=None):
    """tod and forecast lots per (date, k, type, bucket) from walk-forward outputs."""
    d = fdir or (OUT / "forecasts")
    base = pd.read_parquet(d / f"{market}_y_vol_h1_base.parquet", columns=["date", "k", "type", "bucket", "tod"])
    ctx = base.rename(columns={"tod": "tod"})
    for h in HS:
        f = pd.read_parquet(d / f"{market}_y_vol_h{h}_lgbm.parquet", columns=["date", "k", "type", "bucket", "lgbm"])
        ctx = ctx.merge(f.rename(columns={"lgbm": f"fc{h}"}), on=["date", "k", "type", "bucket"], how="left")
        hb = pd.read_parquet(d / f"{market}_y_vol_h{h}_base.parquet", columns=["date", "k", "type", "bucket", "har"])
        ctx = ctx.merge(hb.rename(columns={"har": f"fch{h}"}), on=["date", "k", "type", "bucket"], how="left")
    for c in ["tod"] + [f"fc{h}" for h in HS] + [f"fch{h}" for h in HS]:
        ctx[c] = np.expm1(ctx[c].clip(lower=0))
    ctx["date"] = pd.to_datetime(ctx["date"])
    # realised bar-based spread estimate of the bucket (observed data, for the half-spread sensitivity)
    sp = pd.read_parquet(DATA / f"targets_{market}.parquet", columns=["date", "k", "type", "bucket", "spread_rel"])
    sp["date"] = pd.to_datetime(sp["date"])
    return ctx.merge(sp.rename(columns={"spread_rel": "sp"}), on=["date", "k", "type", "bucket"], how="left")


def _arr(df, col):
    a = np.full(N_INT, np.nan)
    a[df["k"].to_numpy()] = df[col].to_numpy()
    return a


def _day_job(args):
    date, specs, cache, fctx, sizes, lot, cap, cost_row, schedules = args
    rows = []
    for sp in specs:
        if not np.isfinite(sp["vwap"]) or sp["hvol"] <= 0:
            continue
        bars = cache[(sp["strike"], sp["type"])]
        bucket = "ATM" if sp["kind"] == "ATM" else "OTM1"
        fc = fctx.get((sp["type"], bucket))
        if fc is None:
            continue
        real = bars["vol"].reshape(N_INT, 5).sum(1)
        ctx = {"tod": fc["tod"], "fc": {h: fc[f"fc{h}"] for h in HS},
               "fc_har": {h: fc[f"fch{h}"] for h in HS}, "real": real}
        sp_h = fc["sp"][sp["k0"]:sp["k0"] + sp["n"]]
        sp_h = np.where(np.isfinite(sp_h), sp_h, np.nanmean(sp_h) if np.isfinite(sp_h).any() else np.nan)
        for pct, base_vol in sizes.get((sp["k0"], sp["n"], sp["kind"], sp["type"]), {}).items():
            Q = max(1, int(round(pct / 100 * base_vol)))
            for sch in schedules:
                r = simulate(bars, sp["k0"], sp["n"], Q, sch, ctx, cap)
                hs_bps = float((r["per_int"] * 0.5 * sp_h).sum() / Q * 1e4)
                for side, sign in (("buy", 1), ("sell", -1)):
                    px_cross = r["cross_" + side]
                    value = r["value"] + r["cross"] * px_cross
                    P = value / Q
                    slip = sign * (P - sp["vwap"]) / sp["vwap"] * 1e4
                    isb = sign * (P - sp["arrival"]) / sp["arrival"] * 1e4 if np.isfinite(sp["arrival"]) else np.nan
                    c_lot = cost_per_lot(cost_row, P, lot, side)
                    cost_bps = c_lot / (P * lot) * 1e4 if P > 0 else np.nan
                    rows.append({"date": date, "k0": sp["k0"], "n": sp["n"], "kind": sp["kind"],
                                 "type": sp["type"], "strike": sp["strike"], "size_pct": pct, "Q": Q,
                                 "schedule": sch, "side": side, "avg_price": P, "vwap": sp["vwap"],
                                 "arrival": sp["arrival"], "lot": lot,
                                 "slip_bps": slip, "slip_rs_lot": sign * (P - sp["vwap"]) * lot,
                                 "is_bps": isb, "cost_bps": cost_bps, "net_bps": slip + cost_bps,
                                 "cross_share": r["cross"] / Q, "fallback": r["fallback"],
                                 "hs_bps": hs_bps, "net_hs_bps": slip + cost_bps + hs_bps})
    return rows


def run_market(market, months, cap, workers=4, fdir=None, sizing="mean", schedules=None):
    schedules = schedules or SCHEDULES
    e = CFG["execution"]
    days = load_days(market).set_index("date")
    fctx_all = _forecast_ctx(market, fdir)
    fctx_all = fctx_all[fctx_all["date"].dt.to_period("M").astype(str).isin(months)]
    costs = load_costs()
    test_days = sorted(fctx_all["date"].unique())
    if not test_days:
        return pd.DataFrame()

    # pass 1: realised horizon volume of each contract kind on every day (for sizing)
    years = sorted({d.year for d in test_days} | {test_days[0].year - 1})
    hv, day_inputs = [], {}
    test_set = set(test_days)
    for y in years:
        p = DATA / "panel" / f"{market}_min_{y}.parquet"
        u = DATA / "panel" / f"{market}_und5_{y}.parquet"
        if not p.exists():
            continue
        mins = pd.read_parquet(p, columns=["date", "timestamp", "type", "strike", "high", "low", "close", "tp", "vol_lots", "lot"])
        und = pd.read_parquet(u, columns=["date", "k", "s_start"])
        mins["date"] = pd.to_datetime(mins["date"]); und["date"] = pd.to_datetime(und["date"])
        for date, g in mins.groupby("date"):
            if date not in days.index:
                continue
            lot = days.at[date, "lot"]
            g = g.assign(vol=g["vol_lots"] * g["lot"] / lot)    # correct the 9 lot-1 days
            ug = und[und["date"] == date]
            specs, cache = contract_specs(g, ug, date)
            hv += specs
            if date in test_set:
                day_inputs[date] = (specs, cache, lot)     # keep only the chosen contracts' arrays
        del mins
    hv = pd.DataFrame(hv).sort_values("date")
    keyc = ["k0", "n", "kind", "type"]
    roll = (lambda s: s.rolling(20, min_periods=10).median().shift(1)) if sizing == "median" else \
           (lambda s: s.rolling(20, min_periods=10).mean().shift(1))
    hv["avg20"] = hv.groupby(keyc)["hvol"].transform(roll)

    # pass 2: simulate
    jobs = []
    fgroups = {d: g for d, g in fctx_all.groupby("date")}
    for date in test_days:
        if date not in day_inputs:
            continue
        specs, cache, lot = day_inputs[date]
        fd = fgroups[date]
        fctx = {(t, b): {c: _arr(gb, c) for c in ["tod", "sp"] + [f"fc{h}" for h in HS] + [f"fch{h}" for h in HS]}
                for (t, b), gb in fd.groupby(["type", "bucket"])}
        hd = hv[hv["date"] == date]
        sizes = {}
        for _, r in hd.iterrows():
            if np.isfinite(r["avg20"]):
                sizes[(r["k0"], r["n"], r["kind"], r["type"])] = {p: r["avg20"] for p in e["sizes_pct_of_past_volume"]}
        jobs.append((date, specs, cache, fctx, sizes, lot, cap, rates_on(costs, date), schedules))
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(_day_job, jobs, chunksize=4), 1):
            rows += r
            if i % 100 == 0:
                print(f"  {market}: {i}/{len(jobs)} days")
    o = pd.DataFrame(rows)
    o["market"] = market
    return o
