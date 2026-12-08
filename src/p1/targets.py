"""
Block: buckets and targets.
Run from the repo root, after the panel is built; data paths come from config.yaml (data_dir):
    python src\\p1\\targets.py --density          (step 1: print trade density, choose edges)
    python src\\p1\\targets.py                    (step 2: build targets with default edges)
    python src\\p1\\targets.py --edges 0.5,1.5,3  (or your own edges, in % from the underlying)

Moneyness m = distance from the underlying in %, signed so that positive = out of the money
(calls: strike above spot; puts: strike below spot). Buckets:
    ATM  : |m| <= e1
    OTM1 : e1 < m <= e2
    OTM2 : e2 < m <= e3
In-the-money strikes beyond ATM are left out (thin and not traded by the desk).

Data fixes applied here (from the day logs):
  * NIFTY expiry days with inferred lot 1 (9 days, Sep-Nov 2023): lot taken from the
    previous valid day; flagged lot_fixed so the bhavcopy check can test them
  * BANKNIFTY days with fewer than 20 contracts (Apr 2024 gap) are dropped
  * only days with status ok in <market>_days.csv are used

Outputs:
  targets_<M>.parquet   one row per date x interval x type x bucket:
      lots, y_vol = log(1 + lots), spread_rel (volume-weighted Abdi-Ranaldo, fraction of price),
      n_strikes_traded, plus underlying and calendar fields
  targets_<M>_summary.txt
"""
import os, sys, glob, argparse
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p1.config import DATA

BASE = str(DATA)                     # reads panel/ and writes targets_* in data_dir (config.yaml)
PANEL = os.path.join(BASE, "panel")
BUCKETS = ["ATM", "OTM1", "OTM2"]
N_INT = 75


def load_days(market):
    d = pd.read_csv(os.path.join(PANEL, f"{market}_days.csv"))
    d = d[d["status"] == "ok"].sort_values("date").copy()
    d["lot_fixed"] = False
    bad = d["lot_inferred"] <= 1
    d.loc[bad, "lot_fixed"] = True
    d["lot"] = d["lot_inferred"].where(~bad).ffill()
    d = d[d["n_contracts"] >= 20]
    d["date"] = pd.to_datetime(d["date"])
    return d[["date", "expiry", "days_to_expiry", "lot", "lot_inferred", "lot_fixed"]]


def load_year(market, year, days):
    p = pd.read_parquet(os.path.join(PANEL, f"{market}_5min_{year}.parquet"))
    p["date"] = pd.to_datetime(p["date"])
    p = p.drop(columns=[c for c in ("lot", "expiry", "dte") if c in p.columns])
    p = p.merge(days[["date", "lot", "lot_inferred", "lot_fixed"]], on="date", how="inner")
    # correct lots where the inferred lot was wrong: vol_lots was volume / lot_inferred
    p["vol_lots"] = p["vol_lots"] * p["lot_inferred"] / p["lot"]
    p["m"] = np.where(p["type"] == "CE", p["d_pct"], -p["d_pct"])
    return p


def bucket_of(m, e1, e2, e3):
    return np.select([np.abs(m) <= e1, (m > e1) & (m <= e2), (m > e2) & (m <= e3)], BUCKETS, default="")


def density(market, days):
    bins = np.arange(-3, 6.01, 0.25)
    rows = []
    for f in sorted(glob.glob(os.path.join(PANEL, f"{market}_5min_*.parquet"))):
        y = f.rsplit("_", 1)[-1][:4]
        p = load_year(market, y, days)
        p["mbin"] = pd.cut(p["m"], bins)
        g = p.groupby(["type", "mbin"], observed=True).agg(lots=("vol_lots", "sum"),
                                                          cells=("vol_lots", "size"))
        rows.append(g)
    g = pd.concat(rows).groupby(level=[0, 1], observed=True).sum()
    n_cells = len(days) * N_INT
    g["share_of_lots_%"] = 100 * g["lots"] / g.groupby(level=0)["lots"].transform("sum")
    # cells counts contract-intervals; per bin that is strikes x intervals traded
    g["traded_contract_intervals_per_interval"] = g["cells"] / n_cells
    return g.round(3)


def build(market, days, e1, e2, e3):
    out = []
    for f in sorted(glob.glob(os.path.join(PANEL, f"{market}_5min_*.parquet"))):
        y = f.rsplit("_", 1)[-1][:4]
        p = load_year(market, y, days)
        p["bucket"] = bucket_of(p["m"].to_numpy(), e1, e2, e3)
        p = p[p["bucket"] != ""]
        s = np.sqrt(np.clip(p["ar_sum"] / p["ar_n"].replace(0, np.nan), 0, None))
        p["spread_rel"] = s / p["vwap_tp"]
        p["sw"] = p["spread_rel"] * p["vol_lots"]
        p["w"] = np.where(p["spread_rel"].notna(), p["vol_lots"], 0.0)
        g = p.groupby(["date", "k", "type", "bucket"]).agg(
            lots=("vol_lots", "sum"), n_strikes_traded=("strike", "nunique"),
            sw=("sw", "sum"), w=("w", "sum")).reset_index()
        g["spread_rel"] = g["sw"] / g["w"].replace(0, np.nan)
        g = g.drop(columns=["sw", "w"])

        # full grid so untraded bucket-intervals are explicit zeros
        dts = days[days["date"].dt.year == int(y)]["date"]
        grid = pd.MultiIndex.from_product([dts, range(N_INT), ["CE", "PE"], BUCKETS],
                                          names=["date", "k", "type", "bucket"]).to_frame(index=False)
        g = grid.merge(g, on=["date", "k", "type", "bucket"], how="left")
        g["lots"] = g["lots"].fillna(0.0)
        g["n_strikes_traded"] = g["n_strikes_traded"].fillna(0).astype(int)
        g["y_vol"] = np.log1p(g["lots"])

        u = pd.read_parquet(os.path.join(PANEL, f"{market}_und5_{y}.parquet"))
        u["date"] = pd.to_datetime(u["date"])
        g = g.merge(u[["date", "k", "u_open", "u_close", "u_rv", "s_start"]], on=["date", "k"], how="left")
        out.append(g)
        print(f"  {market} {y}: {len(g):,} rows")
    t = pd.concat(out, ignore_index=True)
    t = t.merge(days[["date", "expiry", "days_to_expiry", "lot", "lot_fixed"]], on="date", how="left")
    t["expiry_day"] = t["days_to_expiry"] == 0
    t["market"] = market
    return t


def summary(t, market, edges):
    lines = [f"{market} targets, edges (%): ATM <= {edges[0]}, OTM1 <= {edges[1]}, OTM2 <= {edges[2]}",
             f"rows {len(t):,}, days {t['date'].nunique()}, "
             f"{t['date'].min().date()} to {t['date'].max().date()}",
             f"days with lot fixed: {t.loc[t['lot_fixed'], 'date'].nunique()}", ""]
    s = t.groupby(["type", "bucket"]).agg(
        traded_share=("lots", lambda x: (x > 0).mean()),
        mean_lots=("lots", "mean"), median_lots=("lots", "median"),
        spread_coverage=("spread_rel", lambda x: x.notna().mean()),
        median_spread_bps=("spread_rel", lambda x: 1e4 * x.median()))
    lines.append("By type and bucket (traded_share = share of intervals with any trade):")
    lines.append(s.round(3).to_string())
    lines.append("")
    e = t.groupby(["expiry_day", "bucket"])["lots"].apply(lambda x: (x > 0).mean()).unstack()
    lines.append("Traded share, expiry day vs other days:")
    lines.append(e.round(3).to_string())
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(BASE, f"targets_{market}_summary.txt"), "w", encoding="utf-8") as f:
        f.write(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", choices=["NIFTY", "BANKNIFTY", "both"], default="both")
    ap.add_argument("--edges", default="0.5,1.5,3.0")
    ap.add_argument("--density", action="store_true")
    a = ap.parse_args()
    edges = [float(x) for x in a.edges.split(",")]
    markets = ["NIFTY", "BANKNIFTY"] if a.market == "both" else [a.market]
    for market in markets:
        days = load_days(market)
        print(f"\n{market}: {len(days)} usable days, {int(days['lot_fixed'].sum())} with lot fixed")
        if a.density:
            g = density(market, days)
            txt = g.to_string()
            print(txt)
            with open(os.path.join(BASE, f"density_{market}.txt"), "w", encoding="utf-8") as f:
                f.write(txt)
        else:
            t = build(market, days, *edges)
            t.to_parquet(os.path.join(BASE, f"targets_{market}.parquet"), index=False)
            summary(t, market, edges)


if __name__ == "__main__":
    main()
