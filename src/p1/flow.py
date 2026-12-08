"""
Bucket-level order-flow inputs from the 5-minute contract panel:
  sf    signed-volume fraction, bulk volume classification (Easley, Lopez de Prado, O'Hara 2012):
        each contract-interval's volume is split by Phi(z), z = log(close/open) / sigma,
        sigma = std of interval log returns in the same type and bucket on the PREVIOUS day.
        sf = sum(vol * (2 Phi(z) - 1)) / sum(vol), in [-1, 1].
  doi   change in open interest summed over the bucket's contracts (where OI exists)
  iv    volume-weighted IV of the bucket (vendor estimate), with availability flags
Output: <data_dir>/flow_<MARKET>.parquet, one row per date x k x type x bucket.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm
from .config import DATA
from .io import bucket_of, panel5_years, load_days


def build_flow(market):
    days = load_days(market)
    parts = []
    for f in panel5_years(market):
        p = pd.read_parquet(f, columns=["date", "type", "strike", "k", "vol_lots", "open", "close",
                                        "oi", "iv", "d_pct"])
        p["date"] = pd.to_datetime(p["date"])
        p = p.merge(days, on="date", how="inner")
        p["vol"] = p["vol_lots"] * p["lot_inferred"] / p["lot"]
        m = np.where(p["type"] == "CE", p["d_pct"], -p["d_pct"])
        p["bucket"] = bucket_of(m)
        p = p[p["bucket"] != ""]
        p["r"] = np.log(p["close"] / p["open"]).replace([np.inf, -np.inf], np.nan)
        p = p.sort_values(["type", "strike", "date", "k"])
        p["doi"] = p.groupby(["type", "strike", "date"])["oi"].diff()
        parts.append(p[["date", "k", "type", "bucket", "vol", "r", "doi", "oi", "iv"]])
    p = pd.concat(parts, ignore_index=True)

    # sigma from the previous trading day, per type and bucket
    sd = p.groupby(["type", "bucket", "date"])["r"].std().rename("sig").reset_index()
    sd = sd.sort_values(["type", "bucket", "date"])
    sd["sig_prev"] = sd.groupby(["type", "bucket"])["sig"].shift(1)
    p = p.merge(sd[["type", "bucket", "date", "sig_prev"]], on=["type", "bucket", "date"], how="left")
    z = p["r"] / p["sig_prev"]
    p["sv"] = p["vol"] * (2 * norm.cdf(z.fillna(0.0)) - 1)
    p.loc[p["sig_prev"].isna() | (p["sig_prev"] == 0), "sv"] = np.nan
    p["ivw"] = p["iv"] * p["vol"]
    p["ivv"] = np.where(p["iv"].notna(), p["vol"], 0.0)

    g = p.groupby(["date", "k", "type", "bucket"]).agg(
        vol=("vol", "sum"), sv=("sv", "sum"), sv_n=("sv", "count"),
        doi=("doi", "sum"), doi_n=("doi", "count"),
        ivw=("ivw", "sum"), ivv=("ivv", "sum")).reset_index()
    g["sf"] = np.where(g["sv_n"] > 0, g["sv"] / g["vol"].replace(0, np.nan), np.nan)
    g["doi"] = np.where(g["doi_n"] > 0, g["doi"], np.nan)
    g["iv"] = g["ivw"] / g["ivv"].replace(0, np.nan)
    g = g[["date", "k", "type", "bucket", "sf", "doi", "iv"]]
    g.to_parquet(DATA / f"flow_{market}.parquet", index=False)
    return g
