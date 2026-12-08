"""
Validate the vendor one-minute data against NSE's daily F&O bhavcopy.

Sample: 41 trading days drawn at random (seed 11), stratified by year and market, plus the
9 NIFTY lot_fixed days (Sep-Nov 2023). For every nearest-expiry option contract in the
panel on those days, compare:
  * daily traded lots: sum of one-minute lots vs bhavcopy contracts traded  (pass if within 1%)
  * closing price: last one-minute close vs bhavcopy close                  (pass if within 0.5%)
    The bhavcopy close is NSE's official closing price, not the last trade, so it is reported
    for reference only; the like-for-like test is against LastPric, available in the UDiFF
    format (from Jul 2024) only.
Pass rates are reported by market, year and lot_fixed.

Bhavcopy files: the script tries to download them into <data_dir>/bhavcopy/. If NSE blocks the
download, save the files there by hand (NSE website > All Reports > Derivatives > F&O Bhavcopy)
under their original names; the script reads whatever is in that folder.
  old format (to early Jul 2024):  fo{DD}{MON}{YYYY}bhav.csv(.zip)
  UDiFF format (from Jul 2024):    BhavCopy_NSE_FO_0_0_0_{YYYYMMDD}_F_0000.csv(.zip)

    python scripts/11_bhavcopy_check.py            (download + check)
    python scripts/11_bhavcopy_check.py --no-download
Writes outputs/tables/bhavcopy_check.csv, bhavcopy_summary.csv/.md
"""
import sys, io, zipfile, time, argparse, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p1.config import CFG, DATA, OUT

BH = DATA / "bhavcopy"
BH.mkdir(exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0", "Accept": "*/*", "Referer": "https://www.nseindia.com/"}


def names(d):
    d = pd.Timestamp(d)
    mon = d.strftime("%b").upper()
    old = f"fo{d:%d}{mon}{d:%Y}bhav.csv"
    new = f"BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv"
    urls = [f"https://nsearchives.nseindia.com/content/historical/DERIVATIVES/{d:%Y}/{mon}/{old}.zip",
            f"https://nsearchives.nseindia.com/content/fo/{new}.zip"]
    return [old, new], urls


def find_local(d):
    for n in names(d)[0]:
        for cand in (BH / n, BH / (n + ".zip")):
            if cand.exists():
                return cand
    return None


def download(d):
    if find_local(d):
        return True
    for url in names(d)[1]:
        try:
            req = urllib.request.Request(url, headers=UA)
            data = urllib.request.urlopen(req, timeout=20).read()
            (BH / url.rsplit("/", 1)[-1]).write_bytes(data)
            return True
        except Exception:
            continue
    return False


def read_bhav(p):
    if p.suffix == ".zip":
        with zipfile.ZipFile(p) as z:
            df = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])))
    else:
        df = pd.read_csv(p)
    df.columns = [c.strip() for c in df.columns]
    if "SYMBOL" in df.columns:                                   # old format
        df = df[df["INSTRUMENT"].str.strip() == "OPTIDX"]
        out = pd.DataFrame({"symbol": df["SYMBOL"].str.strip(),
                            "expiry": pd.to_datetime(df["EXPIRY_DT"], format="%d-%b-%Y"),
                            "strike": df["STRIKE_PR"].astype(float),
                            "type": df["OPTION_TYP"].str.strip(),
                            "close": df["CLOSE"].astype(float),
                            "last": np.nan,
                            "contracts": df["CONTRACTS"].astype(float),
                            "qty": np.nan})
    else:                                                        # UDiFF
        df = df[df["FinInstrmTp"].str.strip() == "IDO"]
        lot = df["NewBrdLotQty"].astype(float) if "NewBrdLotQty" in df else np.nan
        vol = df["TtlTradgVol"].astype(float)
        out = pd.DataFrame({"symbol": df["TckrSymb"].str.strip(),
                            "expiry": pd.to_datetime(df["XpryDt"]),
                            "strike": df["StrkPric"].astype(float),
                            "type": df["OptnTp"].str.strip(),
                            "close": df["ClsPric"].astype(float),
                            "last": df["LastPric"].astype(float) if "LastPric" in df else np.nan,
                            "contracts": np.nan, "qty": vol, "lot": lot})
    return out


def sample_days():
    rng = np.random.default_rng(11)
    picks = []
    for m in CFG["markets"]:
        d = pd.read_csv(DATA / "panel" / f"{m}_days.csv")
        d = d[d["status"] == "ok"]
        d["year"] = d["date"].str[:4]
        per_year = max(1, round(41 / 2 / d["year"].nunique()))
        for y, g in d.groupby("year"):
            picks += [(m, x) for x in rng.choice(g["date"], size=min(per_year, len(g)), replace=False)]
        if m == "NIFTY":
            fixed = d[d["lot_inferred"] <= 1]["date"]
            picks += [(m, x) for x in fixed]
    return sorted(set(picks))


def panel_daily(m, date, lot_true):
    y = date[:4]
    mins = pd.read_parquet(DATA / "panel" / f"{m}_min_{y}.parquet",
                           columns=["date", "timestamp", "type", "strike", "expiry", "close", "vol_lots", "lot"],
                           filters=[("date", "==", pd.Timestamp(date))])
    if mins.empty:
        return mins
    mins["lots"] = mins["vol_lots"] * mins["lot"] / lot_true
    mins = mins.sort_values("timestamp")
    return mins.groupby(["expiry", "strike", "type"]).agg(p_lots=("lots", "sum"),
                                                         p_close=("close", "last")).reset_index()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-download", action="store_true")
    a = ap.parse_args()
    days = sample_days()
    print(f"{len(days)} market-days sampled")
    if not a.no_download:
        miss = []
        for d in sorted({d for _, d in days}):
            if not download(d):
                miss.append(d)
            time.sleep(0.5)
        if miss:
            print(f"Could not download {len(miss)} days; save them by hand into {BH}:\n  " + ", ".join(miss))
    rows = []
    for m, date in days:
        p = find_local(date)
        if p is None:
            continue
        dl = pd.read_csv(DATA / "panel" / f"{m}_days.csv")
        r = dl[dl["date"] == date].iloc[0]
        lot_inf = r["lot_inferred"]
        lot_true = lot_inf if lot_inf > 1 else dl[(dl["date"] < date) & (dl["lot_inferred"] > 1)]["lot_inferred"].iloc[-1]
        pdly = panel_daily(m, date, lot_true)
        if pdly.empty:
            continue
        b = read_bhav(p)
        b = b[b["symbol"] == m]
        pdly["expiry"] = pd.to_datetime(pdly["expiry"])
        j = pdly.merge(b, on=["expiry", "strike", "type"], how="left")
        if j["contracts"].isna().all():                      # UDiFF: volume may be units or lots
            as_lots = j["qty"] / lot_true
            j["contracts"] = np.where((as_lots - j["p_lots"]).abs().median() <
                                      (j["qty"] - j["p_lots"]).abs().median(), as_lots, j["qty"])
        j["market"], j["date"], j["lot_fixed"] = m, date, lot_inf <= 1
        j["vol_ok"] = (j["p_lots"] - j["contracts"]).abs() <= 0.01 * j["contracts"].clip(lower=1)
        j["close_ok"] = (j["p_close"] - j["close"]).abs() <= 0.005 * j["close"].clip(lower=0.05)
        j["ltp_ok"] = np.where(j["last"].notna(),
                               (j["p_close"] - j["last"]).abs() <= 0.005 * j["last"].clip(lower=0.05), np.nan)
        j["found"] = j["close"].notna()
        rows.append(j)
    if not rows:
        sys.exit(f"No bhavcopy files found in {BH}.")
    c = pd.concat(rows, ignore_index=True)
    c.to_csv(OUT / "tables" / "bhavcopy_check.csv", index=False)
    c["year"] = c["date"].str[:4]
    f = c[c["found"]]
    s = f.groupby(["market", "year", "lot_fixed"]).agg(
        days=("date", "nunique"), contracts=("strike", "size"),
        vol_match=("vol_ok", "mean"), close_match_official=("close_ok", "mean"),
        ltp_match=("ltp_ok", "mean"), median_vol_gap_pct=("p_lots", lambda x: np.nan)).reset_index()
    gap = (f["p_lots"] / f["contracts"].replace(0, np.nan) - 1) * 100
    s["median_vol_gap_pct"] = f.assign(g=gap).groupby(["market", "year", "lot_fixed"])["g"].median().values
    tot = f.groupby("market").agg(days=("date", "nunique"), contracts=("strike", "size"),
                                  vol_match=("vol_ok", "mean"), close_match_official=("close_ok", "mean"),
                                  ltp_match=("ltp_ok", "mean"), ltp_days=("last", lambda x: f.loc[x.dropna().index, "date"].nunique())).reset_index()
    s.to_csv(OUT / "tables" / "bhavcopy_summary.csv", index=False)
    (OUT / "tables" / "bhavcopy_summary.md").write_text(
        tot.round(4).to_markdown(index=False) + "\n\n" + s.round(4).to_markdown(index=False), encoding="utf-8")
    print(f"Contracts not found in bhavcopy: {(~c['found']).mean():.1%}")
    print(tot.round(4).to_string(index=False)); print(); print(s.round(4).to_string(index=False))
