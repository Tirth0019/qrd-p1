"""
P1 loader: builds the minute and 5-minute panels for NIFTY and BANKNIFTY options.

Run inside C:\\Users\\user\\Quant_data:
    python build_panel.py --limit-days 10        (quick test, about a minute)
    python build_panel.py                        (full run, both markets)
    python build_panel.py --market NIFTY         (one market)
Options: --start 2021-01-01 --end 2026-07-31 --workers 6

Needs: pip install pandas pyarrow numpy

What it does, per trading day and market:
  * keeps only the nearest-expiry options (NIFTY weekly; BANKNIFTY weekly until
    13 Nov 2024, monthly after) and the underlying file (NIFTY-I / spot.parquet)
  * keeps the regular session, 09:15 to 15:29 bar times
  * infers the lot size from the data: the GCD of all bar volumes that day.
    Check these against the circulars (panel/<market>_days.csv)
  * converts volume from units to lots
  * moneyness: d_pct = (strike / underlying at interval start - 1) * 100,
    using the last underlying close BEFORE the interval starts (no look-ahead)
  * per minute: Abdi-Ranaldo spread term 4*(c_t - mid_t)*(c_t - mid_{t+1})
    for consecutive traded minutes of the same contract
  * aggregates to 75 five-minute intervals per day

Outputs, in .\\panel\\ :
  <M>_min_<year>.parquet    minute bars, nearest expiry, traded minutes only
  <M>_5min_<year>.parquet   contract x interval panel
  <M>_und5_<year>.parquet   underlying per interval: open, close, realised variance
  <M>_days.csv              one row per day: expiry, inferred lot, counts, status
Missing minutes are not stored: a missing minute means zero volume.
"""
import os, re, sys, argparse, datetime as dt
from functools import reduce
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
SOURCES = {
    "NIFTY": {"root": os.path.join(BASE, "atlas_1min_unity"), "und": "NIFTY-I_NFO.parquet"},
    "BANKNIFTY": {"root": os.path.join(BASE, "Option data BNF"), "und": "spot.parquet"},
}
OUT = os.path.join(BASE, "panel")
OPT_RE = re.compile(r"^(BANKNIFTY|NIFTY)(\d{2}[A-Z]{3}\d{2})(\d+(?:\.\d+)?)(CE|PE)_NFO\.parquet$")
SESSION_START = dt.time(9, 15)
SESSION_END = dt.time(15, 29)
N_INT = 75
KEEP = ["timestamp", "open", "high", "low", "close", "volume", "oi", "iv", "delta"]


def list_days(root, start, end):
    days = []
    if not os.path.isdir(root):
        return days
    for y in sorted(os.listdir(root)):
        if not y.startswith("year="):
            continue
        for m in sorted(os.listdir(os.path.join(root, y))):
            if not m.startswith("month="):
                continue
            for d in sorted(os.listdir(os.path.join(root, y, m))):
                if not d.startswith("day="):
                    continue
                date = dt.date(int(y[5:]), int(m[6:]), int(d[4:]))
                if start <= date <= end:
                    days.append((date, os.path.join(root, y, m, d)))
    return days


def session_filter(df):
    t = df["timestamp"].dt.time
    return df[(t >= SESSION_START) & (t <= SESSION_END)]


def process_day(market, date, folder, und_name):
    info = {"market": market, "date": date.isoformat(), "status": "ok"}
    try:
        files = os.listdir(folder)
        opts = []
        for f in files:
            m = OPT_RE.match(f)
            if m and m.group(1) == market:
                exp = dt.datetime.strptime(m.group(2), "%d%b%y").date()
                opts.append((f, exp, float(m.group(3)), m.group(4)))
        exps = sorted({e for _, e, _, _ in opts if e >= date})
        if not exps:
            info["status"] = "no_live_expiry"; return info, None
        expiry = exps[0]
        info["expiry"] = expiry.isoformat()
        info["days_to_expiry"] = (expiry - date).days

        upath = os.path.join(folder, und_name)
        if not os.path.exists(upath):
            info["status"] = "no_underlying"; return info, None
        und = pd.read_parquet(upath, columns=["timestamp", "open", "high", "low", "close"])
        und["timestamp"] = pd.to_datetime(und["timestamp"])
        und = session_filter(und).sort_values("timestamp")
        info["und_bars"] = len(und)
        if len(und) < 300:                       # short or special session
            info["status"] = "short_session"; return info, None

        frames = []
        for f, exp, k, typ in opts:
            if exp != expiry:
                continue
            df = pd.read_parquet(os.path.join(folder, f))
            df = df[[c for c in KEEP if c in df.columns]].copy()
            df["strike"] = k
            df["type"] = typ
            frames.append(df)
        if not frames:
            info["status"] = "no_options"; return info, None
        mn = pd.concat(frames, ignore_index=True)
        mn["timestamp"] = pd.to_datetime(mn["timestamp"])
        mn = session_filter(mn)
        mn = mn[mn["volume"].fillna(0) > 0]
        info["n_contracts"] = mn[["strike", "type"]].drop_duplicates().shape[0]
        if mn.empty:
            info["status"] = "no_trades"; return info, None

        # lot size from the data
        vols = mn["volume"].round().astype(np.int64).to_numpy()
        lot = int(reduce(np.gcd, vols)) if len(vols) else 0
        info["lot_inferred"] = lot
        info["lot_check_share_1lot"] = float((vols == lot).mean()) if lot else 0.0
        if lot <= 0:
            info["status"] = "bad_lot"; return info, None
        mn["vol_lots"] = mn["volume"] / lot

        # interval index
        day0 = pd.Timestamp.combine(date, SESSION_START)
        mins = ((mn["timestamp"] - day0).dt.total_seconds() // 60).astype(int)
        mn["k"] = (mins // 5).astype(int)
        mn = mn[(mn["k"] >= 0) & (mn["k"] < N_INT)]

        # underlying at interval start (last close before the interval; k=0 uses the 09:15 open)
        u = und.set_index("timestamp")
        grid = pd.date_range(day0, periods=N_INT * 5, freq="1min")
        uc = u["close"].reindex(grid).ffill()
        s_start = np.empty(N_INT)
        s_start[0] = u["open"].iloc[0]
        for k in range(1, N_INT):
            s_start[k] = uc.iloc[5 * k - 1]
        s_start = pd.Series(s_start).bfill().to_numpy()

        # underlying per interval
        ur = np.log(u["close"]).diff()
        uk = ((u.index - day0).total_seconds() // 60 // 5).astype(int)
        und5 = pd.DataFrame({"k": uk, "open": u["open"].values, "close": u["close"].values,
                             "r2": (ur ** 2).values})
        und5 = und5.groupby("k").agg(u_open=("open", "first"), u_close=("close", "last"),
                                     u_rv=("r2", "sum"), u_bars=("close", "size")).reset_index()
        und5["s_start"] = s_start[und5["k"].values]

        mn["s_start"] = s_start[mn["k"].values]
        mn["d_pct"] = (mn["strike"] / mn["s_start"] - 1.0) * 100.0
        mn["tp"] = (mn["high"] + mn["low"] + mn["close"]) / 3.0

        # Abdi-Ranaldo term for consecutive traded minutes of the same contract
        mn = mn.sort_values(["type", "strike", "timestamp"])
        mid = (mn["high"] + mn["low"]) / 2.0
        same = (mn["strike"].eq(mn["strike"].shift(-1)) & mn["type"].eq(mn["type"].shift(-1))
                & (mn["timestamp"].shift(-1) - mn["timestamp"]).eq(pd.Timedelta(minutes=1)))
        mn["ar"] = np.where(same, 4.0 * (mn["close"] - mid) * (mn["close"] - mid.shift(-1)), np.nan)

        # 5-minute panel
        mn["tpv"] = mn["tp"] * mn["vol_lots"]
        g = mn.groupby(["type", "strike", "k"], sort=False)
        p5 = g.agg(vol_lots=("vol_lots", "sum"), n_min=("vol_lots", "size"),
                   open=("open", "first"), high=("high", "max"), low=("low", "min"),
                   close=("close", "last"), tpv=("tpv", "sum"),
                   ar_sum=("ar", "sum"), ar_n=("ar", "count"),
                   oi=("oi", "last"), iv=("iv", "last"), d_pct=("d_pct", "first")).reset_index()
        p5["vwap_tp"] = p5["tpv"] / p5["vol_lots"]
        p5 = p5.drop(columns="tpv")

        for df in (mn, p5, und5):
            df.insert(0, "date", pd.Timestamp(date))
            df.insert(1, "market", market)
        for df in (mn, p5):
            df["expiry"] = pd.Timestamp(expiry)
            df["dte"] = (expiry - date).days
            df["lot"] = lot

        mn = mn.drop(columns=["volume", "tpv"])
        info["min_rows"] = len(mn)
        info["p5_rows"] = len(p5)
        return info, (mn, p5, und5)
    except Exception as e:
        info["status"] = f"error: {e!r}"
        return info, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", choices=["NIFTY", "BANKNIFTY", "both"], default="both")
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default="2026-07-31")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--limit-days", type=int, default=0, help="test run on the first N days")
    a = ap.parse_args()
    start, end = dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end)
    os.makedirs(OUT, exist_ok=True)

    markets = ["NIFTY", "BANKNIFTY"] if a.market == "both" else [a.market]
    for market in markets:
        src = SOURCES[market]
        days = list_days(src["root"], start, end)
        if a.limit_days:
            days = days[: a.limit_days]
        print(f"{market}: {len(days)} days to process with {a.workers} workers")
        infos, by_year = [], {}
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(process_day, market, d, f, src["und"]) for d, f in days]
            for i, fu in enumerate(as_completed(futs), 1):
                info, res = fu.result()
                infos.append(info)
                if res is not None:
                    y = info["date"][:4]
                    by_year.setdefault(y, ([], [], []))
                    for lst, df in zip(by_year[y], res):
                        lst.append(df)
                if i % 50 == 0 or i == len(futs):
                    print(f"  {i}/{len(futs)} days")
        for y, (mins, p5s, unds) in sorted(by_year.items()):
            pd.concat(mins, ignore_index=True).sort_values(["date", "timestamp"]).to_parquet(
                os.path.join(OUT, f"{market}_min_{y}.parquet"), index=False)
            pd.concat(p5s, ignore_index=True).sort_values(["date", "k"]).to_parquet(
                os.path.join(OUT, f"{market}_5min_{y}.parquet"), index=False)
            pd.concat(unds, ignore_index=True).sort_values(["date", "k"]).to_parquet(
                os.path.join(OUT, f"{market}_und5_{y}.parquet"), index=False)
            print(f"  wrote {market} {y}")
        days_df = pd.DataFrame(infos).sort_values("date")
        days_df.to_csv(os.path.join(OUT, f"{market}_days.csv"), index=False)

        # summary
        print(f"\n{market} summary")
        print(days_df["status"].value_counts().to_string())
        ok = days_df[days_df["status"] == "ok"]
        if len(ok):
            lots = ok.groupby("lot_inferred")["date"].agg(["min", "max", "count"])
            print("\nInferred lot sizes (first day, last day, days):")
            print(lots.to_string())
        print()


if __name__ == "__main__":
    main()
