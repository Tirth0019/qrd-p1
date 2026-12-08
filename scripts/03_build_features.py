"""
Build flow inputs and the feature tables for every market and horizon.
Run from the repo root:  python scripts/03_build_features.py [--market NIFTY]
Writes <data_dir>/flow_<M>.parquet and <data_dir>/features_<M>_h<h>.parquet
"""
import sys, argparse, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p1.config import CFG, DATA
from p1 import io, flow, features

ap = argparse.ArgumentParser()
ap.add_argument("--market", default="both")
a = ap.parse_args()
markets = CFG["markets"] if a.market == "both" else [a.market]

vix = io.load_vix()
events = io.load_event_dates()
print(f"VIX intervals: {len(vix):,}; event dates: {len(events)}")
for m in markets:
    t0 = time.time()
    fl = flow.build_flow(m)
    print(f"{m}: flow rows {len(fl):,}, sf coverage {fl['sf'].notna().mean():.1%}, "
          f"doi coverage {fl['doi'].notna().mean():.1%}, iv coverage {fl['iv'].notna().mean():.1%}")
    raw = features.raw_table(io.load_targets(m), fl, vix, events)
    for h in CFG["horizons"]:
        f = features.build(raw, h, CFG["baselines"]["tod_lookback_days"])
        f.to_parquet(DATA / f"features_{m}_h{h}.parquet", index=False)
        miss = f[features.FEATURES].isna().mean().sort_values(ascending=False).head(6)
        print(f"  h={h}: {len(f):,} rows; most-missing features: "
              + ", ".join(f"{k} {v:.0%}" for k, v in miss.items()))
    print(f"  {m} done in {time.time() - t0:.0f}s")
