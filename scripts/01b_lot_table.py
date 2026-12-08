"""
Build ref/lot_sizes.csv from the inferred lots in the day logs.
Run from the repo root:  python scripts/01b_lot_table.py
One row per run of expiries with the same lot. Fill the 'circular' column by hand
from NSE circulars before the paper is written.
"""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p1.config import DATA, ROOT

rows = []
for m in ("NIFTY", "BANKNIFTY"):
    d = pd.read_csv(DATA / "panel" / f"{m}_days.csv")
    d = d[(d["status"] == "ok") & (d["lot_inferred"] > 1)]
    e = d.groupby("expiry")["lot_inferred"].agg(lambda s: s.mode().iloc[0]).reset_index().sort_values("expiry")
    e["run"] = e["lot_inferred"].ne(e["lot_inferred"].shift()).cumsum()
    r = e.groupby("run").agg(expiry_from=("expiry", "first"), expiry_to=("expiry", "last"),
                             lot=("lot_inferred", "first"), n_expiries=("expiry", "size")).reset_index(drop=True)
    r.insert(0, "market", m)
    rows.append(r)
t = pd.concat(rows, ignore_index=True)
t["lot"] = t["lot"].astype(int)
t["circular"] = ""
t["note"] = "lot applies to contracts with expiry in [expiry_from, expiry_to]; inferred from bar volumes"
out = ROOT / "ref" / "lot_sizes.csv"
out.parent.mkdir(exist_ok=True)
t.to_csv(out, index=False)
print(t.to_string(index=False))
print(f"\nSaved {out}. Add the circular number for each row.")
