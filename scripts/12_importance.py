"""
Descriptive: which features the LightGBM models rely on. For each market, target and horizon,
trains one model on the last walk-forward window (Jan 2025 to Jan 2026, same settings) and
reports gain importance, as a share of the total, grouped into feature families.
Not used for any test.   python scripts/12_importance.py
Writes outputs/tables/importance.csv/.md and outputs/figures/importance.png
"""
import sys
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p1.config import CFG, DATA, OUT
from p1 import splits, models
from p1.features import FEATURES

FAM = {"Recent liquidity": ["yv_l1", "yv_l2", "yv_l3", "yv_m6", "sp_l1", "sp_m6", "nstr_l1", "yv_today"],
       "Daily (HAR) terms": ["yv_d1", "yv_w5", "sp_d1", "sp_w5"],
       "Time-of-day curve": ["tod_y_vol", "tod_spread_rel"],
       "Calendar and expiry": ["k", "h", "dow", "days_to_expiry", "expiry_day", "event_day"],
       "Contract bucket": ["type_c", "bucket_c"],
       "Underlying and VIX": ["u_ret_c", "u_rv_c", "u_rv_m6", "u_from_open_c", "vix_c"],
       "Order flow (signed volume, OI)": ["sf_c", "sf_m6", "doi_c", "doi_avail"],
       "Implied volatility": ["iv_c", "iv_missing"]}
fam_of = {f: k for k, v in FAM.items() for f in v}
last = splits.test_months()[-1]
rows = []
for m in CFG["markets"]:
    for h in CFG["horizons"]:
        f = pd.read_parquet(DATA / f"features_{m}_h{h}.parquet")
        tr0, va0, te0, te1 = splits.window(last)
        fit = f[(f["date"] >= tr0) & (f["date"] < va0)]
        val = f[(f["date"] >= va0) & (f["date"] < te0)]
        for target in CFG["targets"]:
            _, mdl = models.fit_predict(fit, val, val.head(1), target)
            imp = pd.Series(mdl.booster_.feature_importance("gain"), index=models.feature_list())
            imp = imp / imp.sum()
            for feat, v in imp.items():
                rows.append({"market": m, "target": target, "h": h, "feature": feat,
                             "family": fam_of.get(feat, "other"), "gain_share": v})
r = pd.DataFrame(rows)
r.to_csv(OUT / "tables" / "importance.csv", index=False)
fam = (r.groupby(["market", "target", "h", "family"])["gain_share"].sum()
         .groupby(["market", "target", "family"]).mean().unstack(["market", "target"]).fillna(0))
fam = fam.sort_values(fam.columns[0], ascending=True)
(OUT / "tables" / "importance.md").write_text((fam * 100).round(1).to_markdown(), encoding="utf-8")
ax = (fam * 100).plot.barh(figsize=(8, 4.5))
ax.set_xlabel("share of total gain, %, averaged over horizons"); ax.legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "figures" / "importance.png", dpi=200)
print((fam * 100).round(1).to_string())
