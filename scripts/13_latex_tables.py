"""
Build every results table for the paper from outputs/, so no number is typed by hand.
Run after 10_export.py:   python scripts/13_latex_tables.py
Writes paper/tables/*.tex and copies figures into paper/figures/.
A table whose source file is missing is written as a visible PENDING box.
"""
import sys, shutil
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p1.config import OUT, ROOT

T, HT, F = OUT / "tables", OUT / "holdout" / "tables", OUT / "figures"
P = ROOT / "paper" / "tables"
P.mkdir(parents=True, exist_ok=True)
(ROOT / "paper" / "figures").mkdir(parents=True, exist_ok=True)

MK = {"NIFTY": "NIFTY", "BANKNIFTY": "BANKNIFTY"}
TG = {"y_vol": "Volume", "spread_rel": "Spread"}
MODEL = {"last": "Last value", "tod": "Time of day", "har": "HAR", "lgbm": "LightGBM", "lgbm_abl": "No flow"}
SCHED = {"twap": "TWAP", "static": "Static curve", "forecast": "Forecast", "oracle": "Oracle"}


def f(x, d=2):
    return "--" if pd.isna(x) else f"{x:,.{d}f}"


def p_fmt(p):
    return "--" if pd.isna(p) else ("$<$0.001" if p < 0.001 else f"{p:.3f}")


def write(name, body):
    (P / f"{name}.tex").write_text(body, encoding="utf-8")
    print(f"  wrote paper/tables/{name}.tex")


def pending(name, what):
    # never overwrite a real table with a PENDING box: keep the existing file if there is one
    if (P / f"{name}.tex").exists() and "PENDING" not in (P / f"{name}.tex").read_text(encoding="utf-8"):
        print(f"  kept existing paper/tables/{name}.tex (source missing: {what})")
        return
    write(name, "\\fbox{\\parbox{0.9\\linewidth}{\\textbf{PENDING:} " + what + "}}\n")


def tabular(cols, header, rows):
    out = ["\\begin{tabular}{" + cols + "}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    out += rows
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


# Table: forecast MAE
p = T / "forecast_mae.csv"
if p.exists():
    m = pd.read_csv(p)
    piv = m.pivot_table(index=["market", "target", "h"], columns="model", values="mae").reset_index()
    rows, prev = [], None
    for _, r in piv.sort_values(["market", "target", "h"], key=lambda s: s.map({"NIFTY": 0, "BANKNIFTY": 1, "y_vol": 0, "spread_rel": 1}).fillna(s)).iterrows():
        d = 3 if r["target"] == "y_vol" else 1
        base = [r.get(c) for c in ("last", "tod", "har")]
        best = np.nanmin(base)
        cells = [f(x, d) for x in base]
        cells = [("\\textit{" + c + "}") if (not pd.isna(x) and x == best) else c for c, x in zip(cells, base)]
        key = (r["market"], r["target"])
        lab = f"{r['market']} {TG[r['target']].lower()}" if key != prev else ""
        prev = key
        rows.append(f"{lab} & {r['h'] * 5} & " + " & ".join(cells) + f" & \\textbf{{{f(r.get('lgbm'), d)}}} & {f(r.get('lgbm_abl'), d)} \\\\")
    write("forecast_mae", tabular("llrrrrr", ["Series", "Horizon (min)", "Last value", "Time of day", "HAR", "LightGBM", "No flow"], rows))
else:
    pending("forecast_mae", "run 06\\_evaluate.py")

# Table: DM tests RQ1 and RQ2
p = T / "forecast_dm.csv"
if p.exists():
    dm = pd.read_csv(p)
    b = dm[(dm["family"] == "RQ1") & dm["best_baseline"]]
    rows = [f"{r['market']} & {TG[r['target']]} & {r['h'] * 5} & {MODEL[r['vs']]} & {f(100 * (1 - r['rel_mae']), 1)} & {f(r['dm_stat'], 1)} & {p_fmt(r['p_holm'])} \\\\"
            for _, r in b.iterrows()]
    write("forecast_dm", tabular("llrlrrr", ["Market", "Target", "Horizon (min)", "Best baseline", "MAE reduction (\\%)", "DM stat.", "Holm $p$"], rows))
    a = dm[dm["family"] == "RQ2"]
    rows = [f"{r['market']} & {TG[r['target']]} & {r['h'] * 5} & {f(100 * (1 / r['rel_mae'] - 1), 2)} & {f(r['dm_stat'], 1)} & {p_fmt(r['p_holm'])} \\\\"
            for _, r in a.iterrows()]
    write("rq2", tabular("llrrrr", ["Market", "Target", "Horizon (min)", "Error rise without flow (\\%)", "DM stat.", "Holm $p$"], rows))
else:
    pending("forecast_dm", "run 06\\_evaluate.py"); pending("rq2", "run 06\\_evaluate.py")


def exec_tables(summary, paired, name, src):
    if not summary.exists():
        pending(name + "_summary", f"{src}"); pending(name + "_paired", f"{src}"); return
    s = pd.read_csv(summary)
    order = {"forecast": 0, "static": 1, "twap": 2, "oracle": 3}
    s = s.sort_values(["market", "schedule"], key=lambda c: c.map(order).fillna(c) if c.name == "schedule" else c.map({"NIFTY": 0, "BANKNIFTY": 1}))
    rows, prev = [], None
    for _, r in s.iterrows():
        lab = r["market"] if r["market"] != prev else ""
        prev = r["market"]
        med = f(r.get("median_abs_slip_bps"), 1) if "median_abs_slip_bps" in r else "--"
        medrs = f(r.get("median_abs_slip_rs_lot"), 1) if "median_abs_slip_rs_lot" in r else "--"
        rows.append(f"{lab} & {SCHED[r['schedule']]} & {f(r['mean_abs_slip_bps'], 1)} & {med} & {f(r['rmse_slip_bps'], 1)} & "
                    f"{f(r['signed_slip_bps'], 1)} & {medrs} & {f(r['is_bps'], 1)} & {f(r['cost_bps'], 2)} & {f(100 * r['cross_share'], 0)} \\\\")
    write(name + "_summary", tabular("llrrrrrrrr",
          ["Market", "Schedule", "Mean $|$slip$|$", "Median $|$slip$|$", "RMSE", "Signed", "Median $|$slip$|$ (Rs/lot)", "Shortfall", "Costs", "Final cross (\\%)"], rows))
    if paired.exists():
        pr = pd.read_csv(paired)
        rows = [f"{r['market']} & Forecast $-$ {SCHED[r['vs']]} & {f(r['mean_diff'], 1)} & [{f(r['ci_lo'], 1)}, {f(r['ci_hi'], 1)}] & {int(r['days'])} \\\\"
                for _, r in pr.sort_values(["market", "vs"], key=lambda c: c.map({"NIFTY": 0, "BANKNIFTY": 1, "twap": 0, "static": 1, "oracle": 2})).iterrows()]
        write(name + "_paired", tabular("llrcr", ["Market", "Comparison", "Diff. (bps)", "95\\% CI", "Days"], rows))
    else:
        pending(name + "_paired", src)


exec_tables(T / "exec_summary_cap10.csv", T / "exec_paired_cap10.csv", "exec_cap10", "run 07\\_execution.py")
exec_tables(T / "exec_summary_cap20.csv", T / "exec_paired_cap20.csv", "exec_cap20", "run 07\\_execution.py --cap 0.20")
exec_tables(T / "exec_summary_cap10_median.csv", T / "exec_paired_cap10_median.csv", "exec_median", "run 07\\_execution.py --sizing median")
exec_tables(HT / "exec_summary.csv", HT / "exec_paired.csv", "holdout_exec", "run 09\\_holdout.py")

# Holdout forecast table
p = HT / "forecast_mae.csv"
if p.exists():
    m = pd.read_csv(p)
    piv = m.pivot_table(index=["market", "target", "h"], columns="model", values="mae").reset_index()
    rows = []
    for _, r in piv.iterrows():
        d = 3 if r["target"] == "y_vol" else 1
        best = np.nanmin([r.get(c) for c in ("last", "tod", "har")])
        rows.append(f"{r['market']} & {TG[r['target']]} & {r['h'] * 5} & {f(best, d)} & {f(r['lgbm'], d)} & {f(100 * (1 - r['lgbm'] / best), 1)} \\\\")
    write("holdout_forecast", tabular("llrrrr", ["Market", "Target", "Horizon (min)", "Best baseline", "LightGBM", "Reduction (\\%)"], rows))
else:
    pending("holdout_forecast", "run 09\\_holdout.py")

# RQ4
p = T / "rq4.csv"
if p.exists():
    r4 = pd.read_csv(p)
    rows = [f"{r['h'] * 5} & {MODEL[r['model']]} & {f(r['pre_mean'], 3)} & {f(r['post_first4_mean'], 3)} & {f(r['jump_pct'], 1)} & {'yes' if str(r.get('degraded')) in ('True', '1') else 'no'} & {'--' if pd.isna(r['weeks_to_recover']) else int(r['weeks_to_recover'])} \\\\"
            for _, r in r4.iterrows()]
    write("rq4", tabular("llrrrcr", ["Horizon (min)", "Model", "Pre-break MAE", "First 4 weeks", "Jump (\\%)", "Degraded", "Weeks to recover"], rows))
else:
    pending("rq4", "run 08\\_rq4.py")

# Bhavcopy
p = T / "bhavcopy_check.csv"
if p.exists():
    c = pd.read_csv(p)
    c = c[c["found"]]
    rows = []
    for mkt, g in c.groupby("market"):
        ltp = g["ltp_ok"].dropna() if "ltp_ok" in g else pd.Series(dtype=float)
        ltp_days = g.loc[ltp.index, "date"].nunique() if len(ltp) else 0
        rows.append(f"{mkt} & {g['date'].nunique()} & {len(g):,} & {f(100 * g['vol_ok'].mean(), 1)} & "
                    f"{f(100 * ltp.mean(), 1) if len(ltp) else '--'} ({ltp_days} days) & {f(100 * g['close_ok'].mean(), 1)} \\\\")
    write("bhavcopy", tabular("lrrrrr", ["Market", "Days", "Contracts", "Lots within 1\\% (\\%)", "Last price within 0.5\\% (\\%)", "Official close within 0.5\\% (\\%)"], rows))
else:
    pending("bhavcopy", "run 11\\_bhavcopy\\_check.py")

# Importance
p = T / "importance.csv"
if p.exists():
    im = pd.read_csv(p)
    fam = (im.groupby(["market", "target", "h", "family"])["gain_share"].sum()
             .groupby(["market", "target", "family"]).mean().unstack(["market", "target"]).fillna(0) * 100)
    cols = [("NIFTY", "y_vol"), ("NIFTY", "spread_rel"), ("BANKNIFTY", "y_vol"), ("BANKNIFTY", "spread_rel")]
    cols = [c for c in cols if c in fam.columns]
    fam = fam.sort_values(cols[0], ascending=False)
    rows = [fam_name.replace("&", "\\&") + " & " + " & ".join(f(fam.loc[fam_name, c], 1) for c in cols) + " \\\\" for fam_name in fam.index]
    write("importance", tabular("l" + "r" * len(cols), ["Feature family"] + [f"{m} {TG[t].lower()}" for m, t in cols], rows))
else:
    pending("importance", "run 12\\_importance.py")

# Appendix: RMSE (pre-registered alongside MAE)
p = T / "forecast_mae.csv"
if p.exists():
    m = pd.read_csv(p)
    piv = m.pivot_table(index=["market", "target", "h"], columns="model", values="rmse").reset_index()
    rows = []
    for _, r in piv.iterrows():
        d = 3 if r["target"] == "y_vol" else 1
        rows.append(f"{r['market']} & {TG[r['target']]} & {r['h'] * 5} & " +
                    " & ".join(f(r.get(c), d) for c in ("last", "tod", "har", "lgbm", "lgbm_abl")) + " \\\\")
    write("forecast_rmse", tabular("llrrrrrr", ["Market", "Target", "Horizon (min)", "Last value", "Time of day", "HAR", "LightGBM", "No flow"], rows))
else:
    pending("forecast_rmse", "run 06\\_evaluate.py")

# Appendix: paired differences by pre-registered order size and horizon
p = T / "exec_paired_by_size_cap10.csv"
if p.exists():
    b = pd.read_csv(p)
    b = b[b["vs"].isin(["twap", "static"])]
    b = b.sort_values(["market", "size_pct", "n", "vs"], key=lambda c: c.map({"NIFTY": 0, "BANKNIFTY": 1, "twap": 0, "static": 1}) if c.name in ("market", "vs") else c)
    rows = [f"{r['market']} & {r['size_pct']:g}\\% & {int(r['n']) * 5} & Forecast $-$ {SCHED[r['vs']]} & {f(r['mean_diff'], 1)} & [{f(r['ci_lo'], 1)}, {f(r['ci_hi'], 1)}] \\\\"
            for _, r in b.iterrows()]
    write("exec_by_size", tabular("lrrlrc", ["Market", "Size", "Horizon (min)", "Comparison", "Diff. (bps)", "95\\% CI"], rows))
else:
    pending("exec_by_size", "run 07\\_execution.py")

# RQ3: signed slippage by side (buys and sells fill alike, so pooling hides the direction)
p = T / "exec_cuts_cap10.csv"
if p.exists():
    c = pd.read_csv(p)
    for col in ("signed_slip_bps", "mean_abs_slip_bps"):
        c["w_" + col] = c[col] * c["orders"]
    g = c.groupby(["market", "side", "schedule"])[["w_signed_slip_bps", "w_mean_abs_slip_bps", "orders"]].sum()
    g["signed"] = g["w_signed_slip_bps"] / g["orders"]
    rows = []
    for mkt in ("NIFTY", "BANKNIFTY"):
        for side in ("buy", "sell"):
            if (mkt, side) not in g.index.droplevel(2):
                continue
            r = g.loc[(mkt, side)]["signed"]
            rows.append(f"{mkt if side == 'buy' else ''} & {side.capitalize()} & " +
                        " & ".join(f(r.get(k), 1) for k in ("forecast", "static", "twap", "oracle")) +
                        f" & {f(r.get('forecast') - r.get('twap'), 1)} \\\\")
    write("exec_by_side", tabular("llrrrrr", ["Market", "Side", "Forecast", "Static", "TWAP", "Oracle", "Forecast $-$ TWAP"], rows))
else:
    pending("exec_by_side", "exec_cuts_cap10.csv")

# Appendix: half-spread cost sensitivity (pre-registered secondary)
p = T / "exec_paired_hs_cap10.csv"
if p.exists() and (T / "exec_summary_cap10.csv").exists():
    s = pd.read_csv(T / "exec_summary_cap10.csv")
    pr = pd.read_csv(p)
    rows = []
    for mkt in ("NIFTY", "BANKNIFTY"):
        g = s[s["market"] == mkt].set_index("schedule")
        if "half_spread_bps" not in g:
            continue
        cells = " & ".join(f(g.loc[k, "half_spread_bps"], 1) if k in g.index else "--" for k in ("forecast", "static", "twap", "oracle"))
        d = pr[(pr["market"] == mkt)].set_index("vs")
        dd = " & ".join(f"{f(d.loc[k, 'mean_diff'], 2)} [{f(d.loc[k, 'ci_lo'], 2)}, {f(d.loc[k, 'ci_hi'], 2)}]" if k in d.index else "--" for k in ("twap", "static"))
        rows.append(f"{mkt} & {cells} & {dd} \\\\")
    write("exec_half_spread", tabular("lrrrrcc", ["Market", "Forecast", "Static", "TWAP", "Oracle", "Forecast $-$ TWAP", "Forecast $-$ static"], rows))
else:
    pending("exec_half_spread", "run 07\\_execution.py (with the half-spread update)")

# Appendix B: lot sizes from ref/lot_sizes.csv
p = ROOT / "ref" / "lot_sizes.csv"
if p.exists():
    L = pd.read_csv(p).fillna("")
    esc = lambda x: str(x).replace("_", "\\_").replace("&", "\\&").replace("%", "\\%")
    rows = [f"{r['market']} & {r['expiry_from']} & {r['expiry_to']} & {int(r['lot'])} & {esc(r['circular']) or '(in force at sample start)'} \\\\"
            for _, r in L.iterrows()]
    write("lots", tabular("llllp{7.5cm}", ["Market", "First expiry", "Last expiry", "Lot", "Source"], rows))

# Robustness (exploratory, post-holdout, walk-forward only; change-log entry 28 Dec 2026)
SCHED.update({"forecast_har": "HAR-driven"})
p = T / "rob_har_paired.csv"
if p.exists():
    pr = pd.read_csv(p)
    s_ = pd.read_csv(T / "rob_har_summary.csv")
    rows = []
    for _, r in pr.sort_values(["market", "a", "b"], key=lambda c: c.map({"NIFTY": 0, "BANKNIFTY": 1}) if c.name == "market" else c).iterrows():
        rows.append(f"{r['market']} & {SCHED.get(r['a'], r['a'])} $-$ {SCHED.get(r['b'], r['b'])} & {f(r['mean_diff'], 1)} & [{f(r['ci_lo'], 1)}, {f(r['ci_hi'], 1)}] \\\\")
    write("rob_har", tabular("llrc", ["Market", "Comparison", "Diff. (bps)", "95\\% CI (days)"], rows))
else:
    pending("rob_har", "run 14\\_exec\\_har.py")

p = T / "rob_ridge.csv"
if p.exists():
    r_ = pd.read_csv(p)
    rows = [f"{r['market']} & {TG[r['target']]} & {r['h'] * 5} & {f(r['mae_best_baseline'], 3 if r['target'] == 'y_vol' else 1)} & "
            f"{f(r['mae_ridge'], 3 if r['target'] == 'y_vol' else 1)} & {f(r['mae_lgbm'], 3 if r['target'] == 'y_vol' else 1)} & "
            f"{f(r['lgbm_vs_ridge_pct'], 1)} & {p_fmt(r['p_holm_lgbm_vs_ridge'])} \\\\" for _, r in r_.iterrows()]
    write("rob_ridge", tabular("llrrrrrr", ["Market", "Target", "Horizon (min)", "Best baseline", "Ridge", "LightGBM", "LightGBM vs ridge (\\%)", "Holm $p$"], rows))
else:
    pending("rob_ridge", "run 15\\_ridge.py")

p = T / "rob_weekly.csv"
if p.exists():
    w_ = pd.read_csv(p)
    rows = [f"{r['market']} & {SCHED.get(r['a'], r['a'])} $-$ {SCHED.get(r['b'], r['b'])} & {f(r['mean_diff'], 1)} & "
            f"[{f(r['ci_lo_day'], 1)}, {f(r['ci_hi_day'], 1)}] & [{f(r['ci_lo_week'], 1)}, {f(r['ci_hi_week'], 1)}] & {f(r['width_ratio'], 2)} \\\\"
            for _, r in w_.iterrows()]
    write("rob_weekly", tabular("llrccr", ["Market", "Comparison", "Diff. (bps)", "95\\% CI, days", "95\\% CI, weeks", "Width ratio"], rows))
else:
    pending("rob_weekly", "run 16\\_weekly\\_bootstrap.py")

p = T / "rob_rq4_nocal.csv"
if p.exists():
    q = pd.read_csv(p)
    nm = {"lgbm": "LightGBM", "lgbm_nocal": "LightGBM, no calendar", "har": "HAR"}
    rows = [f"{r['h'] * 5} & {nm[r['model']]} & {f(r['pre_mean'], 3)} & {f(r['post_first4_mean'], 3)} & {f(r['jump_pct'], 1)} & "
            f"{'yes' if str(r['degraded']) in ('True', '1') else 'no'} & {'--' if pd.isna(r['weeks_to_recover']) else int(r['weeks_to_recover'])} \\\\"
            for _, r in q.iterrows()]
    write("rob_rq4_nocal", tabular("llrrrcr", ["Horizon (min)", "Model", "Pre-break MAE", "First 4 weeks", "Jump (\\%)", "Degraded", "Weeks to recover"], rows))
else:
    pending("rob_rq4_nocal", "run 17\\_rq4\\_nocal.py")

p = T / "rob_level.csv"
if p.exists():
    L_ = pd.read_csv(p)
    rows = []
    for (mkt, h), g in L_.groupby(["market", "h"], sort=False):
        g = g.set_index("model"); b = g["best_baseline_lots"].iloc[0]
        rows.append(f"{mkt} & {h * 5} & {f(g['mean_lots'].iloc[0], 0)} & {MODEL[b]} {f(g.loc[b, 'mae_lots'], 0)} & {f(g.loc['lgbm', 'mae_lots'], 0)} & "
                    f"{f(100 * (1 - g.loc['lgbm', 'mae_lots'] / g.loc[b, 'mae_lots']), 1)} & {f(g.loc['lgbm', 'median_ae_lots'], 0)} \\\\")
    write("rob_level", tabular("lrrrrrr", ["Market", "Horizon (min)", "Mean lots", "Best baseline MAE", "LightGBM MAE", "Reduction (\\%)", "LightGBM median AE"], rows))
else:
    pending("rob_level", "run 18\\_level\\_error.py")

for fig in ("rq1_rel_mae.png", "rq3_paired.png", "rq4_weekly_mae.png", "importance.png"):
    if (F / fig).exists():
        shutil.copy(F / fig, ROOT / "paper" / "figures" / fig)
        print(f"  copied {fig}")
