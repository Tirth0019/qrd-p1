"""
Step 1 checks for P1, on the extracted folders.
Run inside C:\\Users\\user\\Quant_data:
    python check_data.py
Needs: pip install pandas pyarrow
Writes check_report.txt. Upload or paste it.

Answers:
  A. Option data BNF folder: date range, BANKNIFTY futures or spot present?
  B. Option data Nifty + BNF (hive) folder: what it holds, date range
  C. NIFTY-I in atlas_1min_unity: futures (has volume/OI) or spot index
  D. kite_vix_data folder: resolution and date range
"""
import os, re, collections
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
FOLDERS = {
    "A. Option data BNF": "Option data BNF",
    "B. Option data Nifty + BNF (hive)": "Option data Nifty + BNF (hive)",
    "D. kite_vix_data": "kite_vix_data",
}
ATLAS = os.path.join(BASE, "atlas_1min_unity")
DATA_EXT = (".parquet", ".csv", ".csv.gz", ".feather")

lines = []
def out(s=""):
    print(s); lines.append(str(s))

def read_any(path):
    p = path.lower()
    if p.endswith(".parquet"):
        return pd.read_parquet(path)
    if p.endswith((".csv", ".csv.gz")):
        return pd.read_csv(path, compression="infer", nrows=500000)
    if p.endswith(".feather"):
        return pd.read_feather(path)
    return None

def describe(df, label):
    out(f"-- {label}: shape {df.shape}")
    out(f"   columns: {list(df.columns)}")
    tcol = next((c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])
                 or str(c).lower() in ("timestamp", "time", "datetime", "date", "date_time")), None)
    if tcol is not None:
        ts = pd.to_datetime(df[tcol], errors="coerce").dropna().sort_values()
        if len(ts):
            gaps = ts.diff().dropna()
            out(f"   time: {ts.iloc[0]} -> {ts.iloc[-1]}, median step {gaps.median() if len(gaps) else 'n/a'}, days {ts.dt.date.nunique()}")
    for c in ("volume", "oi"):
        if c in df.columns:
            s = df[c]
            out(f"   {c}: non-null {s.notna().mean():.0%}, non-zero {(s.fillna(0) != 0).mean():.0%}, max {s.max()}")
    for c in df.columns:
        if str(c).lower() in ("ticker", "symbol", "tradingsymbol", "instrument"):
            out(f"   {c}: {df[c].nunique()} distinct, e.g. {list(df[c].dropna().unique()[:6])}")
    out(df.head(3).to_string())

def dates_in(paths):
    ds = set()
    for n in paths:
        for y, m, d in re.findall(r"(20\d{2})[-_]?(?:/month=|month=)?(\d{2})[-_]?(?:/day=|day=)?(\d{2})", n.replace("\\", "/")):
            ds.add(f"{y}-{m}-{d}")
    return sorted(ds)

def scan(label, folder):
    out(f"\n== {label} ==")
    root = os.path.join(BASE, folder)
    if not os.path.isdir(root):
        out(f"not found: {root}"); return
    files = []
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if d != "__MACOSX"]
        for f in fn:
            if f.startswith("._"):
                continue
            full = os.path.join(dp, f)
            files.append((os.path.relpath(full, root), os.path.getsize(full)))
    out(f"files: {len(files)}, total {sum(s for _, s in files)/1e9:.2f} GB")
    ext = collections.Counter(n.rsplit('.', 1)[-1].lower() if '.' in n else '(none)' for n, _ in files)
    out(f"extensions: {dict(ext.most_common(8))}")
    top = collections.Counter(n.replace("\\", "/").split("/")[0] for n, _ in files)
    out(f"top-level entries (by file count): {top.most_common(12)}")
    names = sorted(n for n, _ in files)
    ds = dates_in(names)
    if ds:
        out(f"dates in paths: {len(ds)} distinct, {ds[0]} -> {ds[-1]}")
    up = [n.upper() for n in names]
    out(f"name hints: NIFTY-only {sum('NIFTY' in u and 'BANKNIFTY' not in u for u in up)}, "
        f"BANKNIFTY {sum('BANKNIFTY' in u for u in up)}, CE {sum('CE_' in u or 'CE.' in u for u in up)}, "
        f"PE {sum('PE_' in u or 'PE.' in u for u in up)}")
    fut = [n for n in names if re.search(r"-I[_.]|FUT|SPOT|INDEX", n.upper())]
    out(f"futures/spot-like files: {len(fut)}; examples: {fut[:6]}")
    out(f"first paths: {names[:5]}")
    out(f"last paths:  {names[-5:]}")
    data = [n for n in names if n.lower().endswith(DATA_EXT)]
    picks = []
    if fut:
        picks.append(fut[-1])
    if data:
        picks += [data[0], data[-1]]
    for p in dict.fromkeys(picks):
        try:
            df = read_any(os.path.join(root, p))
            if df is not None:
                describe(df, p)
        except Exception as e:
            out(f"   could not read {p}: {e!r}")

out(f"Base folder: {BASE}")
scan("A. Option data BNF", FOLDERS["A. Option data BNF"])
scan("B. Option data Nifty + BNF (hive)", FOLDERS["B. Option data Nifty + BNF (hive)"])

out("\n== C. NIFTY-I in atlas_1min_unity ==")
hits = []
for y in sorted(os.listdir(ATLAS)) if os.path.isdir(ATLAS) else []:
    pass
p = os.path.join(ATLAS, "year=2026", "month=07", "day=31", "NIFTY-I_NFO.parquet")
if os.path.exists(p):
    df = pd.read_parquet(p)
    describe(df, p)
    has_vol = "volume" in df.columns and (df["volume"].fillna(0) > 0).any()
    has_oi = "oi" in df.columns and (df["oi"].fillna(0) > 0).any()
    out(f"VERDICT: {'futures (has volume/OI)' if (has_vol or has_oi) else 'looks like spot index (no volume/OI)'}")
else:
    out(f"not found: {p}")

scan("D. kite_vix_data", FOLDERS["D. kite_vix_data"])

with open(os.path.join(BASE, "check_report.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("\nSaved check_report.txt")
