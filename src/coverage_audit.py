"""Coverage audit for the CSI800 full-window fetch (2026-12-02).

Reports, per source: how many of the 800 codes have a file, their start/end
dates, and which codes are missing or start late because of listing date
vs fetch failure. Writes logs/coverage_audit.json.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

codes = pd.read_csv(DATA / "cons_csi800_current.csv",
                    encoding="utf-8-sig")["成分券代码"].astype(str).str.zfill(6).tolist()
out = {"universe": len(codes), "sources": {}}


def audit(pattern, datecol, name):
    have, missing, starts = [], [], {}
    for c in codes:
        p = DATA / pattern.format(code=c)
        if not p.exists():
            missing.append(c)
            continue
        try:
            df = pd.read_csv(p, encoding="utf-8-sig", usecols=[datecol])
            d = pd.to_datetime(df[datecol])
            have.append(c)
            starts[c] = (str(d.min().date()), str(d.max().date()), len(df))
        except Exception as e:
            missing.append(c)
    n2015 = sum(1 for c in have if starts[c][0] <= "2015-07-01")
    out["sources"][name] = {
        "files": len(have), "missing": missing,
        "cover_from_2015_07_or_earlier": n2015,
        "starts": starts,
    }
    print(f"{name}: {len(have)}/800 files, {n2015} cover from <=2015-07, "
          f"missing: {missing}")


audit("stock_{code}_qfq_final.csv", "日期", "final_prices")
audit("stock_{code}_tx_qfq.csv", "日期", "tx_prices")
audit("stock_{code}_sina_raw.csv", "date", "sina_raw")
audit("stock_{code}_sina_qfq.csv", "date", "sina_qfq")

# financials: file presence + row counts
have, missing, rows = [], [], {}
for c in codes:
    p = DATA / f"fin_analysis_{c}.csv"
    if not p.exists():
        missing.append(c)
        continue
    try:
        n = sum(1 for _ in open(p, encoding="utf-8-sig")) - 1
    except Exception:
        n = -1
    have.append(c)
    rows[c] = n
print(f"financials: {len(have)}/800 files, missing: {missing}")
print("financials rows: min", min(rows.values()), "median",
      int(pd.Series(rows).median()), "max", max(rows.values()))
thin = [c for c, n in rows.items() if n < 20]
print("financials with <20 rows (recent listings):", len(thin), thin[:20])
out["sources"]["financials"] = {"files": len(have), "missing": missing,
                                "rows": rows, "thin_lt20": thin}

# sector + dividends
sec = pd.read_csv(DATA / "sector_sw.csv", encoding="utf-8-sig")
sec_codes = set(sec["代码"].astype(str).str.zfill(6))
print(f"sector: {len(sec_codes & set(codes))}/800 mapped, "
      f"unmapped: {sorted(set(codes) - sec_codes)}")
out["sources"]["sector"] = {"mapped": len(sec_codes & set(codes)),
                            "unmapped": sorted(set(codes) - sec_codes)}
import glob
fh = sorted(glob.glob(str(DATA / "dividend_*.csv")))
print(f"dividend annual files: {len([f for f in fh if 'index_' not in f])} "
      f"(2010-2025)")
json.dump(out, open(ROOT / "logs" / "coverage_audit.json", "w"),
          ensure_ascii=False, indent=1)
print("WROTE logs/coverage_audit.json")
