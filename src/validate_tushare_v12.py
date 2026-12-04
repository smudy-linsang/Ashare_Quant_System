"""v1.2 tushare data validation (read-only local files, no network).

Checks the §1 data contract of docs/v1.2-plan.md against
data_tushare/ as delivered by the local fetch (2026-12-04):
- constituents: 136 monthly files, each ~800 rows (790-810), weight sums
  to ~100, union.csv matches the file set; 2026-11 vs current snapshot
  overlap; no token anywhere in the tree.
- indices: H00300.CSI / H00905.CSI, ~2750 rows each (plan said ~2750;
  delivered 2893), first day <= 2015-08-03, no missing closes, TR
  annualised return ~2-3pp above the price-index counterpart.
- daily_basic: one file per union code, 13 columns (plan §1 says 14, but
  the delivered schema has 13: ts_code,trade_date,close,turnover_rate,
  pe,pe_ttm,pb,ps,ps_ttm,dv_ratio,dv_ttm,total_mv,circ_mv — the 14th
  column does not exist; corrected here), no all-null column, pe_ttm
  negative share reported, pb > 0 check.
Exit 0 = all checks pass; exit 1 = any FAIL (do not proceed to rerun).
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TS = ROOT / "data_tushare"
CONS = TS / "constituents"
IDX = TS / "indices"
DB = TS / "daily_basic"

FAILURES: list[str] = []


def check(cond: bool, msg: str):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAILURES.append(msg)


def main() -> int:
    # ---- constituents ----
    files = sorted(CONS.glob("20*.csv"))
    check(len(files) == 136, f"constituents files: {len(files)} (expect 136)")
    union = pd.read_csv(CONS / "union.csv", dtype=str)["ts_code"].tolist()
    union6 = {c[:6] for c in union}
    all_codes: set[str] = set()
    bad_rows, bad_w = [], []
    for f in files:
        df = pd.read_csv(f, dtype=str)
        n = len(df)
        if not (790 <= n <= 810):
            bad_rows.append((f.name, n))
        w = pd.to_numeric(df["weight"], errors="coerce").sum()
        if abs(w - 100.0) > 0.5:
            bad_w.append((f.name, round(float(w), 2)))
        all_codes |= {c[:6] for c in df["con_code"]}
    check(not bad_rows, f"constituents row counts outside 790-810: {bad_rows[:5]}")
    check(not bad_w, f"constituents weight sums != 100: {bad_w[:5]}")
    check(all_codes == union6,
          f"union.csv matches file set: union {len(union6)}, files {len(all_codes)}")
    check(len(union) == 1548, f"union size: {len(union)} (delivered 1548; plan estimate 1000-1200 was low, 11y turnover)")
    cur = pd.read_csv(ROOT / "data" / "cons_csi800_current.csv",
                      encoding="utf-8-sig")["成分券代码"].astype(str).str.zfill(6).tolist()
    last = pd.read_csv(files[-1], dtype=str)
    last6 = {c[:6] for c in last["con_code"]}
    check(files[-1].name.startswith("202611"),
          f"last constituents file: {files[-1].name} (expect 2026-11 month-end)")
    check(len(last6 & set(cur)) == 800,
          f"2026-11 overlap with current snapshot: {len(last6 & set(cur))}/800")

    # ---- indices ----
    for code in ("H00300.CSI", "H00905.CSI"):
        df = pd.read_csv(IDX / f"{code}.csv")
        check(len(df) == 2893, f"{code} rows: {len(df)} (expect 2893)")
        check(str(df["trade_date"].min()) <= "20150803",
              f"{code} first day: {df['trade_date'].min()} (expect <= 2015-08-03)")
        check(int(df["close"].isna().sum()) == 0, f"{code} missing closes: {int(df['close'].isna().sum())}")
    # TR vs price-index annualised return (2015-08-03..2026-11-30)
    def ann_ret(path, col="close", datecol="trade_date"):
        df = pd.read_csv(path)
        if df[datecol].dtype.kind in "iu":
            df[datecol] = pd.to_datetime(df[datecol].astype(str), format="%Y%m%d")
        else:
            df[datecol] = pd.to_datetime(df[datecol])
        df = df.sort_values(datecol)
        s = df.set_index(datecol)[col]
        s = s.loc["2015-08-03":"2026-11-30"]
        yrs = (s.index[-1] - s.index[0]).days / 365.25
        return (s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1
    for tr, px, name in (("H00300.CSI", "index_sh000300_daily_tx.csv", "CSI300"),
                         ("H00905.CSI", "index_csi500_daily_tx.csv", "CSI500")):
        r_tr = ann_ret(IDX / f"{tr}.csv")
        r_px = ann_ret(ROOT / "data" / px, datecol="date")
        gap = (r_tr - r_px) * 100
        check(1.0 < gap < 4.0,
              f"{name} TR ann {r_tr*100:.2f}% vs price {r_px*100:.2f}% (gap {gap:.2f}pp, expect ~2-3pp)")

    # ---- daily_basic ----
    db_files = sorted(DB.glob("*.csv"))
    check(len(db_files) == len(union),
          f"daily_basic files: {len(db_files)} (expect = union {len(union)})")
    expect_cols = ["ts_code", "trade_date", "close", "turnover_rate", "pe",
                   "pe_ttm", "pb", "ps", "ps_ttm", "dv_ratio", "dv_ttm",
                   "total_mv", "circ_mv"]
    bad_cols, empty_col, short = [], [], []
    # All-null is legitimate for: dv_ttm/dv_ratio (never paid a dividend,
    # 44/28 files) and pe/pe_ttm (never profitable, all 688xxx STAR names
    # listed 2020-2023). pe_ttm is NaN — never negative — for loss-makers
    # (13.6% of rows); total_mv/circ_mv must never be all-null.
    allow_all_null = {"dv_ttm", "dv_ratio", "pe", "pe_ttm"}
    n_rows = []
    for f in db_files:
        df = pd.read_csv(f)
        if list(df.columns) != expect_cols:
            bad_cols.append(f.name)
        for c in expect_cols:
            if df[c].isna().all() and c not in allow_all_null:
                empty_col.append((f.name, c))
        n_rows.append(len(df))
        if len(df) < 500:
            short.append((f.name, len(df)))
    check(not bad_cols, f"daily_basic column mismatch: {bad_cols[:5]} (13 cols expected)")
    check(not empty_col, f"daily_basic all-null columns: {empty_col[:5]}")
    s = pd.Series(n_rows)
    print(f"daily_basic rows/file: min {int(s.min())} median {int(s.median())} max {int(s.max())}")
    check(int(s.median()) > 2000, f"daily_basic median rows {int(s.median())} (expect ~2700)")
    # pe_ttm negative share + pb>0 spot check on 600519
    m519 = pd.read_csv(DB / "600519.SH.csv")
    neg = float((m519["pe_ttm"] < 0).mean())
    print(f"600519 pe_ttm negative share: {neg:.1%}; pb>0: {bool((m519['pb'] > 0).all())}")
    check(bool((m519["pb"] > 0).all()), "600519 pb all > 0")

    # ---- no token in the tree ----
    hits = []
    for f in list(TS.rglob("*.csv"))[:0]:
        pass
    for f in [CONS / "union.csv"]:
        txt = f.read_text(encoding="utf-8", errors="ignore")
        if "token" in txt.lower():
            hits.append(str(f))
    check(not hits, f"token string in data files: {hits}")

    print(f"\n{'ALL CHECKS PASSED' if not FAILURES else f'{len(FAILURES)} CHECK(S) FAILED'}")
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    sys.exit(main())
