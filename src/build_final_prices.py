"""Build the final qfq price series per CSI800 code.

Root cause (2026-12-02): Tencent qfq is WRONG before 2021. Its adjustment
is additive (close minus cumulative future cash dividends) rather than the
standard multiplicative forward adjustment, so for high-dividend names the
early series goes negative (e.g. 600519: -79.57 at 2015-12-31; 52/800 files
contain non-positive closes). It is exact vs Eastmoney only for 2021-2026,
where dividends are small relative to price. Sina qfq is internally
consistent across 2015-2026 (its qfq/raw factor is a clean step function:
only 3-16 jumps >0.5% per stock in 12 years, all at ex-dates), so:

- 2021-2026: Tencent qfq (verified exact vs Eastmoney), EXCEPT the 271
  vendor-flagged names (TX/Sina year-end dev >15%), which use Sina for the
  whole window;
- 2015-2020: Sina qfq, re-based to the Tencent anchor via the median
  TX/Sina close ratio over the first 20 common trading days of 2021;
- no Sina file (689009, listed 2020-10): Tencent as-is;
- listed 2021+: Tencent as-is (no pre-2021 segment to repair).

Output: data/stock_<code>_qfq_final.csv (日期, 收盘, 成交额).
Summary: logs/price_build_summary.json (mode/scale/flags per code).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

CUTOFF = pd.Timestamp("2021-01-01")

# Manual corporate-action repairs where BOTH vendors' qfq factor tables
# miss an event (verified case by case; a real trading day cannot halve a
# STAR stock, which has a 20% daily limit):
# 688615 合合信息: 2-for-1 ex-date 2024-10-09 (raw 350.00 -> 175.11,
# ratio 0.5003; both vendors' qfq halve too; no fhps scheme on that date).
# Halve the pre-ex segment so the series is continuous.
MANUAL_FIXES = {"688615": (pd.Timestamp("2024-10-09"), 0.5)}


def main():
    codes = pd.read_csv(DATA / "cons_csi800_current.csv",
                        encoding="utf-8-sig")["成分券代码"].astype(str).str.zfill(6).tolist()
    prefer = set(json.load(open(ROOT / "logs" / "vendor_check.json"))["prefer_sina"])
    summary = {}
    for code in codes:
        tx_p = DATA / f"stock_{code}_tx_qfq.csv"
        si_p = DATA / f"stock_{code}_sina_qfq.csv"
        tx = pd.read_csv(tx_p, encoding="utf-8-sig") if tx_p.exists() else None
        si = pd.read_csv(si_p, encoding="utf-8-sig") if si_p.exists() else None
        if tx is None:
            summary[code] = {"mode": "MISSING_TX"}
            continue
        tx["date"] = pd.to_datetime(tx["日期"])
        tx = tx.sort_values("date").drop_duplicates("date").set_index("date")
        tx21 = tx[tx.index >= CUTOFF]
        if si is not None:
            si["date"] = pd.to_datetime(si["date"])
            si = si.sort_values("date").drop_duplicates("date").set_index("date")
            si = si.rename(columns={"close": "收盘", "amount": "成交额"})
        mode, scale, flag = "tx", 1.0, ""
        if si is None:
            mode = "tx"  # no Sina cross-check (689009)
            final = tx[["收盘", "成交额"]].copy()
        elif code in prefer:
            mode = "sina"
            final = si[["收盘", "成交额"]].copy()
        elif (tx21["收盘"] <= 0).any():
            mode = "sina"
            flag = "tx_nonpositive_2021plus"
            final = si[["收盘", "成交额"]].copy()
        elif len(si[si.index < CUTOFF]) == 0:
            mode = "tx"  # listed 2021+, nothing to repair
            final = tx[["收盘", "成交额"]].copy()
        else:
            # splice: Sina pre-2021 re-based to the TX anchor
            common = tx21.index.intersection(si.index)
            ov = [d for d in sorted(common) if d < pd.Timestamp("2021-02-01")][:20]
            ratios = (tx21.loc[ov, "收盘"] / si.loc[ov, "收盘"]).dropna()
            scale = float(ratios.median())
            disp = float(ratios.std() / ratios.mean()) if len(ratios) > 1 else 0.0
            if disp > 0.01 or not np.isfinite(scale) or scale <= 0:
                mode, flag = "sina", f"overlap_dispersion_{disp:.4f}"
                final = si[["收盘", "成交额"]].copy()
            else:
                mode = "splice"
                pre = si[si.index < CUTOFF][["收盘", "成交额"]].copy()
                pre["收盘"] = pre["收盘"] * scale
                post = tx21[["收盘", "成交额"]].copy()
                final = pd.concat([pre, post]).sort_index()
        final = final[final["收盘"] > 0]
        manual_flag = ""
        if code in MANUAL_FIXES:
            ex_date, mult = MANUAL_FIXES[code]
            final.loc[final.index < ex_date, "收盘"] *= mult
            # NB: 成交额 is NOT scaled (split halves price, doubles shares,
            # traded yuan amount is unchanged).
            manual_flag = "manual_fix_2for1"
        final = final.reset_index().rename(columns={"date": "日期"})
        final["日期"] = final["日期"].dt.strftime("%Y-%m-%d")
        final.to_csv(DATA / f"stock_{code}_qfq_final.csv", index=False,
                     encoding="utf-8-sig")
        summary[code] = {"mode": mode, "scale": round(scale, 4),
                         "flag": ";".join(x for x in [flag, manual_flag] if x),
                         "rows": len(final),
                         "start": final["日期"].iloc[0],
                         "end": final["日期"].iloc[-1]}
    from collections import Counter
    print(Counter(v["mode"] for v in summary.values()))
    flagged = {c: v for c, v in summary.items() if v.get("flag")}
    print("flagged:", flagged)
    json.dump(summary, open(ROOT / "logs" / "price_build_summary.json", "w"),
              ensure_ascii=False, indent=1)
    print("WROTE", len(summary), "final price files")


if __name__ == "__main__":
    main()
