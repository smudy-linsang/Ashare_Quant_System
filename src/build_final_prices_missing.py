"""Build final qfq price files for the 748 union codes that had no price
file (v1.2 price-coverage补全, plan §2.1).

Same splice logic as src/build_final_prices.py, applied to the missing
codes only (logs/missing_price_codes.txt):
- vendor check per code: TX/Sina year-end close dev > 15% -> Sina whole
  window; TX non-positive in 2021+ -> Sina whole window;
- otherwise Sina pre-2021 re-based to the TX anchor (median TX/Sina ratio
  over the first 20 common trading days of 2021; dispersion > 1% -> Sina);
- no Sina file or listed 2021+ -> TX as-is.
Output: data/stock_<code>_qfq_final.csv (日期, 收盘, 成交额).
Summary: logs/price_build_missing_summary.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CUTOFF = pd.Timestamp("2021-01-01")
MANUAL_FIXES = {"688615": (pd.Timestamp("2024-10-09"), 0.5)}


def vendor_dev(tx, si):
    worst, worst_y = 0.0, None
    for y in range(2015, 2027):
        try:
            a = tx.loc[tx.index.year == y, "收盘"].iloc[-1]
            b = si.loc[si.index.year == y, "收盘"].iloc[-1]
        except Exception:
            continue
        if pd.notna(a) and pd.notna(b) and b > 0:
            dev = abs(a / b - 1)
            if dev > worst:
                worst, worst_y = dev, y
    return worst, worst_y


def main():
    codes = Path(ROOT / "logs" / "missing_price_codes.txt").read_text().split()
    summary = {}
    for code in codes:
        tx_p = DATA / f"stock_{code}_tx_qfq.csv"
        si_p = DATA / f"stock_{code}_sina_qfq.csv"
        tx = pd.read_csv(tx_p, encoding="utf-8-sig") if tx_p.exists() else None
        si = pd.read_csv(si_p, encoding="utf-8-sig") if si_p.exists() else None
        if tx is None and si is None:
            summary[code] = {"mode": "MISSING_BOTH"}
            continue
        if tx is not None:
            tx["date"] = pd.to_datetime(tx["日期"])
            tx = tx.sort_values("date").drop_duplicates("date").set_index("date")
        if si is not None:
            si["date"] = pd.to_datetime(si["date"])
            si = si.sort_values("date").drop_duplicates("date").set_index("date")
            si = si.rename(columns={"close": "收盘", "amount": "成交额"})
        mode, scale, flag = "tx", 1.0, ""
        if tx is None:
            mode, final = "sina", si[["收盘", "成交额"]].copy()
        elif si is None:
            mode, final = "tx", tx[["收盘", "成交额"]].copy()
        else:
            tx21 = tx[tx.index >= CUTOFF]
            dev, dev_y = vendor_dev(tx21, si)
            if dev > 0.15:
                mode, flag = "sina", f"vendor_dev_{dev:.2f}_at_{dev_y}"
                final = si[["收盘", "成交额"]].copy()
            elif (tx21["收盘"] <= 0).any():
                mode, flag = "sina", "tx_nonpositive_2021plus"
                final = si[["收盘", "成交额"]].copy()
            elif len(si[si.index < CUTOFF]) == 0:
                mode, final = "tx", tx[["收盘", "成交额"]].copy()
            else:
                common = tx21.index.intersection(si.index)
                ov = [d for d in sorted(common)
                      if d < pd.Timestamp("2021-02-01")][:20]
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
    json.dump(summary, open(ROOT / "logs" / "price_build_missing_summary.json", "w"),
              ensure_ascii=False, indent=1)
    print("WROTE", len(summary), "final price files")


if __name__ == "__main__":
    main()
