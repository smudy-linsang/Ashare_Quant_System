"""Stage-1 data validation probe for the A-share quant system.
Runs each akshare call, records success/failure, date range, row counts,
columns and missing rates, and saves sample CSVs under ../data/.
Usage: ~/workspace/quant-system/venv/bin/python src/validate_data.py
"""
import json, sys, time, traceback
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DATA.mkdir(parents=True, exist_ok=True)
LOG = ROOT / "logs" / "validation_run.log"
LOG.parent.mkdir(parents=True, exist_ok=True)

import akshare as ak

results = {}


def rec(name, ok, **kw):
    results[name] = {"ok": ok, **kw}
    line = f"[{name}] ok={ok} " + json.dumps(kw, ensure_ascii=False, default=str)
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def safe(name, fn, save=None, sleep=2):
    try:
        df = fn()
        if df is None:
            rec(name, False, error="returned None")
            return None
        if isinstance(df, pd.DataFrame) and df.empty:
            rec(name, False, error="empty DataFrame")
            return df
        info = {"rows": len(df), "cols": list(df.columns)[:40]}
        if isinstance(df, pd.DataFrame) and "日期" in df.columns:
            s = pd.to_datetime(df["日期"], errors="coerce")
            info["earliest"] = str(s.min().date()) if s.notna().any() else None
            info["latest"] = str(s.max().date()) if s.notna().any() else None
            info["missing_pct"] = {
                c: round(float(df[c].isna().mean()), 4) for c in df.columns
            }
        rec(name, True, **info)
        if save:
            df.to_csv(DATA / save, index=False, encoding="utf-8-sig")
        return df
    except Exception as e:  # noqa: BLE001
        rec(name, False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-600:])
        return None
    finally:
        time.sleep(sleep)


def main():
    print(f"akshare {ak.__version__}  pandas {pd.__version__}", flush=True)

    # 1. Index daily history
    for code, label in [
        ("000300", "csi300"), ("000905", "csi500"), ("000906", "csi800"),
        ("000922", "csi_dividend"), ("000985", "csi_all"),
    ]:
        safe(f"index_{label}", lambda c=code: ak.index_zh_a_hist(symbol=c, period="daily"),
             save=f"index_{label}_daily.csv", sleep=3)

    # Total-return variant attempt: H-prefixed code used by some vendors
    safe("index_csi300_total_return_H000300",
         lambda: ak.index_zh_a_hist(symbol="H000300", period="daily"), sleep=3)

    # 2. Constituents (current)
    for code, label in [("000300", "csi300"), ("000905", "csi500"), ("000906", "csi800")]:
        safe(f"cons_{label}", lambda c=code: ak.index_stock_cons_csindex(symbol=c),
             save=f"cons_{label}_current.csv", sleep=3)

    # 2b. Historical constituents: probe candidate functions
    for fname in ["index_stock_hist_csindex", "index_stock_cons_weight_csindex"]:
        fn = getattr(ak, fname, None)
        rec(f"hasattr_{fname}", fn is not None)
    try:
        df = ak.index_stock_cons_weight_csindex(symbol="000300")
        rec("cons_weight_csi300", True, rows=len(df), cols=list(df.columns)[:20])
        df.to_csv(DATA / "cons_csi300_weight.csv", index=False, encoding="utf-8-sig")
    except Exception as e:  # noqa: BLE001
        rec("cons_weight_csi300", False, error=f"{type(e).__name__}: {e}")
    time.sleep(2)

    # 3. Individual stocks: qfq / hfq / no-adjust, plus a delisted name
    for code, label in [("600519", "gzmt"), ("000001", "payh"), ("300750", "catl")]:
        for adj in ["qfq", "hfq", ""]:
            safe(f"stock_{label}_{adj or 'none'}",
                 lambda c=code, a=adj: ak.stock_zh_a_hist(
                     symbol=c, period="daily", start_date="20200101",
                     end_date="20261202", adjust=a),
                 save=f"stock_{label}_{adj or 'none'}.csv" if adj == "qfq" else None,
                 sleep=3)
    # Delisted: Leshi 300104 (delisted 2020-07), Kangdexin 002450 (delisted 2021-04)
    for code, label in [("300104", "leshi_delisted"), ("002450", "kangdexin_delisted")]:
        safe(f"stock_{label}",
             lambda c=code: ak.stock_zh_a_hist(
                 symbol=c, period="daily", start_date="20180101",
                 end_date="20261202", adjust="qfq"),
             save=f"stock_{label}.csv", sleep=3)

    # 4. Financials / valuation
    safe("indicator_lg_600519",
         lambda: ak.stock_a_indicator_lg(symbol="600519"),
         save="indicator_lg_600519.csv", sleep=3)
    safe("fin_analysis_600519",
         lambda: ak.stock_financial_analysis_indicator(symbol="600519"),
         save="fin_analysis_600519.csv", sleep=3)
    safe("indicator_lg_300104_delisted",
         lambda: ak.stock_a_indicator_lg(symbol="300104"), sleep=3)

    (ROOT / "logs" / "validation_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
