"""Stage-1 probe round 2: renamed akshare 1.20.73 interfaces.
index_zh_a_hist -> index_zh_hist_em ; stock_zh_a_hist -> stock_zh_a_hist_em
"""
import json, time, traceback
from pathlib import Path
import pandas as pd
import akshare as ak

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
LOG = ROOT / "logs" / "validation_run2.log"
results = {}


def rec(name, ok, **kw):
    results[name] = {"ok": ok, **kw}
    line = f"[{name}] ok={ok} " + json.dumps(kw, ensure_ascii=False, default=str)
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def safe(name, fn, save=None, sleep=3):
    try:
        df = fn()
        if df is None or (isinstance(df, pd.DataFrame) and df.empty):
            rec(name, False, error="empty/None")
            return None
        info = {"rows": len(df), "cols": list(df.columns)[:40]}
        if isinstance(df, pd.DataFrame) and "日期" in df.columns:
            s = pd.to_datetime(df["日期"], errors="coerce")
            info["earliest"] = str(s.min().date()) if s.notna().any() else None
            info["latest"] = str(s.max().date()) if s.notna().any() else None
            info["missing_pct"] = {c: round(float(df[c].isna().mean()), 4)
                                   for c in df.columns if df[c].isna().any()}
        rec(name, True, **info)
        if save:
            df.to_csv(DATA / save, index=False, encoding="utf-8-sig")
        return df
    except Exception as e:  # noqa: BLE001
        rec(name, False, error=f"{type(e).__name__}: {e}")
        return None
    finally:
        time.sleep(sleep)


def main():
    print(f"akshare {ak.__version__}", flush=True)
    for code, label in [("000300", "csi300"), ("000905", "csi500"), ("000906", "csi800"),
                        ("000922", "csi_dividend"), ("000985", "csi_all")]:
        safe(f"index_{label}", lambda c=code: ak.index_zh_hist_em(symbol=c, period="daily"),
             save=f"index_{label}_daily.csv")
    safe("index_csi300_tr_H000300",
         lambda: ak.index_zh_hist_em(symbol="H000300", period="daily"))
    safe("index_csi300_tr_000300H",
         lambda: ak.index_zh_hist_em(symbol="000300H", period="daily"))

    for code, label in [("600519", "gzmt"), ("000001", "payh"), ("300750", "catl")]:
        for adj in ["qfq", "hfq", ""]:
            safe(f"stock_{label}_{adj or 'none'}",
                 lambda c=code, a=adj: ak.stock_zh_a_hist_em(
                     symbol=c, period="daily", start_date="20200101",
                     end_date="20261202", adjust=a),
                 save=f"stock_{label}_{adj or 'none'}.csv" if adj == "qfq" else None)
    for code, label in [("300104", "leshi_delisted"), ("002450", "kangdexin_delisted")]:
        safe(f"stock_{label}",
             lambda c=code: ak.stock_zh_a_hist_em(
                 symbol=c, period="daily", start_date="20180101",
                 end_date="20261202", adjust="qfq"),
             save=f"stock_{label}.csv")

    for name in ["沪深300", "中证500", "中证800"]:
        safe(f"index_pe_{name}", lambda n=name: ak.stock_index_pe_lg(symbol=n),
             save=f"index_pe_{name}.csv")
    safe("fin_em_600519",
         lambda: ak.stock_financial_analysis_indicator_em(symbol="600519.SH"),
         save="fin_em_600519.csv")
    safe("index_cons_sina_000300", lambda: ak.index_stock_cons(symbol="000300"))
    # dividend yield search target
    for q in ["股息率", "分红"]:
        try:
            r = ak.search(q)
            rec(f"search_{q}", True, hits=list(r["接口名"].head(8)))
        except Exception as e:  # noqa: BLE001
            rec(f"search_{q}", False, error=str(e))

    (ROOT / "logs" / "validation_results2.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
