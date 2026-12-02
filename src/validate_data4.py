"""Stage-1 probe round 4: Tencent source ONLY (Eastmoney still banned,
legulegu unreachable). Fills index history + delisted + sample stocks."""
import json, time
from pathlib import Path
import pandas as pd
import akshare as ak

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
LOG = ROOT / "logs" / "validation_run4.log"
results = {}


def rec(name, ok, **kw):
    results[name] = {"ok": ok, **kw}
    line = f"[{name}] ok={ok} " + json.dumps(kw, ensure_ascii=False, default=str)
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def safe(name, fn, save=None, sleep=15):
    try:
        df = fn()
        if df is None or (isinstance(df, pd.DataFrame) and df.empty):
            rec(name, False, error="empty/None")
            return None
        info = {"rows": len(df)}
        if isinstance(df, pd.DataFrame) and "date" in df.columns:
            info["earliest"] = str(df["date"].min())
            info["latest"] = str(df["date"].max())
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
    print(f"akshare {ak.__version__} round4 (tencent only)", flush=True)
    for code, label in [("sh000905", "csi500"), ("sh000906", "csi800"),
                        ("sh000922", "csi_dividend"), ("sh000985", "csi_all")]:
        safe(f"tx_index_{label}",
             lambda c=code: ak.stock_zh_a_hist_tx(
                 symbol=c, start_date="20050101", end_date="20261202", adjust=""),
             save=f"index_{label}_daily_tx.csv")
    for code, label in [("sz002450", "kangdexin_delisted"),
                        ("sz000001", "payh"), ("sz300750", "catl")]:
        safe(f"tx_stock_{label}",
             lambda c=code: ak.stock_zh_a_hist_tx(
                 symbol=c, start_date="20180101" if "delisted" in label else "20200101",
                 end_date="20261202", adjust="qfq"),
             save=f"stock_{label}_tx.csv")
    (ROOT / "logs" / "validation_results4.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
