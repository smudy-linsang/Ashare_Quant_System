"""Stage-1 probe round 3 (slow, rate-limit aware).
Order: Tencent fallback first (different vendor), then ONE Eastmoney index
call; continue with EM only if it succeeds; abort EM after 2 rate limits.
Gaps: 45 s between EM calls.
"""
import json, time
from pathlib import Path
import pandas as pd
import akshare as ak

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
LOG = ROOT / "logs" / "validation_run3.log"
results = {}
em_rate_limits = 0


def rec(name, ok, **kw):
    results[name] = {"ok": ok, **kw}
    line = f"[{name}] ok={ok} " + json.dumps(kw, ensure_ascii=False, default=str)
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def safe(name, fn, save=None, sleep=45, em=False):
    global em_rate_limits
    if em and em_rate_limits >= 2:
        rec(name, False, error="skipped: EM rate-limit abort")
        return None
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
        if "RateLimit" in type(e).__name__ or "限流" in str(e):
            em_rate_limits += 1
        rec(name, False, error=f"{type(e).__name__}: {e}")
        return None
    finally:
        time.sleep(sleep)


def main():
    print(f"akshare {ak.__version__} round3", flush=True)
    # Tencent fallback (different vendor): index + delisted stock
    safe("tx_index_csi300", lambda: ak.stock_zh_a_hist_tx(
        symbol="sh000300", start_date="20050101", end_date="20261202", adjust=""),
        save="index_csi300_daily_tx.csv", sleep=10, em=False)
    safe("tx_delisted_leshi", lambda: ak.stock_zh_a_hist_tx(
        symbol="sz300104", start_date="20180101", end_date="20261202", adjust="qfq"),
        save="stock_leshi_delisted_tx.csv", sleep=10, em=False)
    # Eastmoney: one index first
    safe("index_csi300", lambda: ak.index_zh_hist_em(symbol="000300", period="daily"),
         save="index_csi300_daily.csv", em=True)
    if em_rate_limits == 0:
        for code, label in [("000905", "csi500"), ("000906", "csi800"),
                            ("000922", "csi_dividend"), ("000985", "csi_all")]:
            safe(f"index_{label}",
                 lambda c=code: ak.index_zh_hist_em(symbol=c, period="daily"),
                 save=f"index_{label}_daily.csv", em=True)
        for code, label in [("300104", "leshi_delisted"), ("002450", "kangdexin_delisted")]:
            safe(f"stock_{label}",
                 lambda c=code: ak.stock_zh_a_hist_em(
                     symbol=c, period="daily", start_date="20180101",
                     end_date="20261202", adjust="qfq"),
                 save=f"stock_{label}.csv", em=True)
        for code, label in [("000001", "payh"), ("300750", "catl")]:
            safe(f"stock_{label}_qfq",
                 lambda c=code: ak.stock_zh_a_hist_em(
                     symbol=c, period="daily", start_date="20200101",
                     end_date="20261202", adjust="qfq"),
                 save=f"stock_{label}_qfq.csv", em=True)
        safe("dividend_plans_20231231",
             lambda: ak.stock_fhps_em(date="20231231"),
             save="dividend_plans_20231231.csv", em=True)
    # legulegu (different host; timed out in round 2 — one retry each)
    safe("index_pe_csi300", lambda: ak.stock_index_pe_lg(symbol="沪深300"),
         save="index_pe_沪深300.csv", sleep=10, em=False)
    safe("market_gxl_sh", lambda: ak.stock_a_gxl_lg(symbol="上证A股"),
         save="market_gxl_sh.csv", sleep=10, em=False)

    (ROOT / "logs" / "validation_results3.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
