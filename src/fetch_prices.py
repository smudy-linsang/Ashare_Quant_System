"""Stage-3 bulk fetch: CSI300 prices (Eastmoney push2) + dividend plans + spot + bond index.
Resumable via disk cache; per-stock try/except so one failure never kills the run.
EM push2 is rate-limited: starts after a 420s cooldown, data_fetch enforces a 20s gap
and exponential backoff on RateLimit. Expected wall time ~2h for 300 stocks.
Progress: logs/fetch_prices_progress.json + logs/fetch_prices.log
"""
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from data_fetch import (
    get_dividend_plans,
    get_index_daily,
    get_stock_daily,
)

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "logs" / "fetch_prices.log"
PROG = ROOT / "logs" / "fetch_prices_progress.json"

logging.basicConfig(filename=str(LOG), level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s", force=True)
log = logging.getLogger(__name__)
log.addHandler(logging.StreamHandler(sys.stdout))


def save_progress(done, failed, stage):
    PROG.write_text(json.dumps({"stage": stage, "done": done, "failed": failed,
                                "n_done": len(done), "n_failed": len(failed)},
                               ensure_ascii=False), encoding="utf-8")


def main():
    codes = pd.read_csv(ROOT / "data" / "cons_csi300_current.csv",
                        encoding="utf-8-sig")["成分券代码"].astype(str).str.zfill(6).tolist()
    log.info("universe: %d codes", len(codes))
    log.info("cooling down 420s after earlier EM rate-limit...")
    time.sleep(420)
    done, failed = [], []
    for i, code in enumerate(codes):
        cache = ROOT / "data" / f"stock_{code}_qfq.csv"
        if cache.exists():
            try:
                if len(pd.read_csv(cache, encoding="utf-8-sig")) >= 1000:
                    done.append(code)
                    continue
            except Exception:
                pass
        try:
            df = get_stock_daily(code, start="20210101", end="20261130", adjust="qfq")
            log.info("[%d/%d] %s OK %d rows", i + 1, len(codes), code, len(df))
            done.append(code)
        except Exception as e:
            log.warning("[%d/%d] %s FAIL %s", i + 1, len(codes), code, e)
            failed.append(code)
            if "RateLimit" in type(e).__name__ or "限流" in str(e):
                log.info("rate-limit suspected; sleeping 600s")
                time.sleep(600)
        if (i + 1) % 10 == 0:
            save_progress(done, failed, "prices")
    save_progress(done, failed, "prices")
    log.info("prices done: %d ok, %d failed", len(done), len(failed))

    # Dividend plans (whole market per report date; 5 calls, EM-throttled inside _fetch)
    for d in ["20211231", "20221231", "20231231", "20241231", "20251231"]:
        try:
            df = get_dividend_plans(d)
            log.info("fhps %s OK %d rows", d, len(df))
        except Exception as e:
            log.warning("fhps %s FAIL %s", d, e)
    save_progress(done, failed, "dividends")

    # Spot snapshot (industry map + current PE/PB reference) — one call, may be rate-limited
    try:
        import akshare as ak
        df = ak.stock_zh_a_spot_em()
        df.to_csv(ROOT / "data" / "spot_em.csv", index=False, encoding="utf-8-sig")
        log.info("spot_em OK %d rows cols=%s", len(df), list(df.columns)[:10])
    except Exception as e:
        log.warning("spot_em FAIL %s", e)
    # Bond index proxy: 上证国债指数 000012 (price index; coupon not reinvested — disclosed)
    try:
        df = get_index_daily("000012")
        log.info("bond 000012 OK %d rows", len(df))
    except Exception as e:
        log.warning("bond 000012 FAIL %s", e)
    save_progress(done, failed, "done")
    log.info("ALL DONE: %d prices ok, %d failed: %s", len(done), len(failed), failed)


if __name__ == "__main__":
    main()
