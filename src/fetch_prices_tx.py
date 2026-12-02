"""Bulk price fetch via Tencent (qfq), CSI800 full window 2015-2026.

Why Tencent: Eastmoney push2 is in extended rate-limit penalty (one success
per ~6 min after repeated triggers on 2026-12-02); TX qfq closes were verified
to match EM qfq EXACTLY for 600519 (max diff 0.0000 over 1431 rows) and row
counts matched for 000001/300750 in stage 1. Do NOT switch to Eastmoney.
Measured throughput (2026-12-02): ~4-5 s/stock for 3 two-year chunks
(2021-2026); 6 chunks for 2015-2026 => ~9-10 s/stock. 6 parallel workers
=> 800 stocks in ~25 min wall. Each stock is written to disk immediately
(per-stock cache) and skipped on resume when its file already covers the
requested start date (breakpoint resume).
Files: data/stock_<code>_tx_qfq.csv, EM-compatible columns
(日期/股票代码/收盘/成交额...). The factor loader prefers EM files, then
Sina qfq (repair source for TX-broken names), then these.
Usage: python src/fetch_prices_tx.py --worker 0 --workers 6
       [--universe csi800] [--start 20150101] [--end 20261130]
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import akshare as ak
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def tx_symbol(code: str) -> str:
    return ("sh" if code.startswith("6") else "sz") + code


def fetch_one(code: str, start: str, end: str) -> pd.DataFrame:
    df = ak.stock_zh_a_hist_tx(symbol=tx_symbol(code), start_date=start,
                               end_date=end, adjust="qfq")
    out = pd.DataFrame({
        "日期": pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d"),
        "股票代码": code,
        "开盘": df["open"], "收盘": df["close"], "最高": df["high"],
        "最低": df["low"], "成交量": df["volume"], "成交额": df["amount"],
        "换手率": df["turnover"],
    })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--universe", default="csi800")
    ap.add_argument("--start", default="20150101")
    ap.add_argument("--end", default="20261130")
    args = ap.parse_args()
    log = logging.getLogger(f"tx{args.worker}")
    logging.basicConfig(
        filename=str(ROOT / "logs" / f"fetch_tx800_w{args.worker}.log"),
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s", force=True)
    log.addHandler(logging.StreamHandler(sys.stdout))
    cons_file = {"csi300": "cons_csi300_current.csv",
                 "csi800": "cons_csi800_current.csv"}[args.universe]
    codes = pd.read_csv(ROOT / "data" / cons_file,
                        encoding="utf-8-sig")["成分券代码"].astype(str).str.zfill(6).tolist()
    mine = codes[args.worker::args.workers]
    log.info("worker %d/%d universe=%s: %d codes, window %s..%s",
             args.worker, args.workers, args.universe, len(mine),
             args.start, args.end)
    start_dt = pd.to_datetime(args.start)
    done, failed = [], []
    for i, code in enumerate(mine):
        cache = ROOT / "data" / f"stock_{code}_tx_qfq.csv"
        if cache.exists():
            try:
                old = pd.read_csv(cache, encoding="utf-8-sig")
                mind = pd.to_datetime(old["日期"]).min()
                if len(old) >= 1000 and mind <= start_dt + pd.Timedelta(days=180):
                    done.append(code)
                    continue
                log.info("[%d/%d] %s cached file only covers from %s; refetching full window",
                         i + 1, len(mine), code, mind.date())
            except Exception:
                pass
        ok = False
        for attempt in range(3):
            try:
                df = fetch_one(code, args.start, args.end)
                if len(df) < 200:
                    raise ValueError(f"only {len(df)} rows")
                df.to_csv(cache, index=False, encoding="utf-8-sig")
                log.info("[%d/%d] %s OK %d rows %s..%s", i + 1, len(mine), code,
                         len(df), df["日期"].iloc[0], df["日期"].iloc[-1])
                done.append(code)
                ok = True
                break
            except Exception as e:
                log.warning("[%d/%d] %s attempt %d FAIL %s", i + 1, len(mine),
                            code, attempt + 1, str(e)[:200])
                time.sleep(30 * (attempt + 1))
        if not ok:
            failed.append(code)
        time.sleep(5)
        if (i + 1) % 10 == 0:
            (ROOT / "logs" / f"fetch_tx800_w{args.worker}_progress.json").write_text(
                json.dumps({"done": done, "failed": failed}, ensure_ascii=False),
                encoding="utf-8")
    log.info("WORKER %d DONE: %d ok, %d failed: %s", args.worker, len(done),
             len(failed), failed)


if __name__ == "__main__":
    main()
