"""Fetch TX + Sina qfq prices for the 748 union codes that have no price
file yet (v1.2 price-coverage补全, plan §2.1).

Same formats / same vendors as src/fetch_prices_tx.py and
src/fetch_sina_qfq.py; only the universe differs (logs/missing_price_codes.txt
instead of the current CSI800 snapshot). Resumable: a code is skipped when
its cache file already covers the requested start.
Usage:
  python src/fetch_prices_missing.py --source tx --worker 0 --workers 6
  python src/fetch_prices_missing.py --source sina --worker 0 --workers 4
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


def fetch_tx(code, start, end):
    df = ak.stock_zh_a_hist_tx(
        symbol=("sh" if code.startswith("6") else "sz") + code,
        start_date=start, end_date=end, adjust="qfq")
    return pd.DataFrame({
        "日期": pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d"),
        "股票代码": code, "开盘": df["open"], "收盘": df["close"],
        "最高": df["high"], "最低": df["low"], "成交量": df["volume"],
        "成交额": df["amount"], "换手率": df["turnover"],
    })


def fetch_sina(code, start, end):
    mkt = "sh" if code.startswith("6") else "sz"
    return ak.stock_zh_a_hist_sina(symbol=mkt + code, start_date=start,
                                   end_date=end, adjust="qfq")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=["tx", "sina"])
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--start", default="20150101")
    ap.add_argument("--end", default="20261130")
    args = ap.parse_args()
    log = logging.getLogger(f"miss-{args.source}{args.worker}")
    logging.basicConfig(
        filename=str(ROOT / "logs" / f"fetch_missing_{args.source}_w{args.worker}.log"),
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s", force=True)
    log.addHandler(logging.StreamHandler(sys.stdout))
    codes = Path(ROOT / "logs" / "missing_price_codes.txt").read_text().split()
    mine = codes[args.worker::args.workers]
    start_dt = pd.to_datetime(args.start)
    done, failed = [], []
    for i, code in enumerate(mine):
        suffix = "tx_qfq" if args.source == "tx" else "sina_qfq"
        cache = ROOT / "data" / f"stock_{code}_{suffix}.csv"
        if cache.exists():
            try:
                old = pd.read_csv(cache, encoding="utf-8-sig")
                dcol = "日期" if args.source == "tx" else "date"
                mind = pd.to_datetime(old[dcol]).min()
                if len(old) >= 1000 and mind <= start_dt + pd.Timedelta(days=180):
                    done.append(code)
                    continue
            except Exception:
                pass
        ok = False
        for attempt in range(3):
            try:
                df = (fetch_tx(code, args.start, args.end)
                      if args.source == "tx" else fetch_sina(code, args.start, args.end))
                if len(df) < 200:
                    raise ValueError(f"only {len(df)} rows")
                df.to_csv(cache, index=False, encoding="utf-8-sig")
                log.info("[%d/%d] %s OK %d rows", i + 1, len(mine), code, len(df))
                done.append(code)
                ok = True
                break
            except Exception as e:
                log.warning("[%d/%d] %s attempt %d FAIL %s", i + 1, len(mine),
                            code, attempt + 1, str(e)[:200])
                time.sleep(20 * (attempt + 1))
        if not ok:
            failed.append(code)
        time.sleep(3)
        if (i + 1) % 20 == 0:
            (ROOT / "logs" / f"fetch_missing_{args.source}_w{args.worker}_progress.json").write_text(
                json.dumps({"done": done, "failed": failed}, ensure_ascii=False),
                encoding="utf-8")
    log.info("WORKER %d DONE: %d ok, %d failed: %s", args.worker, len(done),
             len(failed), failed)


if __name__ == "__main__":
    main()
