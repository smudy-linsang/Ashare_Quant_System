"""Bulk fetch: Sina raw (unadjusted) daily history, CSI800, 2015-2026.

Two purposes:
1. QFQ cross-check: TX qfq is corrupt for a few names (600066: TX qfq/raw
   0.13 vs Sina 0.72 in 2022; 600188/000408: negative TX prints in early
   2021). Most other flagged names (e.g. BYD 002594 at 0.32) show the SAME
   low ratio in both vendors — a real bonus-issue adjustment, not a bug —
   so the guard must compare vendors, not use an absolute threshold alone.
   Sina qfq is the repair source where TX is corrupt (verified clean:
   max single-day |log ret| <= 0.22, smooth qfq/raw path).
2. Market-cap screen: Sina raw close x outstanding_share gives total market
   cap history, so the design §1.2 total-cap >= CNY 5bn screen becomes
   enforceable (free-float cap still unavailable — disclosed).
Sina is fast (~5 s/stock) and showed no throttling. Resumable via cache
(skip only when the cached file already covers the requested start).
Usage: python src/fetch_sina_raw.py --worker 0 --workers 4
       [--universe csi800] [--start 2015-01-01]
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import akshare as ak
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--universe", default="csi800")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--end", default="2026-11-30")
    args = ap.parse_args()
    log = logging.getLogger(f"sina{args.worker}")
    logging.basicConfig(filename=str(ROOT / "logs" / f"fetch_sina800_w{args.worker}.log"),
                        level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", force=True)
    log.addHandler(logging.StreamHandler(sys.stdout))
    cons_file = {"csi300": "cons_csi300_current.csv",
                 "csi800": "cons_csi800_current.csv"}[args.universe]
    codes = pd.read_csv(ROOT / "data" / cons_file,
                        encoding="utf-8-sig")["成分券代码"].astype(str).str.zfill(6).tolist()
    mine = codes[args.worker::args.workers]
    start_dt = pd.to_datetime(args.start)
    done, failed = [], []
    for i, code in enumerate(mine):
        cache = ROOT / "data" / f"stock_{code}_sina_raw.csv"
        if cache.exists():
            try:
                old = pd.read_csv(cache, encoding="utf-8-sig")
                mind = pd.to_datetime(old["date"]).min()
                if len(old) >= 1000 and mind <= start_dt + pd.Timedelta(days=180):
                    done.append(code)
                    continue
            except Exception:
                pass
        mkt = "sh" if code.startswith("6") else "sz"
        ok = False
        for attempt in range(3):
            try:
                df = ak.stock_zh_a_hist_sina(symbol=mkt + code,
                                             start_date=args.start,
                                             end_date=args.end, adjust="")
                if len(df) < 200:
                    raise ValueError(f"only {len(df)} rows")
                df.to_csv(cache, index=False, encoding="utf-8-sig")
                log.info("[%d/%d] %s OK %d rows", i + 1, len(mine), code, len(df))
                done.append(code)
                ok = True
                break
            except Exception as e:
                log.warning("[%d/%d] %s attempt %d FAIL %s", i + 1, len(mine),
                            code, attempt + 1, str(e)[:150])
                time.sleep(20 * (attempt + 1))
        if not ok:
            failed.append(code)
        time.sleep(3)
        if (i + 1) % 20 == 0:
            (ROOT / "logs" / f"fetch_sina800_w{args.worker}_progress.json").write_text(
                json.dumps({"done": done, "failed": failed}, ensure_ascii=False),
                encoding="utf-8")
    log.info("WORKER %d DONE: %d ok, %d failed: %s", args.worker, len(done),
             len(failed), failed)


if __name__ == "__main__":
    main()
