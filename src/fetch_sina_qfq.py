"""Bulk fetch: Sina qfq (forward-adjusted) daily history, CSI800, 2015-2026.

Purpose: second vendor for the qfq cross-check. TX qfq and Sina qfq are
independent adjustment computations; where they agree, the series is
trusted. Where they disagree by >15% at a year-end (or TX prints negative
closes), the stock is sourced from Sina qfq instead (see
factors.qfq_vendor_check). Sina qfq was verified clean on the 26 flagged
names (max single-day |log ret| <= 0.22, smooth qfq/raw path); its known
deviation vs EM/TX is ~0.5%/month on 600519, far smaller than a corrupt
TX factor (up to 3x).
Sina is fast (~5 s/stock), no throttling observed. Resumable via cache
(skip only when the cached file already covers the requested start).
Usage: python src/fetch_sina_qfq.py --worker 0 --workers 4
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
    log = logging.getLogger(f"sinaq{args.worker}")
    logging.basicConfig(filename=str(ROOT / "logs" / f"fetch_sinaq800_w{args.worker}.log"),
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
        cache = ROOT / "data" / f"stock_{code}_sina_qfq.csv"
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
                                             end_date=args.end, adjust="qfq")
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
            (ROOT / "logs" / f"fetch_sinaq800_w{args.worker}_progress.json").write_text(
                json.dumps({"done": done, "failed": failed}, ensure_ascii=False),
                encoding="utf-8")
    log.info("WORKER %d DONE: %d ok, %d failed: %s", args.worker, len(done),
             len(failed), failed)


if __name__ == "__main__":
    main()
