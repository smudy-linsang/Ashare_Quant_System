"""Mop-up retry for the 6 TX stocks that failed in the 10:27 timeout wave."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_prices_tx import fetch_one
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
codes = ["601865", "601869", "601939", "601988", "601995", "603087"]
for code in codes:
    cache = ROOT / "data" / f"stock_{code}_tx_qfq.csv"
    ok = False
    for attempt in range(3):
        try:
            df = fetch_one(code, "20150101", "20261130")
            assert len(df) >= 200, f"only {len(df)} rows"
            df.to_csv(cache, index=False, encoding="utf-8-sig")
            print(f"{code} OK {len(df)} rows {df['日期'].iloc[0]}..{df['日期'].iloc[-1]}", flush=True)
            ok = True
            break
        except Exception as e:
            print(f"{code} attempt {attempt+1} FAIL {str(e)[:150]}", flush=True)
            time.sleep(30 * (attempt + 1))
    if not ok:
        print(f"{code} FINAL FAIL", flush=True)
    time.sleep(5)
print("MOP-UP DONE", flush=True)
