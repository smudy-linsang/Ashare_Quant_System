"""Stage-3 bulk fetch: quarterly financials (Sina source, separate host from EM push2).
One call per stock returns full quarterly history (~15-25s each, paginated).
Resumable via disk cache. Expected wall time ~1.5-2h for 300 stocks.
Progress: logs/fetch_financials_progress.json + logs/fetch_financials.log
"""
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from data_fetch import get_financials

ROOT = Path(__file__).resolve().parent.parent
import os as _os
_SUFFIX = _os.environ.get("LOG_SUFFIX", "")
LOG = ROOT / "logs" / f"fetch_financials{_SUFFIX}.log"
PROG = ROOT / "logs" / f"fetch_financials{_SUFFIX}_progress.json"

logging.basicConfig(filename=str(LOG), level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s", force=True)
log = logging.getLogger(__name__)
log.addHandler(logging.StreamHandler(sys.stdout))


def save_progress(done, failed):
    PROG.write_text(json.dumps({"done": done, "failed": failed,
                                "n_done": len(done), "n_failed": len(failed)},
                               ensure_ascii=False), encoding="utf-8")


def main():
    import os
    universe = os.environ.get("UNIVERSE", "csi300")
    cons_file = {"csi300": "cons_csi300_current.csv",
                 "csi800": "cons_csi800_current.csv"}[universe]
    all_codes = pd.read_csv(ROOT / "data" / cons_file,
                            encoding="utf-8-sig")["成分券代码"].astype(str).str.zfill(6).tolist()
    start = int(os.environ.get("SLICE_START", "0"))
    end = int(os.environ.get("SLICE_END", str(len(all_codes))))
    codes = all_codes[start:end]
    log.info("universe %s slice [%d:%d]: %d codes", universe, start, end, len(codes))
    done, failed = [], []
    for i, code in enumerate(codes, start=start):
        cache = ROOT / "data" / f"fin_analysis_{code}.csv"
        if cache.exists():
            try:
                if len(pd.read_csv(cache, encoding="utf-8-sig")) >= 20:
                    done.append(code)
                    continue
            except Exception:
                pass
        try:
            df = get_financials(code)
            log.info("[%d/%d] %s OK %d rows", i + 1, len(all_codes), code, len(df))
            done.append(code)
        except Exception as e:
            log.warning("[%d/%d] %s FAIL %s", i + 1, len(all_codes), code, e)
            failed.append(code)
        if (i + 1) % 10 == 0:
            save_progress(done, failed)
        time.sleep(6)
    save_progress(done, failed)
    log.info("ALL DONE: %d ok, %d failed: %s", len(done), len(failed), failed)


if __name__ == "__main__":
    main()
