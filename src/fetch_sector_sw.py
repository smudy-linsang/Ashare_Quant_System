"""Fetch 申万一级 industry mapping for CSI300 names via Sina (no EM needed).

Sina's Market_Center.getHQNodes tree contains a 申万行业 subtree (31
first-level industries, node codes sw_*). For each node, getHQNodeData
returns its constituents (paginated, 80/page). Output:
  data/sector_sw.csv  (columns: 代码, 名称, 行业) — 申万一级, CURRENT mapping
  (industry is used for factor neutralisation + the 30% cap; the design
  wants point-in-time industries, which no free source provides — current
  mapping applied historically is disclosed in the report).
Resumable: per-industry raw files cached under data/sector_sw_raw/.
"""
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "sector_sw_raw"
RAW.mkdir(parents=True, exist_ok=True)
logging.basicConfig(filename=str(ROOT / "logs" / "fetch_sector_sw.log"),
                    level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s", force=True)
log = logging.getLogger(__name__)
log.addHandler(logging.StreamHandler(sys.stdout))

BASE = "http://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php"


def get_nodes():
    r = requests.get(f"{BASE}/Market_Center.getHQNodes", timeout=30)
    r.raise_for_status()
    tree = r.json()
    # tree: ["行情中心", [["A股", [["新浪行业", [...]], ["申万行业", [[name,"",code],...]], ...]]]]
    def walk(node):
        if isinstance(node, list):
            for item in node:
                yield from walk(item)
        elif isinstance(node, str):
            yield node
    # simpler: find the 申万行业 subtree by scanning the JSON text structure
    def find_sw(node):
        if isinstance(node, list):
            if len(node) >= 2 and node[0] == "申万行业":
                return node[1]
            for item in node:
                out = find_sw(item)
                if out is not None:
                    return out
        return None
    sw = find_sw(tree)
    return [(name, code) for name, _, code in sw]


def fetch_industry(name, code):
    cache = RAW / f"{code}.csv"
    if cache.exists():
        return pd.read_csv(cache, encoding="utf-8-sig")
    n = requests.get(f"{BASE}/Market_Center.getHQNodeStockCount",
                     params={"node": code}, timeout=30).json()
    pages = max(1, -(-int(n) // 80))
    frames = []
    for page in range(1, pages + 1):
        r = requests.get(f"{BASE}/Market_Center.getHQNodeData",
                         params={"page": page, "num": "80", "sort": "symbol",
                                 "asc": "1", "node": code, "symbol": "",
                                 "_s_r_a": "init"}, timeout=30)
        r.raise_for_status()
        frames.append(pd.DataFrame(r.json()))
        time.sleep(0.5)
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    df["class"] = name
    df.to_csv(cache, index=False, encoding="utf-8-sig")
    return df


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="csi800")
    args = ap.parse_args()
    cons_file = {"csi300": "cons_csi300_current.csv",
                 "csi800": "cons_csi800_current.csv"}[args.universe]
    codes = pd.read_csv(ROOT / "data" / cons_file,
                        encoding="utf-8-sig")["成分券代码"].astype(str).str.zfill(6).tolist()
    want = set(codes)
    industries = get_nodes()
    log.info("申万一级 industries: %d", len(industries))
    rows = []
    for name, code in industries:
        df = fetch_industry(name, code)
        log.info("%s (%s): %d rows", name, code, len(df))
        if df.empty or "symbol" not in df.columns:
            log.warning("%s: unexpected columns %s", name, list(df.columns)[:8])
            continue
        sub = df[df["symbol"].astype(str).str[2:].isin(want)]
        for _, r in sub.iterrows():
            rows.append({"代码": str(r["symbol"])[2:], "名称": r.get("name", ""),
                         "行业": name})
    out = pd.DataFrame(rows).drop_duplicates("代码")
    out.to_csv(ROOT / "data" / "sector_sw.csv", index=False, encoding="utf-8-sig")
    log.info("mapped %d/%d %s names to 申万一级", len(out), len(codes), args.universe)
    missing = want - set(out["代码"])
    if missing:
        log.warning("unmapped: %s", sorted(missing))


if __name__ == "__main__":
    main()
