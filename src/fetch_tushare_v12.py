#!/usr/bin/env python3
"""v1.2 tushare 取数（一次直接用 token）。

token 只从 stdin 第一行读，绝不打印、不写日志、不落盘。
用法：
  printf '%s\n' "$TOKEN" | python3 src/fetch_tushare_v12.py --mode probe
  printf '%s\n' "$TOKEN" | python3 src/fetch_tushare_v12.py --mode all
模式：probe | constituents | indices | daily_basic | all
输出：data_tushare/constituents/YYYYMMDD.csv、union.csv、
      data_tushare/indices/<code>.csv、data_tushare/daily_basic/<ts_code>.csv
断点续跑：已存在的文件直接跳过。
"""
import argparse
import csv
import json
import os
import sys
import time
import urllib.request

API = "https://api.tushare.pro"
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "data_tushare")
START = "20150101"
END = "20261130"


def read_token():
    tok = sys.stdin.readline().strip()
    if not tok:
        print("ERROR: no token on stdin", file=sys.stderr)
        sys.exit(2)
    return tok


def post(token, api_name, params, fields, sleep=0.3, retries=5):
    body = json.dumps(
        {"api_name": api_name, "token": token, "params": params, "fields": fields}
    ).encode()
    for attempt in range(retries):
        req = urllib.request.Request(
            API, data=body, headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                resp = json.loads(r.read().decode())
        except Exception as e:  # noqa: BLE001 - network blip, retry
            print(
                f"WARN {api_name} network {type(e).__name__} attempt {attempt + 1}",
                file=sys.stderr,
            )
            time.sleep(2 * (attempt + 1))
            continue
        if resp.get("code") != 0:
            msg = str(resp.get("msg", ""))
            if "40101" in msg or "token" in msg.lower():
                print("ERROR: TOKEN_INVALID", file=sys.stderr)
                sys.exit(2)
            if "40204" in msg:
                # IP 数量超限：重试换不到新地址，只会白白消耗调用，
                # 立即停下，改用固定出口 IP 的环境重跑。
                print("ERROR: IP_LIMIT_40204 token 已用 IP 数超限，停止重试", file=sys.stderr)
                sys.exit(1)
            print(
                f"WARN {api_name} code={resp.get('code')} msg={msg} attempt {attempt + 1}",
                file=sys.stderr,
            )
            time.sleep(5 * (attempt + 1))
            continue
        data = resp.get("data", {})
        time.sleep(sleep)
        return data.get("fields", []), data.get("items", [])
    print(f"ERROR: {api_name} failed after {retries} attempts", file=sys.stderr)
    sys.exit(1)


def write_csv(path, fields, items):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(fields)
        w.writerows(items)


def month_end_trading_days(token):
    fields, items = post(
        token,
        "trade_cal",
        {"exchange": "SSE", "start_date": START, "end_date": END},
        "cal_date,is_open",
    )
    idx_date = fields.index("cal_date")
    idx_open = fields.index("is_open")
    by_month = {}
    for row in items:
        if str(row[idx_open]) != "1":
            continue
        d = str(row[idx_date])
        m = d[:6]
        if m < "201508" or m > "202611":
            continue
        if m not in by_month or d > by_month[m]:
            by_month[m] = d
    days = [by_month[m] for m in sorted(by_month)]
    print(f"[trade_cal] {len(days)} month-end trading days", flush=True)
    return days


def do_constituents(token):
    # v1.2-plan §0 修正（2026-12-03）：原脚本调 index_member_all（申万行业
    # 成分接口，ts_code 指个股）传指数代码 000905.SH，注定返回 0 行；
    # 改调 index_weight（指数成分和权重，字段 index_code/con_code/
    # trade_date/weight），指数代码 000906.SH（中证800；000905 是中证500）。
    # 每月一次调用：start_date=当月 1 日，end_date=当月最后一个交易日。
    outdir = os.path.join(OUT, "constituents")
    os.makedirs(outdir, exist_ok=True)
    days = month_end_trading_days(token)
    union = set()
    done = 0
    for d in days:
        path = os.path.join(outdir, f"{d}.csv")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                r = list(csv.reader(f))
            header = r[0] if r else []
            rows = [row for row in r[1:] if row]
            if rows and "con_code" in header:
                # 只有带数据行的旧文件才算已取完：只有表头的空文件
                # （2026-12-03 那 13 份就是这样落下的）必须重取，不能跳过。
                idx = header.index("con_code")
                for row in rows:
                    union.add(row[idx])
                done += 1
                continue
        month_start = d[:6] + "01"
        fields, items = post(
            token,
            "index_weight",
            {"index_code": "000906.SH", "start_date": month_start, "end_date": d},
            "index_code,con_code,trade_date,weight",
        )
        if not items:
            # 0 行不是“取完了”，是不正常：不落盘、不计入 done，
            # 直接停下，免得下次断点续跑把它当成已取过。
            print(f"ERROR: [constituents] {d} returned 0 rows, stop", file=sys.stderr)
            sys.exit(1)
        write_csv(path, fields, items)
        idx = fields.index("con_code")
        for row in items:
            union.add(row[idx])
        done += 1
        print(f"[constituents] {d} {len(items)} stocks", flush=True)
    with open(os.path.join(outdir, "union.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ts_code"])
        for code in sorted(union):
            w.writerow([code])
    print(f"[constituents] done {done} months, union {len(union)} stocks", flush=True)
    return sorted(union)


def do_indices(token):
    outdir = os.path.join(OUT, "indices")
    os.makedirs(outdir, exist_ok=True)
    fields, items = post(token, "index_basic", {"market": "CSI"}, "ts_code,name,market")
    idx_code = fields.index("ts_code")
    idx_name = fields.index("name")
    wanted = {}
    for row in items:
        name = str(row[idx_name])
        if "全收益" in name and "沪深300" in name:
            wanted["csi300_tr"] = str(row[idx_code])
        if "全收益" in name and "中证500" in name:
            wanted["csi500_tr"] = str(row[idx_code])
    # v1.2-plan §0：中证500全收益 = H00905.CSI（H+价格代码）；H00307 是错的。
    fallbacks = {"csi300_tr": "H00300.CSI", "csi500_tr": "H00905.CSI"}
    for key, fb in fallbacks.items():
        if key not in wanted:
            print(f"[indices] {key} not resolved by name, fallback {fb}", flush=True)
            wanted[key] = fb
    print(f"[indices] resolved {wanted}", flush=True)
    for key, code in wanted.items():
        path = os.path.join(outdir, f"{code}.csv")
        if os.path.exists(path):
            print(f"[indices] {code} cached, skip", flush=True)
            continue
        fields2, items2 = post(
            token,
            "index_daily",
            {"ts_code": code, "start_date": START, "end_date": END},
            "ts_code,trade_date,close,open,high,low,pre_close,change,pct_chg,vol,amount",
        )
        write_csv(path, fields2, items2)
        print(f"[indices] {code} {len(items2)} rows", flush=True)


def do_daily_basic(token, universe):
    outdir = os.path.join(OUT, "daily_basic")
    os.makedirs(outdir, exist_ok=True)
    fields_wanted = (
        "ts_code,trade_date,close,turnover_rate,pe,pe_ttm,pb,ps,ps_ttm,"
        "dv_ratio,dv_ttm,total_mv,circ_mv"
    )
    total = len(universe)
    for i, code in enumerate(universe, 1):
        path = os.path.join(outdir, f"{code}.csv")
        if os.path.exists(path):
            continue
        fields, items = post(
            token,
            "daily_basic",
            {"ts_code": code, "start_date": START, "end_date": END},
            fields_wanted,
        )
        write_csv(path, fields, items)
        if i % 50 == 0 or i == total:
            print(f"[daily_basic] {i}/{total} {code} {len(items)} rows", flush=True)
    print(f"[daily_basic] done {total} stocks", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True,
                    choices=["probe", "constituents", "indices", "daily_basic", "all"])
    args = ap.parse_args()
    token = read_token()
    if args.mode == "probe":
        fields, items = post(
            token,
            "index_daily",
            {"ts_code": "000300.SH", "start_date": "20261127", "end_date": "20261130"},
            "ts_code,trade_date,close",
        )
        print(f"PROBE_OK rows={len(items)}", flush=True)
        return
    universe = None
    if args.mode in ("constituents", "all"):
        universe = do_constituents(token)
    if args.mode in ("indices", "all"):
        do_indices(token)
    if args.mode in ("daily_basic", "all"):
        if universe is None:
            union_path = os.path.join(OUT, "constituents", "union.csv")
            if not os.path.exists(union_path):
                print("ERROR: union.csv missing, run constituents first", file=sys.stderr)
                sys.exit(1)
            with open(union_path, encoding="utf-8") as f:
                universe = [row[0] for row in list(csv.reader(f))[1:] if row]
        do_daily_basic(token, universe)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
