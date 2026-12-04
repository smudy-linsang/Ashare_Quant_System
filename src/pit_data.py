"""Point-in-time data for backtest v1.2 (tushare, local files only).

- Monthly CSI800 constituents from data_tushare/constituents/YYYYMMDD.csv
  (index_weight, index_code 000906.SH), one file per month-end trading day.
- daily_basic per stock from data_tushare/daily_basic/<ts_code>.csv
  (pe_ttm / pb / dv_ttm / total_mv / circ_mv, all as-of the trade date).
- Total-return benchmarks from data_tushare/indices/H00300.CSI.csv and
  H00905.CSI.csv (close = dividend-reinvested level).

No network, no token. Amounts in daily_basic are in 万元
(10,000 CNY): total_mv >= 500,000 <=> >= CNY 5bn; circ_mv >= 300,000
<=> >= CNY 3bn.
"""
from __future__ import annotations

import glob
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TS = ROOT / "data_tushare"
CONS = TS / "constituents"
DB = TS / "daily_basic"
IDX = TS / "indices"

TOTAL_MV_MIN_WAN = 500_000   # CNY 5bn in 万元
CIRC_MV_MIN_WAN = 300_000    # CNY 3bn in 万元


def _code6(ts_code: str) -> str:
    return str(ts_code)[:6]


def load_monthly_universes() -> dict:
    """{signal Timestamp (month-end trading day): [6-digit codes]}."""
    out = {}
    for f in sorted(CONS.glob("20*.csv")):
        df = pd.read_csv(f, dtype=str)
        day = pd.Timestamp(f.stem)
        out[day] = sorted({_code6(c) for c in df["con_code"]})
    return out


def load_all_universe() -> list:
    return pd.read_csv(CONS / "union.csv", dtype=str)["ts_code"].apply(
        _code6).tolist()


def load_daily_basic(codes=None) -> dict:
    """{6-digit code: DataFrame indexed by trade_date (DatetimeIndex)}.

    Columns kept: close, turnover_rate, pe, pe_ttm, pb, ps, ps_ttm,
    dv_ratio, dv_ttm, total_mv, circ_mv. Only loads the requested codes
    (default: whole union).
    """
    if codes is None:
        codes = load_all_universe()
    out = {}
    for c in codes:
        matches = list(DB.glob(f"{c}.*.csv"))
        if not matches:
            continue
        df = pd.read_csv(matches[0])
        df["trade_date"] = pd.to_datetime(df["trade_date"].astype(str),
                                          format="%Y%m%d")
        out[c] = df.set_index("trade_date").sort_index()
    return out


def daily_basic_at(db: dict, code: str, date) -> pd.Series | None:
    """Last daily_basic row for `code` on or before `date` (None if none)."""
    df = db.get(code)
    if df is None or len(df) == 0:
        return None
    sub = df.loc[:pd.Timestamp(date)]
    if len(sub) == 0:
        return None
    return sub.iloc[-1]


def annual_dv_ttm(db_df: pd.DataFrame) -> pd.Series:
    """Year-end dv_ttm (%, last trading day of each year) by year.

    Used for the dividend-sustainability class in v1.2 (replaces the
    fhps-based annual DPS history): years with dv_ttm > 0 count as
    dividend-paying years.
    """
    if db_df is None or len(db_df) == 0 or "dv_ttm" not in db_df:
        return pd.Series(dtype=float)
    ye = db_df["dv_ttm"].resample("YE").last()
    ye.index = ye.index.year
    return ye


def load_tr_index(code: str) -> pd.Series:
    """Total-return index close series (DatetimeIndex) for H00300/H00905."""
    df = pd.read_csv(IDX / f"{code}.csv")
    df["trade_date"] = pd.to_datetime(df["trade_date"].astype(str),
                                      format="%Y%m%d")
    return df.set_index("trade_date")["close"].sort_index()
