"""Reusable A-share data fetcher (akshare 1.20.x, free sources only).

Design rules learned in stage-1 validation (2026-12-02):
- akshare renamed interfaces in 1.20.44/1.20.46: use the ``*_em`` names
  (``index_zh_hist_em``, ``stock_zh_a_hist_em``). Old names raise AttributeError.
- Eastmoney push2 rate-limits aggressively: keep >= 20 s between calls,
  retry with backoff, and NEVER hammer on Push2RateLimitError (first ban
  ~5 min, repeated bans 40+ min). Cache everything to data/ first.
- Index history from Eastmoney is a PRICE index (no dividend reinvestment);
  there is no total-return series in akshare for CSI indices.
  Tencent ``stock_zh_a_hist_tx`` is the validated fallback for index history
  (CSI 300: 2005-04-08 to 2026-12-01, 5260 rows, zero missing) and for
  DELISTED stocks (Leshi 300104: 2018-01-24 to 2020-07-20, 325 rows).
- Constituents from csindex are CURRENT-ONLY (single date). Sina's
  ``index_stock_cons`` adds an inclusion date (纳入日期) but no removal date,
  so historical membership can only be approximated one-sided.
- No per-stock dividend-yield history in akshare; use ``stock_fhps_em``
  (dividend plans by report date) and derive yield from price + DPS.
- No delisted-stock coverage verified (see docs/data-validation.md).

Usage:
    from src.data_fetch import get_index_daily, get_constituents, ...
    df = get_index_daily("000300")   # cached to data/index_000300_daily.csv
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import akshare as ak
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger(__name__)

# Eastmoney push2 starts throttling after a handful of fast calls.
# One index/stock call per ~20 s keeps a full-universe pull feasible
# (800 stocks x 20 s ~ 4.5 h; use bulk endpoints / longer sleeps for that).
CALL_GAP_S = 20
MAX_RETRIES = 4
RETRY_BACKOFF_S = (60, 300, 900, 1800)  # respect the ~5 min first ban

_LAST_CALL = 0.0


def _throttle() -> None:
    global _LAST_CALL
    wait = CALL_GAP_S - (time.monotonic() - _LAST_CALL)
    if wait > 0:
        time.sleep(wait)
    _LAST_CALL = time.monotonic()


def _cache_path(name: str) -> Path:
    return DATA_DIR / f"{name}.csv"


def _load_cache(name: str) -> pd.DataFrame | None:
    p = _cache_path(name)
    if p.exists():
        return pd.read_csv(p, encoding="utf-8-sig")
    return None


def _save_cache(name: str, df: pd.DataFrame) -> None:
    df.to_csv(_cache_path(name), index=False, encoding="utf-8-sig")


def _fetch(name: str, fn, *, force_refresh: bool = False) -> pd.DataFrame:
    """Fetch with disk cache + throttling + backoff on rate limit."""
    if not force_refresh:
        cached = _load_cache(name)
        if cached is not None:
            logger.info("cache hit: %s (%d rows)", name, len(cached))
            return cached
    last_err: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            _throttle()
            df = fn()
            if df is None or (isinstance(df, pd.DataFrame) and df.empty):
                raise ValueError("empty result")
            _save_cache(name, df)
            return df
        except Exception as e:  # noqa: BLE001 - retry on any transient error
            last_err = e
            logger.warning("attempt %d/%d failed for %s: %s",
                           attempt + 1, MAX_RETRIES, name, e)
            if "RateLimit" in type(e).__name__ or "限流" in str(e):
                time.sleep(RETRY_BACKOFF_S[min(attempt, len(RETRY_BACKOFF_S) - 1)])
            else:
                time.sleep(30 * (attempt + 1))
    raise RuntimeError(f"fetch failed after {MAX_RETRIES} attempts: {name}") from last_err


def _std_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Add a parsed ``date`` column when a 日期 column exists."""
    df = df.copy()
    if "日期" in df.columns:
        df["date"] = pd.to_datetime(df["日期"], errors="coerce")
    return df


# ---------------------------------------------------------------- index
def get_index_daily(symbol: str, *, force_refresh: bool = False) -> pd.DataFrame:
    """CSI index daily OHLCV (PRICE index, ex-dividend). e.g. symbol='000300'."""
    return _std_dates(_fetch(f"index_{symbol}_daily",
                             lambda: ak.index_zh_hist_em(symbol=symbol, period="daily"),
                             force_refresh=force_refresh))


def get_index_daily_tx(symbol: str, *, force_refresh: bool = False) -> pd.DataFrame:
    """Index daily history via Tencent (validated 2026-12-02; dodges the
    Eastmoney push2 ban). symbol with market prefix, e.g. 'sh000300'.
    Columns are lowercase English: date/open/close/high/low/volume/turnover/amount.
    Also a PRICE index; no dividend adjustment."""
    return _fetch(f"index_{symbol}_daily_tx",
                  lambda: ak.stock_zh_a_hist_tx(
                      symbol=symbol, start_date="20050101",
                      end_date="20261202", adjust=""),
                  force_refresh=force_refresh)


def get_index_pe_history(name: str, *, force_refresh: bool = False) -> pd.DataFrame:
    """Index PE-TTM history from legulegu (may time out; retry later).
    name in {'沪深300','中证500','中证800','上证50','中证1000',...}."""
    return _std_dates(_fetch(f"index_pe_{name}",
                             lambda: ak.stock_index_pe_lg(symbol=name),
                             force_refresh=force_refresh))


# ---------------------------------------------------------------- constituents
def get_constituents(index_code: str, *, force_refresh: bool = False) -> pd.DataFrame:
    """CURRENT constituents from csindex.com.cn (single date, no history)."""
    return _std_dates(_fetch(f"cons_{index_code}_current",
                             lambda: ak.index_stock_cons_csindex(symbol=index_code),
                             force_refresh=force_refresh))


def get_constituent_weights(index_code: str, *, force_refresh: bool = False) -> pd.DataFrame:
    """CURRENT constituent weights from csindex.com.cn."""
    return _std_dates(_fetch(f"cons_{index_code}_weight",
                             lambda: ak.index_stock_cons_weight_csindex(symbol=index_code),
                             force_refresh=force_refresh))


def get_constituents_sina(index_code: str, *, force_refresh: bool = False) -> pd.DataFrame:
    """Current constituents from Sina; includes inclusion date (纳入日期),
    but NO removal date — historical membership is one-sided only."""
    return _fetch(f"cons_{index_code}_sina",
                  lambda: ak.index_stock_cons(symbol=index_code),
                  force_refresh=force_refresh)


# ---------------------------------------------------------------- stocks
def get_stock_daily(code: str, start: str = "20050101", end: str = "20261202",
                    adjust: str = "qfq", *, force_refresh: bool = False) -> pd.DataFrame:
    """Single-stock daily OHLCV. adjust: 'qfq' (forward), 'hfq' (backward), '' (none).
    NOTE: no verified coverage for delisted stocks — see validation report."""
    return _std_dates(_fetch(f"stock_{code}_{adjust or 'none'}",
                             lambda: ak.stock_zh_a_hist_em(
                                 symbol=code, period="daily",
                                 start_date=start, end_date=end, adjust=adjust),
                             force_refresh=force_refresh))


def get_stock_daily_tx(code: str, start: str = "20050101", end: str = "20261202",
                       adjust: str = "qfq", *, force_refresh: bool = False) -> pd.DataFrame:
    """Fallback: Tencent quote history (different vendor, may dodge EM limits).
    code with market prefix, e.g. 'sz000001'."""
    return _std_dates(_fetch(f"stock_{code}_tx_{adjust or 'none'}",
                             lambda: ak.stock_zh_a_hist_tx(
                                 symbol=code, start_date=start, end_date=end, adjust=adjust),
                             force_refresh=force_refresh))


# ---------------------------------------------------------------- fundamentals
def get_financials(code: str, *, force_refresh: bool = False) -> pd.DataFrame:
    """Quarterly financial-analysis indicators (Eastmoney F10).
    Includes ROE (净资产收益率), asset-liability ratio (资产负债率),
    operating cash flow per share; NO PE/PB/dividend-yield columns.
    code like '600519' (uses the Sina/legacy endpoint)."""
    return _std_dates(_fetch(f"fin_analysis_{code}",
                             lambda: ak.stock_financial_analysis_indicator(symbol=code),
                             force_refresh=force_refresh))


def get_financials_em(code: str, *, force_refresh: bool = False) -> pd.DataFrame:
    """Same as above via the Eastmoney endpoint (141 raw columns).
    code with market suffix, e.g. '600519.SH'."""
    return _fetch(f"fin_em_{code}",
                  lambda: ak.stock_financial_analysis_indicator_em(symbol=code),
                  force_refresh=force_refresh)


def get_dividend_plans(report_date: str, *, force_refresh: bool = False) -> pd.DataFrame:
    """All-stock dividend/bonus plans for a report date (YYYYMMDD).
    Derive per-stock DPS, then yield = DPS / price. No yield history API."""
    return _fetch(f"dividend_{report_date}",
                  lambda: ak.stock_fhps_em(date=report_date),
                  force_refresh=force_refresh)


def get_market_dividend_yield(market: str = "上证A股",
                              *, force_refresh: bool = False) -> pd.DataFrame:
    """Market-level dividend-yield history (legulegu). Not per-stock."""
    return _std_dates(_fetch(f"market_gxl_{market}",
                             lambda: ak.stock_a_gxl_lg(symbol=market),
                             force_refresh=force_refresh))
