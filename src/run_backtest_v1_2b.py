"""Stage-3 backtest runner v1.2b (tushare rerun, docs/v1.2-plan.md §4).

v1.2b = v1.2a with the quality gate restored: dividend is optional
(renormalised over the other three classes when missing), but value,
quality and lowvol are mandatory — any of them missing means no score
(factors.build_scores required_classes=("value", "quality", "lowvol")).
Quality bottom-10% exclusion retained. Weights (30/25/25/20), engine,
costs, rebalancing, PIT universe, TR benchmarks, daily_basic factor
definitions all unchanged from v1.2/v1.2a. Outputs: backtest_v1_2b/<mode>/.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import backtest_engine as be
import factors as fc
import pit_data as pit

ROOT = Path(__file__).resolve().parent.parent
OUT_BASE = ROOT / "backtest_v1_2b"
LOG = ROOT / "logs" / "run_backtest_v1_2b.log"

logging.basicConfig(filename=str(LOG), level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s", force=True)
log = logging.getLogger(__name__)
log.addHandler(logging.StreamHandler(sys.stdout))

INITIAL = 1_000_000.0
EQUITY_FRAC = 0.55
BOND_FRAC = 0.35
CASH_FRAC = 0.10
RF = 0.015  # 1-year bank deposit rate, fixed, disclosed
BOND_FALLBACK_YIELD = 0.025  # used only if no bond index series is available
TARGET_NAMES = 40


# ------------------------------------------------------------------ helpers
def metrics_from_nav(nav: pd.Series, rf: float = RF) -> dict:
    """Metrics from a daily NAV series (NaN, not zero, when too short)."""
    nav = nav.dropna()
    if len(nav) < 30:
        return {"n_days": len(nav)}
    rets = nav.pct_change().dropna()
    total = float(nav.iloc[-1] / nav.iloc[0] - 1)
    years = max((nav.index[-1] - nav.index[0]).days / 365.25, 1 / 12)
    ann = float((1 + total) ** (1 / years) - 1)
    dd = nav / nav.cummax() - 1
    vol = float(rets.std(ddof=1) * np.sqrt(250))
    sharpe = float((ann - rf) / vol) if vol > 0 else float("nan")
    monthly = nav.resample("ME").last().pct_change().dropna()
    return {
        "n_days": len(nav),
        "start": str(nav.index[0].date()),
        "end": str(nav.index[-1].date()),
        "years": round(years, 2),
        "total_return": total,
        "annual_return": ann,
        "max_drawdown": float(dd.min()),
        "annual_vol": vol,
        "sharpe": sharpe,
        "calmar": float(ann / abs(dd.min())) if dd.min() < 0 else float("nan"),
        "n_months": len(monthly),
    }


def monthly_win_and_capture(nav: pd.Series, bench: pd.Series) -> dict:
    m_nav = nav.resample("ME").last().pct_change().dropna()
    m_b = bench.resample("ME").last().pct_change().dropna()
    j = pd.DataFrame({"s": m_nav, "b": m_b}).dropna()
    if len(j) < 6:
        return {}
    excess = j["s"] - j["b"]
    up = j[j["b"] > 0]
    dn = j[j["b"] < 0]
    te = float(excess.std(ddof=1) * np.sqrt(12))
    return {
        "months": len(j),
        "win_rate_vs_bench": float((j["s"] > j["b"]).mean()),
        "mean_excess_monthly": float(excess.mean()),
        "annual_excess": float(excess.mean() * 12),
        "tracking_error": te,
        "information_ratio": float(excess.mean() * 12 / te) if te > 0 else float("nan"),
        "up_capture": float(up["s"].mean() / up["b"].mean()) if len(up) and up["b"].mean() != 0 else float("nan"),
        "down_capture": float(dn["s"].mean() / dn["b"].mean()) if len(dn) and dn["b"].mean() != 0 else float("nan"),
        "up_months": len(up),
        "down_months": len(dn),
    }


def regime_table(nav: pd.Series, bench: pd.Series) -> pd.DataFrame:
    """Classify each month by the benchmark's trailing 3-month return."""
    m_b = bench.resample("ME").last().pct_change().dropna()
    m_nav = nav.resample("ME").last().pct_change().dropna()
    j = pd.DataFrame({"s": m_nav, "b": m_b}).dropna()
    j["ret3m"] = j["b"].rolling(3).sum()
    def reg(r):
        return "牛市" if r > 0.05 else ("熊市" if r < -0.05 else "震荡")
    j["regime"] = j["ret3m"].apply(reg)
    rows = []
    for name, g in j.groupby("regime"):
        rows.append({
            "regime": name, "months": len(g),
            "strategy_mean_m": float(g["s"].mean()),
            "bench_mean_m": float(g["b"].mean()),
            "excess_mean_m": float((g["s"] - g["b"]).mean()),
            "win_rate": float((g["s"] > g["b"]).mean()),
            "strategy_worst_m": float(g["s"].min()),
            "bench_worst_m": float(g["b"].min()),
        })
    return pd.DataFrame(rows)


def year_table(nav: pd.Series, bench: pd.Series) -> pd.DataFrame:
    """Calendar-year returns from DAILY nav: ret_y = NAV(Dec31 y)/NAV(Dec31 y-1) - 1.

    The first (partial) year is based at the series' first value. Using
    month-end NAVs with a January base (an earlier version of this function)
    overstated both rallies and declines by up to ~6pp, so it was replaced.
    """
    rows = []
    years = sorted(set(nav.index.year) | set(bench.index.year))
    for y in years:
        s = nav[nav.index.year == y]
        b = bench[bench.index.year == y]
        if len(s) < 10 or len(b) < 10:
            continue
        s_prev = nav[nav.index.year < y]
        b_prev = bench[bench.index.year < y]
        s_base = s_prev.iloc[-1] if len(s_prev) else nav.iloc[0]
        b_base = b_prev.iloc[-1] if len(b_prev) else bench.iloc[0]
        rs = float(s.iloc[-1] / s_base - 1)
        rb = float(b.iloc[-1] / b_base - 1)
        rows.append({"year": y, "strategy": rs, "csi300": rb, "excess": rs - rb})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ data load
def load_benchmarks(start, end):
    """Daily benchmark NAVs (base 1,000,000 at start), price-index basis.

    Bond leg: 上证国债指数 000012 if cached, else a constant 2.5%/yr accrual
    (money-market approximation, disclosed). Cash leg: 1.5%/yr accrual.
    """
    idx300 = pd.read_csv(ROOT / "data" / "index_sh000300_daily_tx.csv",
                         encoding="utf-8-sig")
    idx300["date"] = pd.to_datetime(idx300["date"])
    idx500 = pd.read_csv(ROOT / "data" / "index_csi500_daily_tx.csv",
                         encoding="utf-8-sig")
    idx500["date"] = pd.to_datetime(idx500["date"])

    def to_nav(df, col="close"):
        s = df.set_index("date")[col].sort_index().loc[start:end]
        return s / s.iloc[0] * INITIAL

    nav300 = to_nav(idx300)
    nav500 = to_nav(idx500)
    # bond leg
    bond_path = ROOT / "data" / "index_000012_daily.csv"
    if bond_path.exists():
        b = pd.read_csv(bond_path, encoding="utf-8-sig")
        b["date"] = pd.to_datetime(b["date"])
        bond = to_nav(b, "收盘") if "收盘" in b.columns else to_nav(b)
        bond_source = "上证国债指数000012价格指数（不含票息再投，低估债券收益）"
    else:
        days = pd.date_range(start, end, freq="D")
        bond = pd.Series(INITIAL * (1 + BOND_FALLBACK_YIELD) ** (
            (days - days[0]).days / 365.25), index=days)
        bond = bond.reindex(nav300.index).ffill().bfill()
        bond_source = (f"无债券指数数据：债券腿按 {BOND_FALLBACK_YIELD:.1%}/年固定计息近似"
                       "（货币近似口径，低估债券收益）")
    # 60/40: 60% CSI300 + 40% bond, monthly rebalance, daily chain-linking
    # (weights drift with daily leg returns within the month, reset at month end)
    r300 = nav300.pct_change().fillna(0.0)
    rbond = bond.reindex(nav300.index).ffill().pct_change().fillna(0.0)
    month_ends = set(nav300.resample("ME").last().index)
    val, w300, wbond = INITIAL, 0.60, 0.40
    pts = {}
    for d in nav300.index:
        pr = w300 * r300.loc[d] + wbond * rbond.loc[d]
        val = val * (1 + pr)
        pts[d] = val
        if d in month_ends:
            w300, wbond = 0.60, 0.40
        else:
            g = 1 + pr
            if g != 0:
                w300 = w300 * (1 + r300.loc[d]) / g
                wbond = wbond * (1 + rbond.loc[d]) / g
    nav6040 = pd.Series(pts)
    return {"csi300": nav300, "csi500": nav500, "bond": bond,
            "60/40": nav6040, "bond_source": bond_source}


def load_benchmarks_tr(start, end):
    """v1.2 §2.3: total-return benchmarks from data_tushare/indices.

    csi300/csi500 are the TR NAVs (H00300.CSI / H00905.CSI close,
    dividend-reinvested); csi300_price is the v1.1 price-index NAV kept
    as a second对照 for the v1.1 -> v1.2 decomposition. 60/40 uses the
    TR CSI300 leg + the same bond leg as load_benchmarks().
    """
    base = load_benchmarks(start, end)
    idx = {c: pit.load_tr_index(c).loc[start:end] for c in
           ("H00300.CSI", "H00905.CSI")}

    def to_nav(s):
        s = s.sort_index()
        return s / s.iloc[0] * INITIAL

    nav300_tr = to_nav(idx["H00300.CSI"])
    nav500_tr = to_nav(idx["H00905.CSI"])
    # 60/40 on the TR leg, same monthly-reset chain-linking as v1.1
    bond = base["bond"].reindex(nav300_tr.index).ffill()
    r300 = nav300_tr.pct_change().fillna(0.0)
    rbond = bond.pct_change().fillna(0.0)
    month_ends = set(nav300_tr.resample("ME").last().index)
    val, w300, wbond = INITIAL, 0.60, 0.40
    pts = {}
    for d in nav300_tr.index:
        pr = w300 * r300.loc[d] + wbond * rbond.loc[d]
        val = val * (1 + pr)
        pts[d] = val
        if d in month_ends:
            w300, wbond = 0.60, 0.40
        else:
            g = 1 + pr
            if g != 0:
                w300 = w300 * (1 + r300.loc[d]) / g
                wbond = wbond * (1 + rbond.loc[d]) / g
    out = dict(base)
    out.update({"csi300": nav300_tr, "csi500": nav500_tr,
                "60/40": pd.Series(pts),
                "csi300_price": base["csi300"], "csi500_price": base["csi500"],
                "bond_source": base["bond_source"]})
    return out


def equity_leg_nav(nav_total, calendar):
    """Standalone equity-sleeve NAV (v1.1 report §4 method, App. B).

    Equity = total NAV minus the bond/cash legs, which accrue at
    2.5%/1.5% and are reset to 35%/10% of the total at each execution
    date. Reset-day transfers are not counted as equity return.
    """
    eq = {}
    bond_leg = cash_leg = None
    last = None
    for d, total in nav_total.items():
        if last is None:
            bond_leg, cash_leg = BOND_FRAC * total, CASH_FRAC * total
        else:
            days = (d - last).days
            bond_leg = bond_leg * (1 + BOND_FALLBACK_YIELD) ** (days / 365.25)
            cash_leg = cash_leg * (1 + RF) ** (days / 365.25)
        if d in {e for _, e in calendar}:
            bond_leg, cash_leg = BOND_FRAC * total, CASH_FRAC * total
        eq[d] = total - bond_leg - cash_leg
        last = d
    return pd.Series(eq).sort_index()


def blend_non_equity(daily_nav_engine, bond):
    """Replace the engine's at-par non-equity sleeve with grown bond/cash legs.

    engine daily NAV = equity sleeve + 450k at par. Equity sleeve =
    daily - 450k. Total = equity + 350k * bond growth + 100k * 1.5% accrual.
    """
    t0 = daily_nav_engine.index[0]
    non_eq = INITIAL * (1 - EQUITY_FRAC)
    eq = daily_nav_engine - non_eq
    bond_growth = bond.reindex(eq.index).ffill() / bond.loc[:t0].iloc[-1] \
        if len(bond.loc[:t0]) else bond / bond.iloc[0]
    bond_leg = INITIAL * BOND_FRAC * bond_growth
    cash_leg = INITIAL * CASH_FRAC * (1 + RF) ** (
        (eq.index - t0).days / 365.25)
    return eq + bond_leg + cash_leg


def equal_weight_control(close, calendar, initial=INITIAL,
                         monthly_universe=None):
    """Control group (§7.3): equal-weight ALL priced universe names,
    monthly rebalance, same cost model. No factor, no buffer.
    With monthly_universe ({signal: [codes]}), the control is restricted
    to that month's point-in-time constituents (v1.2 §2.4)."""
    px = close.ffill()
    nav = {}
    holdings, cash = {}, initial
    for sig, exe in calendar:
        pool = monthly_universe.get(sig, list(px.columns)) \
            if monthly_universe else list(px.columns)
        tradable = [c for c in pool
                    if c in px.columns and pd.notna(px.loc[:exe].iloc[-1].get(c))]
        if not tradable:
            continue
        exe_row = px.loc[exe]
        sleeve = cash + sum(sh * exe_row.get(c, np.nan)
                            for c, sh in holdings.items()
                            if pd.notna(exe_row.get(c)))
        per = sleeve / len(tradable)
        new_h = {c: per / exe_row[c] for c in tradable}
        buys = sells = 0.0
        for c in set(holdings) | set(new_h):
            old = holdings.get(c, 0.0) * exe_row.get(c, 0.0) \
                if c in holdings and pd.notna(exe_row.get(c)) else 0.0
            new = new_h.get(c, 0.0) * exe_row[c] if c in new_h else 0.0
            if new > old:
                buys += new - old
            else:
                sells += old - new
        cost = buys * be.BUY_COST + sells * be.SELL_COST
        cash = sleeve - sum(sh * exe_row[c] for c, sh in new_h.items()) - cost
        holdings = new_h
        nav[exe] = sleeve - cost
    s = pd.Series(nav).sort_index()
    # daily: carry holdings at ffilled close (approx: month-end points only
    # for the control; daily series forward-filled for drawdown purposes)
    daily = s.reindex(px.index).ffill()
    daily = daily[daily.index >= s.index[0]] if len(s) else s
    return s, daily


# ------------------------------------------------------------------ main
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="full",
                    choices=["repro", "ablation", "full"])
    ap.add_argument("--start-year", type=int, default=2015)
    ap.add_argument("--target-names", type=int, default=TARGET_NAMES)
    ap.add_argument("--sensitivity", action="store_true",
                    help="run the v1.1-style sensitivity table (full mode only by default)")
    ap.add_argument("--universe", default="csi800")
    args = ap.parse_args()

    global OUT
    OUT = OUT_BASE / args.mode
    OUT.mkdir(parents=True, exist_ok=True)
    mode = args.mode
    pit_mode = mode in ("ablation", "full")
    db_mode = mode == "full"
    log.info("v1.2b mode=%s pit=%s daily_basic=%s", mode, pit_mode, db_mode)

    if pit_mode:
        all_codes = pit.load_all_universe()
        monthly_universe = pit.load_monthly_universes()
        log.info("PIT universe: %d codes, %d months", len(all_codes),
                 len(monthly_universe))
    else:
        cons_file = {"csi300": "cons_csi300_current.csv",
                     "csi800": "cons_csi800_current.csv"}[args.universe]
        cons = pd.read_csv(ROOT / "data" / cons_file, encoding="utf-8-sig")
        all_codes = cons["成分券代码"].astype(str).str.zfill(6).tolist()
        monthly_universe = None

    prefer_sina, vendor_rows = fc.qfq_vendor_check(all_codes)
    log.info("qfq vendor check: %d names sourced from Sina", len(prefer_sina))
    close, amount = fc.load_price_panels(all_codes, prefer_sina=prefer_sina)
    codes = [c for c in all_codes if c in close.columns]
    log.info("universe %d, priced %d (%.0f%%), price range %s..%s",
             len(all_codes), len(codes), 100 * len(codes) / len(all_codes),
             close.index.min().date(), close.index.max().date())

    # v1.2: Sina mktcap screen only for repro/ablation (synthetic path);
    # the daily_basic path uses total_mv/circ_mv instead.
    mktcap = None if db_mode else fc.load_mktcap(codes)
    log.info("mktcap panel (Sina): %s",
             "OFF - daily_basic screens" if db_mode else
             ("%d stocks" % (mktcap.shape[1] if not mktcap.empty else 0)))

    fin_cache = {}
    for c in codes:
        f = fc.load_financials(c)
        if f is not None:
            fin_cache[c] = f
    log.info("financials loaded for %d/%d", len(fin_cache), len(codes))
    annual_dps, ex_dps = fc.load_annual_dps(codes)
    log.info("dividend plans: %d stocks with annual DPS, %d with ex-date DPS",
             len(annual_dps), len(ex_dps))
    sector_raw = fc.load_sector_map(codes)
    # Unmapped names get a unique placeholder industry so they are neither
    # pooled into one "unknown" group for neutralisation nor capped
    # together in the engine's 30% industry cap.
    sector = {c: sector_raw.get(c, f"__none_{c}") for c in codes}
    log.info("sector map: %d/%d mapped (rest unique placeholder)",
             len(sector_raw), len(codes))

    daily_basic = pit.load_daily_basic(codes) if db_mode else None
    if db_mode:
        log.info("daily_basic loaded for %d/%d codes", len(daily_basic), len(codes))

    calendar = be.rebalance_calendar(close)
    signal_dates = [s for s, _ in calendar if s.year >= args.start_year]
    log.info("signal months: %d (%s..%s)", len(signal_dates),
             signal_dates[0].date(), signal_dates[-1].date())

    # v1.2b gate: dividend optional, value/quality/lowvol mandatory.
    scores, diag = fc.build_scores(
        codes, signal_dates, close, amount, fin_cache, annual_dps, ex_dps,
        sector, require_all_classes=False,
        required_classes=("value", "quality", "lowvol"), mktcap=mktcap,
        monthly_universe=monthly_universe, daily_basic=daily_basic,
        use_daily_basic=db_mode)
    med_scored = float(diag["scored"].median()) if len(diag) else 0
    med_elig = float(diag["universe"].median()) if len(diag) else 0
    log.info("median eligible/month %.0f, median scored/month (v1.2b gate): %.0f",
             med_elig, med_scored)
    if med_scored < 100:
        log.warning("v1.2b-gate coverage <100 names: rebuilding with "
                    "same v1.2b gate (disclosed)")
        scores, diag = fc.build_scores(
            codes, signal_dates, close, amount, fin_cache, annual_dps,
            ex_dps, sector, require_all_classes=False,
            required_classes=("value", "quality", "lowvol"), mktcap=mktcap,
            monthly_universe=monthly_universe, daily_basic=daily_basic,
            use_daily_basic=db_mode)
        med_scored = float(diag["scored"].median()) if len(diag) else 0
    diag.to_csv(OUT / "factor_diag.csv", index=False, encoding="utf-8-sig")
    scores.to_csv(OUT / "scores.csv", encoding="utf-8-sig")

    import backtest_engine as _be
    _be.HOLD_RANK_FRAC, _be.REPLACE_GAP_Z = 0.70, 1.0
    log.info("settings: buffer hold 70%% / gap 1.0z, "
             "monthly stock-bond rebalancing 55/35/10 ON")
    res = be.simulate(close, scores, initial_capital=INITIAL,
                      target_names=args.target_names, equity_frac=EQUITY_FRAC,
                      sector=sector or None, return_daily=True,
                      rebalance_stock_bond=True,
                      bond_frac=BOND_FRAC, cash_frac=CASH_FRAC,
                      bond_yield=BOND_FALLBACK_YIELD, cash_yield=RF)
    nav_m, trades, eng_metrics, elog, nav_d_engine = res
    for line in elog[:50]:
        log.info("engine: %s", line)
    log.info("base run: %d rebalances, trades cost total %.0f",
             len(trades), trades["cost"].sum() if len(trades) else 0)
    log.info("rebalancing check: pre-rebalance equity frac %s",
             eng_metrics.get("equity_frac_pre_rebalance"))

    start = nav_d_engine.index[0]
    end = nav_d_engine.index[-1]
    bm = load_benchmarks_tr(start, end) if pit_mode else load_benchmarks(start, end)
    nav_total = nav_d_engine
    nav_total_m = nav_total.resample("ME").last()
    nav300 = bm["csi300"].reindex(nav_total.index).ffill()
    nav500 = bm["csi500"].reindex(nav_total.index).ffill()
    nav6040 = bm["60/40"].reindex(nav_total.index).ffill()
    nav300_price = bm.get("csi300_price")
    if nav300_price is not None:
        nav300_price = nav300_price.reindex(nav_total.index).ffill()

    nav_total.to_csv(OUT / "nav_daily.csv", encoding="utf-8-sig")
    nav_total_m.to_csv(OUT / "nav_monthly.csv", encoding="utf-8-sig")
    trades.to_csv(OUT / "trades.csv", index=False, encoding="utf-8-sig")
    bench_df = pd.DataFrame({"csi300": nav300, "csi500": nav500,
                             "60/40": nav6040,
                             "bond": bm["bond"].reindex(nav_total.index).ffill()})
    if nav300_price is not None:
        bench_df["csi300_price"] = nav300_price
    bench_df.to_csv(OUT / "benchmarks.csv", encoding="utf-8-sig")

    _, ctrl_daily = equal_weight_control(close, calendar,
                                         monthly_universe=monthly_universe)
    ctrl_daily = ctrl_daily.reindex(nav_total.index).ffill()
    ctrl_daily.to_csv(OUT / "equal_weight_control_nav.csv", encoding="utf-8-sig")

    eq_nav = equity_leg_nav(nav_total, calendar)

    def years_of(nav):
        return max((nav.index[-1] - nav.index[0]).days / 365.25, 1 / 12)

    summary = {
        "mode": mode,
        "universe_mode": "pit_monthly" if pit_mode else "current_snapshot",
        "benchmark_mode": "total_return" if pit_mode else "price_index",
        "factor_mode": "daily_basic" if db_mode else "synthetic",
        "coverage": {"universe": len(all_codes), "priced": len(codes),
                     "excluded_broken_qfq": sorted(fc.EXCLUDE_CODES),
                     "sourced_from_sina_qfq": sorted(prefer_sina),
                     "vendor_check_rows": vendor_rows,
                     "with_financials": len(fin_cache),
                     "with_annual_dps": len(annual_dps),
                     "sector_mapped": len(sector_raw),
                     "median_eligible_per_month": med_elig,
                     "median_scored_per_month": med_scored,
                     "signal_months": len(signal_dates),
                     "window": [str(signal_dates[0].date()),
                                str(signal_dates[-1].date())]},
        "engine_metrics": eng_metrics,
        "strategy": metrics_from_nav(nav_total),
        "equity_leg": metrics_from_nav(eq_nav),
        "csi300": metrics_from_nav(nav300),
        "csi500": metrics_from_nav(nav500),
        "60/40": metrics_from_nav(nav6040),
        "equal_weight_control": metrics_from_nav(ctrl_daily),
        "vs_csi300": monthly_win_and_capture(nav_total, nav300),
        "vs_60/40": monthly_win_and_capture(nav_total, nav6040),
        "regimes_vs_csi300": regime_table(nav_total, nav300).to_dict("records"),
        "years_vs_csi300": year_table(nav_total, nav300).to_dict("records"),
        "bond_source": bm["bond_source"],
        "turnover": {},
        "costs": {},
    }
    if nav300_price is not None:
        summary["csi300_price"] = metrics_from_nav(nav300_price)
        summary["vs_csi300_price"] = monthly_win_and_capture(nav_total, nav300_price)
        summary["years_vs_csi300_price"] = year_table(
            nav_total, nav300_price).to_dict("records")
    t = trades.iloc[1:] if len(trades) > 1 else trades.iloc[0:0]
    yrs = years_of(nav_total)
    summary["turnover"] = {
        "mean_monthly_single_side": float(t["turnover"].mean()) if len(t) else float("nan"),
        "max_monthly_single_side": float(t["turnover"].max()) if len(t) else float("nan"),
        "annualised_single_side": float(t["turnover"].mean() * 12) if len(t) else float("nan"),
        "months_over_20pct": int((t["turnover"] > 0.20).sum()) if len(t) else 0,
        "months_over_40pct": int((t["turnover"] > 0.40).sum()) if len(t) else 0,
    }
    summary["costs"] = {
        "total_cost": float(trades["cost"].sum()) if len(trades) else 0.0,
        "annual_cost_drag_pct": float(trades["cost"].sum() / yrs / INITIAL * 100)
        if len(trades) else float("nan"),
    }
    summary["rebalancing"] = {
        "stock_bond_monthly": True,
        "target": "55% equity / 35% bond / 10% cash",
        "buffer": "hold 70% / gap 1.0z",
        "bond_leg": "2.5%/yr fixed accrual (no bond index data yet)",
        "cash_leg": "1.5%/yr fixed accrual",
        "equity_frac_pre_rebalance": eng_metrics.get("equity_frac_pre_rebalance"),
        "equity_frac_post_rebalance": eng_metrics.get("equity_frac_post_rebalance"),
    }
    cut = pd.Timestamp("2021-01-01")
    for label, sl in [("in_sample_2015_2020", nav_total.loc[:cut - pd.Timedelta(days=1)]),
                      ("out_sample_2021_2026", nav_total.loc[cut:])]:
        b300 = nav300.loc[sl.index[0]:sl.index[-1]] if len(sl) else nav300.iloc[0:0]
        summary[label] = {"strategy": metrics_from_nav(sl),
                          "csi300": metrics_from_nav(b300),
                          "vs_csi300": monthly_win_and_capture(sl, b300)}

    sens = {}
    if args.sensitivity:
        def run_variant(name, **kw):
            sc = kw.pop("scores_override", scores)
            r = be.simulate(close, sc, initial_capital=INITIAL,
                            target_names=kw.pop("target_names", args.target_names),
                            equity_frac=EQUITY_FRAC,
                            sector=sector or None,
                            max_monthly_turnover=kw.pop("max_monthly_turnover", 0.40),
                            return_daily=True,
                            rebalance_stock_bond=True,
                            bond_frac=BOND_FRAC, cash_frac=CASH_FRAC,
                            bond_yield=BOND_FALLBACK_YIELD, cash_yield=RF)
            _, tr, _, _, nd = r
            tot = nd
            m = metrics_from_nav(tot)
            tt = tr.iloc[1:] if len(tr) > 1 else tr.iloc[0:0]
            sens[name] = {
                "annual_return": m["annual_return"],
                "max_drawdown": m["max_drawdown"],
                "sharpe": m["sharpe"],
                "annual_excess_vs_csi300": monthly_win_and_capture(tot, nav300).get("annual_excess"),
                "mean_monthly_turnover": float(tt["turnover"].mean()) if len(tt) else float("nan"),
                "annual_cost_drag_pct": float(tr["cost"].sum() / yrs / INITIAL * 100),
            }
            log.info("sensitivity %s: ann %.2f%% dd %.2f%%",
                     name, 100 * m["annual_return"], 100 * m["max_drawdown"])
        _old_hold, _old_gap = _be.HOLD_RANK_FRAC, _be.REPLACE_GAP_Z
        try:
            _be.HOLD_RANK_FRAC, _be.REPLACE_GAP_Z = 0.60, 0.5
            run_variant("buffer_hold60_gap0.5")
        finally:
            _be.HOLD_RANK_FRAC, _be.REPLACE_GAP_Z = _old_hold, _old_gap
        for wname, w in [("value40", {"value": 0.40, "quality": 0.20, "lowvol": 0.20, "dividend": 0.20}),
                         ("value20", {"value": 0.20, "quality": 0.30, "lowvol": 0.30, "dividend": 0.20}),
                         ("equal_weight_factors", {"value": 0.25, "quality": 0.25, "lowvol": 0.25, "dividend": 0.25})]:
            sc2, _ = fc.build_scores(
                codes, signal_dates, close, amount, fin_cache, annual_dps,
                ex_dps, sector, require_all_classes=True, weights=w,
                mktcap=mktcap, monthly_universe=monthly_universe,
                daily_basic=daily_basic, use_daily_basic=db_mode)
            run_variant(wname, scores_override=sc2)
        for n in (30, 50):
            run_variant(f"names{n}", target_names=n)
        sens["base"] = {
            "annual_return": summary["strategy"]["annual_return"],
            "max_drawdown": summary["strategy"]["max_drawdown"],
            "sharpe": summary["strategy"]["sharpe"],
            "annual_excess_vs_csi300": summary["vs_csi300"].get("annual_excess"),
            "mean_monthly_turnover": summary["turnover"]["mean_monthly_single_side"],
            "annual_cost_drag_pct": summary["costs"]["annual_cost_drag_pct"],
        }
    summary["sensitivity"] = sens
    (OUT / "sensitivity.json").write_text(json.dumps(sens, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    log.info("DONE mode=%s. strategy ann %.2f%% dd %.2f%% sharpe %.2f",
             mode, 100 * summary["strategy"]["annual_return"],
             100 * summary["strategy"]["max_drawdown"],
             summary["strategy"]["sharpe"])
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
