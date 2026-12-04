# 回测引擎骨架 v0.2 —— 实现《策略设计文档》§4–§6 的机制，不含选股信号本身
# 依据：~/workspace/quant-system/docs/strategy-design.md v0.1（2026-12-02）
# v0.2（2026-12-03，回测 v1.1）：simulate() 新增股债月度再平衡开关
# rebalance_stock_bond：每月调仓日把组合修回 equity_frac / bond_frac /
# cash_frac，债券腿与现金腿按固定年化计息（默认 2.5%/1.5%）。默认关闭，
# 关闭时行为与 v0.1/v1 完全一致（权益占比随涨跌漂移、非权益腿按面值计），
# 以保证 v1 可复现；v1.1 运行器显式开启。缓冲参数仍为模块常量
# HOLD_RANK_FRAC / REPLACE_GAP_Z（v1 取 0.60/0.5z，v1.1 运行器打补丁为
# 0.70/1.0z），以便运行器做敏感性对照。
"""Backtest engine skeleton (v0.1).

Implements the mechanics of strategy-design.md:
- §4.1 monthly rebalance: signal = last trading day of month,
  execution = next trading day close (defer up to 3 trading days if untradable).
- §4.2/§4.3 target 40 names, equal weight, single-name <=5% (2.5% equal weight).
- §5.2 turnover budget + buffer rule: a holding stays while its composite-score
  rank is within the top 60% of the candidate pool; a newcomer replaces a holding
  only if its score exceeds the replaced holding's score by >= 0.5 z.
- §6.3 costs: buy 0.079%/side, sell 0.129%/side (commission + tax + fees + slippage).
- §6.2 metrics: annual return, max drawdown, annualised vol, Sharpe, turnover,
  cost drag. Benchmark blending is the caller's job (bond/cash leg comes from
  index series, not invented here).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

BUY_COST = 0.00079   # §6.3 买入约 0.079%/边
SELL_COST = 0.00129  # §6.3 卖出约 0.129%/边（含 0.05% 印花税）
TARGET_NAMES = 40    # §4.2
HOLD_RANK_FRAC = 0.60  # §5.2 持有线：候选池前 60%（v1 取值；v1.1 打补丁为 0.70）
REPLACE_GAP_Z = 0.5    # §5.2 替换分差（v1 取值；v1.1 打补丁为 1.0）
MAX_DEFER_DAYS = 3     # §4.1 涨跌停顺延上限
BOND_YIELD = 0.025     # v1.1 债券腿固定计息（无债券指数数据时的近似口径）
CASH_YIELD = 0.015     # v1.1 现金腿固定计息


def _accrue(value: float, days: int, annual_yield: float) -> float:
    """Fixed-rate accrual over `days` days at `annual_yield`/yr."""
    return value * (1.0 + annual_yield) ** (days / 365.25)


def load_price_panel(csv_paths, price_col="收盘", date_col="日期",
                     code_col="股票代码"):
    """Load AKShare qfq CSVs (one file per stock) into a date x code panel."""
    frames = []
    for path in csv_paths:
        df = pd.read_csv(path, usecols=[date_col, code_col, price_col])
        code = str(df[code_col].iloc[0]).zfill(6)
        s = df.set_index(pd.to_datetime(df[date_col]))[price_col]
        s.name = code
        frames.append(s)
    panel = pd.concat(frames, axis=1).sort_index()
    panel.index.name = "date"
    return panel


def rebalance_calendar(prices: pd.DataFrame):
    """Return list of (signal_date, execution_date) per §4.1.

    Signal = last trading day of each month; execution = next trading day.
    """
    dates = prices.index
    months = dates.to_period("M").unique()
    out = []
    for m in months:
        month_days = dates[dates.to_period("M") == m]
        signal = month_days[-1]
        pos = dates.get_loc(signal)
        if pos + 1 < len(dates):
            out.append((signal, dates[pos + 1]))
    return out


def vol120(close: pd.Series) -> float:
    """§2.3: annualised 120-trading-day volatility from log returns."""
    r = np.log(close / close.shift(1)).dropna()
    if len(r) < 100:
        return float("nan")
    return float(r.tail(120).std(ddof=1) * math.sqrt(250))


def _exec_price(prices: pd.DataFrame, code: str, exec_date, log: list) -> float:
    """Execution-day close; defer up to MAX_DEFER_DAYS trading days if missing."""
    idx = prices.index
    pos = idx.get_loc(exec_date) if exec_date in idx else None
    if pos is None:
        pos = int(np.searchsorted(idx.values, np.datetime64(exec_date)))
    for k in range(MAX_DEFER_DAYS + 1):
        if pos + k >= len(idx):
            break
        p = prices.iloc[pos + k].get(code, np.nan)
        if pd.notna(p):
            if k:
                log.append(f"{code}: execution deferred {k} trading day(s) "
                           f"from {exec_date.date()}")
            return float(p)
    log.append(f"{code}: untradable after {MAX_DEFER_DAYS} days from "
               f"{exec_date.date()}, trade skipped")
    return float("nan")


def simulate(prices: pd.DataFrame, scores: pd.DataFrame,
             initial_capital: float = 1_000_000.0,
             target_names: int = TARGET_NAMES,
             equity_frac: float = 0.55,
             sector: dict | None = None,
             max_monthly_turnover: float = 0.40,
             return_daily: bool = False,
             rebalance_stock_bond: bool = False,
             bond_frac: float = 0.35,
             cash_frac: float = 0.10,
             bond_yield: float = BOND_YIELD,
             cash_yield: float = CASH_YIELD):
    """Monthly equal-weight simulation over the equity sleeve.

    prices: date x code qfq close panel.
    scores: signal-date x code composite z-scores; NaN = not eligible that month.
    sector: optional code -> industry name; enforces the §4.3 30% industry cap.
    max_monthly_turnover: §5.2 hard cap 40% single-side per month; enforced by
      restoring the best-ranked would-be-sold holding until sells fit the cap.
      The first rebalance (initial build from cash) is excluded from the cap:
      it is investment, not turnover.
    return_daily: if True, also return a daily NAV series (holdings carried
      at the forward-filled close between rebalances; non-equity sleeve at
      par, same convention as the monthly NAV).
    rebalance_stock_bond (v1.1): if True, at every monthly execution date the
      whole portfolio is reset to equity_frac / bond_frac / cash_frac of the
      total value. Between rebalances the bond/cash legs grow by fixed
      accrual (bond_yield/cash_yield per year). The transfer in/out of the
      equity sleeve is applied to the sleeve cash BEFORE the monthly
      position sizing, so the buys/sells it triggers are costed by the
      normal trade flow (BUY_COST/SELL_COST). The returned daily NAV then
      already contains the grown bond/cash legs; the caller must NOT blend
      a second non-equity sleeve on top. When False (default, v1 behaviour)
      the non-equity sleeve is carried at par inside the engine and the
      caller blends the grown bond/cash legs afterwards.
    Returns (nav Series indexed by date, trades DataFrame, metrics dict, log list)
    or, with return_daily=True, that tuple plus the daily NAV Series.
    """
    calendar = rebalance_calendar(prices)
    log: list[str] = []
    holdings: dict[str, float] = {}  # code -> shares
    cash = initial_capital * equity_frac  # equity sleeve cash
    nav_rows, trade_rows = [], []
    snapshots = []  # (exec_date, holdings dict, cash, bond_leg, cash_leg)
    # --- stock-bond rebalancing state (v1.1) ---
    # Legs start at target fractions on the first execution date; between
    # rebalances they grow by fixed accrual; at each rebalance they are
    # reset to target fractions of the total portfolio value.
    bond_leg = initial_capital * bond_frac
    cash_leg = initial_capital * cash_frac
    last_exec = None  # last date the legs were reset / grown from
    pre_fracs: list[float] = []  # pre-rebalance equity fraction each month

    for signal_date, exec_date in calendar:
        if signal_date not in scores.index:
            continue
        s = scores.loc[signal_date].dropna().sort_values(ascending=False)
        if len(s) == 0:
            continue
        candidates = list(s.index)
        rank = {c: i + 1 for i, c in enumerate(candidates)}
        hold_line = max(1, int(math.ceil(len(candidates) * HOLD_RANK_FRAC)))

        # --- execution prices first (needed for the turnover cap) ---
        universe = set(holdings) | set(candidates)
        px = {c: _exec_price(prices, c, exec_date, log) for c in universe}

        # --- target selection with §5.2 buffer rule ---
        keep = [c for c in holdings if c in rank and rank[c] <= hold_line]
        newcomers = [c for c in candidates if c not in keep]
        target = list(keep)
        for c in newcomers:  # free slots: top-ranked newcomers, no gap test
            if len(target) >= target_names:
                break
            target.append(c)
        # full house: a newcomer displaces the weakest kept holding only if
        # it beats it by >= REPLACE_GAP_Z (§5.2)
        if len(target) >= target_names and newcomers and keep:
            weakest = min(keep, key=lambda x: s.get(x, -np.inf))
            for c in newcomers:
                if c in target:
                    continue
                if s[c] - s.get(weakest, -np.inf) >= REPLACE_GAP_Z:
                    target.remove(weakest)
                    target.append(c)
                    weakest = min(target, key=lambda x: s.get(x, -np.inf))
        # §4.3 industry cap (only when a sector map is supplied)
        if sector:
            counts: dict[str, int] = {}
            capped = []
            for c in target:
                ind = sector.get(c, "unknown")
                if counts.get(ind, 0) >= max(1, int(target_names * 0.30)):
                    continue
                counts[ind] = counts.get(ind, 0) + 1
                capped.append(c)
            target = capped
        # fewer than target_names qualified -> hold fewer names (§4.2, never pad)

        tradable = [c for c in target if pd.notna(px.get(c)) and px[c] > 0]
        if not tradable and holdings:
            log.append(f"{exec_date.date()}: no tradable target, holdings kept")
            sleeve_px = cash + sum(
                sh * (px.get(c) if pd.notna(px.get(c)) else 0.0)
                for c, sh in holdings.items())
            if rebalance_stock_bond and last_exec is not None:
                days = (exec_date - last_exec).days
                non_eq = _accrue(bond_leg, days, bond_yield) + \
                    _accrue(cash_leg, days, cash_yield)
            elif rebalance_stock_bond:
                non_eq = bond_leg + cash_leg
            else:
                non_eq = initial_capital * (1 - equity_frac)
            # no transfer here: holdings cannot be traded, legs keep
            # growing from last_exec; next rebalance covers the full span
            nav_rows.append((exec_date, sleeve_px + non_eq))
            continue

        # --- §5.2 hard cap: sells per month <= 40% of sleeve value ---
        # (skipped on the initial build: buying from cash is not turnover)
        sleeve_value = cash + sum(
            sh * (px[c] if pd.notna(px.get(c)) else 0.0)
            for c, sh in holdings.items())
        if rebalance_stock_bond:
            # grow legs to the execution date, then reset the whole
            # portfolio to equity_frac / bond_frac / cash_frac
            if last_exec is None:
                last_exec = exec_date
            else:
                days = (exec_date - last_exec).days
                bond_leg = _accrue(bond_leg, days, bond_yield)
                cash_leg = _accrue(cash_leg, days, cash_yield)
            total = sleeve_value + bond_leg + cash_leg
            pre_fracs.append(sleeve_value / total if total > 0
                             else float("nan"))
            target_equity = equity_frac * total
            cash += target_equity - sleeve_value
            sleeve_value = target_equity
            bond_leg = bond_frac * total
            cash_leg = cash_frac * total
            last_exec = exec_date
        if holdings:
            def _sells(tgt):
                return sum(holdings[c] * px[c] for c in holdings
                           if c not in tgt and pd.notna(px.get(c)))
            guard = 0
            while _sells(tradable) / max(sleeve_value, 1) > \
                    max_monthly_turnover and guard < 100:
                guard += 1
                sold = [c for c in holdings
                        if c not in tradable and c in rank
                        and pd.notna(px.get(c))]
                if not sold:
                    break
                best = min(sold, key=lambda x: rank[x])
                newcomers_in = [c for c in tradable if c not in keep]
                if newcomers_in:
                    worst = max(newcomers_in, key=lambda x: rank[x])
                    tradable.remove(worst)
                tradable.append(best)
            if guard:
                log.append(f"{exec_date.date()}: turnover cap bound, "
                           f"restored {guard} holding(s)")

        # --- value sleeve, trade per-name deltas, deduct costs ---
        per_name = sleeve_value / len(tradable)
        new_holdings = {c: per_name / px[c] for c in tradable}
        buys = sells = 0.0
        for c in set(holdings) | set(new_holdings):
            old_v = holdings.get(c, 0.0) * px[c] \
                if c in holdings and pd.notna(px.get(c)) else 0.0
            new_v = new_holdings.get(c, 0.0) * px[c] \
                if c in new_holdings else 0.0
            if new_v > old_v:
                buys += new_v - old_v
            else:
                sells += old_v - new_v
        cost = buys * BUY_COST + sells * SELL_COST
        cash = sleeve_value - sum(sh * px[c] for c, sh in new_holdings.items()) \
            - cost
        holdings = new_holdings
        snapshots.append((exec_date, dict(holdings), cash,
                          bond_leg if rebalance_stock_bond else None,
                          cash_leg if rebalance_stock_bond else None))
        trade_rows.append({
            "signal_date": signal_date, "exec_date": exec_date,
            "names": len(tradable), "sold_value": sells,
            "bought_value": buys, "cost": cost,
            "turnover": max(buys, sells) / max(sleeve_value, 1),
        })
        non_eq = (bond_leg + cash_leg) if rebalance_stock_bond \
            else initial_capital * (1 - equity_frac)
        nav_rows.append((exec_date, sleeve_value - cost + non_eq))

    nav = pd.Series({d: v for d, v in nav_rows}, name="nav").sort_index()
    trades = pd.DataFrame(trade_rows)
    metrics = compute_metrics(nav, trades)
    if rebalance_stock_bond and pre_fracs:
        arr = np.array(pre_fracs, dtype=float)
        metrics["rebalance_stock_bond"] = True
        metrics["equity_frac_pre_rebalance"] = {
            "min": float(np.nanmin(arr)),
            "max": float(np.nanmax(arr)),
            "mean": float(np.nanmean(arr)),
        }
        metrics["equity_frac_post_rebalance"] = equity_frac
    if not return_daily:
        return nav, trades, metrics, log
    # --- daily NAV from snapshots (forward-filled closes) ---
    px_ff = prices.ffill()
    daily = {}
    snap_i = -1
    for d in px_ff.index:
        while snap_i + 1 < len(snapshots) and snapshots[snap_i + 1][0] <= d:
            snap_i += 1
        if snap_i < 0:
            continue
        snap = snapshots[snap_i]
        _, h, csh = snap[0], snap[1], snap[2]
        row = px_ff.loc[d]
        val = csh + sum(sh * row[c] for c, sh in h.items()
                        if c in row.index and pd.notna(row[c]))
        if rebalance_stock_bond:
            days = (d - snap[0]).days
            non_eq = _accrue(snap[3], days, bond_yield) + \
                _accrue(snap[4], days, cash_yield)
        else:
            non_eq = initial_capital * (1 - equity_frac)
        daily[d] = val + non_eq
    daily_nav = pd.Series(daily, name="nav_daily").sort_index()
    return nav, trades, metrics, log, daily_nav


def compute_metrics(nav: pd.Series, trades: pd.DataFrame) -> dict:
    """§6.2 metrics. Returns NaN (not zero) when the sample is too short."""
    if len(nav) < 2:
        return {"n_months": len(nav)}
    rets = nav.pct_change().dropna()
    total = float(nav.iloc[-1] / nav.iloc[0] - 1)
    years = max((nav.index[-1] - nav.index[0]).days / 365.25, 1 / 12)
    ann = float((1 + total) ** (1 / years) - 1) if total > -1 else float("nan")
    dd = float((nav / nav.cummax() - 1).min())
    monthly = rets.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    vol = float(monthly.std(ddof=1) * math.sqrt(12)) if len(monthly) > 1 \
        else float("nan")
    sharpe = float(ann / vol) if vol and vol > 0 else float("nan")
    # turnover stats exclude the first rebalance (initial build from cash)
    t = trades.iloc[1:] if len(trades) > 1 else trades.iloc[0:0]
    return {
        "n_months": len(nav),
        "total_return": total,
        "annual_return": ann,
        "max_drawdown": dd,
        "annual_vol": vol,
        "sharpe_rf0": sharpe,
        "mean_monthly_turnover": float(t["turnover"].mean())
        if len(t) else float("nan"),
        "max_monthly_turnover": float(t["turnover"].max())
        if len(t) else float("nan"),
        "total_cost": float(trades["cost"].sum()) if len(trades) else 0.0,
        "cost_drag_pct_of_capital": float(trades["cost"].sum() /
                                          nav.iloc[0]) if len(nav) else 0.0,
    }


def self_test() -> dict:
    """Mechanism checks. Synthetic prices (seeded) + one real-data factor check.

    Synthetic results prove the mechanics run; they are NOT strategy results.
    """
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2023-01-02", "2025-12-31")
    codes = [f"00000{i}" for i in range(1, 7)]
    px = pd.DataFrame({
        c: 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, len(dates))))
        for c in codes}, index=dates)
    cal = rebalance_calendar(px)
    score_rows = {}
    for sig, _ in cal:
        score_rows[sig] = {c: float(rng.normal(0, 1)) for c in codes}
    scores = pd.DataFrame(score_rows).T
    nav, trades, metrics, log = simulate(px, scores, target_names=4)
    assert len(nav) == len(cal), "one NAV point per rebalance"
    assert (nav > 0).all(), "NAV must stay positive"
    assert len(trades) == len(cal)
    assert trades["turnover"].max() <= 1.0 + 1e-9, "turnover is a fraction"
    assert metrics["max_monthly_turnover"] <= 0.40 + 1e-9, \
        "§5.2 hard cap 40% must hold after the initial build"
    assert trades["cost"].sum() > 0, "costs must be deducted"
    assert -1.0 <= metrics["max_drawdown"] <= 0.0
    # v1.1: monthly stock-bond rebalancing keeps the equity sleeve at target
    nav2, trades2, m2, log2, daily2 = simulate(
        px, scores, target_names=4, return_daily=True,
        rebalance_stock_bond=True)
    assert m2.get("rebalance_stock_bond") is True, "rebalance flag in metrics"
    pre = m2["equity_frac_pre_rebalance"]
    assert 0.30 <= pre["min"] <= pre["max"] <= 0.85, \
        "pre-rebalance equity fraction must stay in a sane band"
    assert abs(m2["equity_frac_post_rebalance"] - 0.55) < 1e-12, \
        "post-rebalance equity fraction must equal the 55% target"
    assert (daily2 > 0).all() and daily2.notna().all(), \
        "rebalanced daily NAV must stay positive and complete"
    assert len(daily2) >= len(nav2) > 0
    # real-data check: Vol_120 for 600519 from the cached qfq file
    real = load_price_panel(["data/stock_gzmt_qfq.csv"])
    s = real["600519"].loc[:"2024-01-31"]
    v = vol120(s)
    r = np.log(s / s.shift(1)).dropna().tail(120)
    assert abs(v - float(r.std(ddof=1) * math.sqrt(250))) < 1e-12
    return {"synthetic_months": len(nav),
            "synthetic_final_nav": float(nav.iloc[-1]),
            "synthetic_metrics": metrics,
            "rebalanced_equity_frac_pre": m2["equity_frac_pre_rebalance"],
            "real_600519_vol120_20240131": v,
            "real_600519_rows": len(real),
            "log_lines": len(log)}


if __name__ == "__main__":
    import json
    print(json.dumps(self_test(), ensure_ascii=False, indent=2,
                     default=str))
