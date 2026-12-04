"""Decompose the v1.2a (method-A) performance gap vs v1.2.

Analysis only: no strategy change, no full-backtest rerun, no tushare,
no writes to data_tushare/ or existing backtest outputs. Counterfactuals
work by masking cells of the *existing* v1.2a scores.csv and re-running
``backtest_engine.simulate`` with the exact v1.2a call parameters.

Method (see reports/decompose-v1.2a.md for the full write-up):
  1. Reproduce v1.2a full-window daily-NAV metrics from scores.csv.
  2. Re-derive per-stock-month class availability (value/quality/lowvol/
     dividend) by replaying the ``factors.build_scores`` loop and capturing
     the intermediate class series; validate predicted scored sets against
     scores.csv for both versions.
  3. Classify "newly scored" stocks (scored in v1.2a, not in v1.2) by which
     factor classes they miss; top-40 proxy shares by group and year.
  4. Counterfactuals: mask one group at a time out of the v1.2a scores and
     re-simulate; window 2018-02..2026-11, NAV rebased at the 2018-01-31
     month-end value (=1). Annual return + annual excess vs CSI300 TR.
  5. Group next-month returns from the top-40 proxy (equal-weight).

Outputs: logs/decompose_v12a_*.csv ; report reports/decompose-v1.2a.md
"""
from __future__ import annotations

import json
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
OUT = ROOT / "backtest_v1_2a" / "full"
OUT12 = ROOT / "backtest_v1_2" / "full"
LOGDIR = ROOT / "logs"
LOGDIR.mkdir(parents=True, exist_ok=True)

INITIAL = 1_000_000.0
EQUITY_FRAC, BOND_FRAC, CASH_FRAC = 0.55, 0.35, 0.10
BOND_YIELD, CASH_YIELD = 0.025, 0.015
RF = 0.015
CLASSES = ["value", "quality", "lowvol", "dividend"]
W = dict(fc.WEIGHTS)


# ------------------------------------------------------------------ helpers
def metrics_from_daily_nav(nav: pd.Series, rf: float = RF) -> dict:
    nav = nav.dropna()
    rets = nav.pct_change().dropna()
    total = float(nav.iloc[-1] / nav.iloc[0] - 1)
    years = max((nav.index[-1] - nav.index[0]).days / 365.25, 1 / 12)
    ann = float((1 + total) ** (1 / years) - 1)
    dd = nav / nav.cummax() - 1
    vol = float(rets.std(ddof=1) * np.sqrt(250))
    return {
        "n_days": len(nav), "start": str(nav.index[0].date()),
        "end": str(nav.index[-1].date()), "years": round(years, 2),
        "total_return": total, "annual_return": ann,
        "max_drawdown": float(dd.min()), "annual_vol": vol,
        "sharpe": float((ann - rf) / vol) if vol > 0 else float("nan"),
        "n_months": len(nav.resample("ME").last()),
    }


def window_metrics(nav_daily: pd.Series, bench_daily: pd.Series,
                   base_date="2018-01-31"):
    """Window 2018-02..2026-11, NAV rebased at base_date month-end (=1).

    base value: daily NAV on base_date if present, else initial capital
    (v1.2 scores have no pre-2018-02 daily NAV; their first daily NAV on
    2018-02-01 is 999,566, i.e. 0.04% below initial capital, so the
    approximation moves the annualised figure by <0.01pp/yr).
    Annual return is the 106-month compound; annual excess is the
    arithmetic mean monthly excess x12 (same definition as the runners'
    monthly_win_and_capture), over Feb 2018..Nov 2026 (106 months).
    """
    nav = nav_daily.dropna()
    base = pd.Timestamp(base_date)
    if base in nav.index:
        base_val = float(nav.loc[base])
    else:
        base_val = INITIAL
    end = nav.index[-1]
    n_months = 106  # Feb 2018 .. Nov 2026
    ann = float((float(nav.iloc[-1]) / base_val) ** (12 / n_months) - 1)
    m_nav = nav.loc[base:].resample("ME").last().pct_change().dropna()
    m_b = bench_daily.loc[base:].resample("ME").last().pct_change().dropna()
    j = pd.DataFrame({"s": m_nav, "b": m_b}).dropna()
    # keep only Feb 2018..Nov 2026 months (106)
    j = j.loc["2018-02-01":"2026-11-30"]
    excess = float((j["s"] - j["b"]).mean() * 12) if len(j) else float("nan")
    bench_ann = float((float(bench_daily.loc[bench_daily.index <= end].iloc[-1])
                       / float(bench_daily.loc[base])) ** (12 / n_months) - 1) \
        if base in bench_daily.index else float("nan")
    return {"annual_return": ann, "annual_excess_vs_csi300": excess,
            "bench_annual_return": bench_ann, "n_months": len(j),
            "base_value": base_val, "end_value": float(nav.iloc[-1]),
            "max_drawdown_window": float(
                (nav.loc[base:] / nav.loc[base:].cummax() - 1).min())}


# ------------------------------------------------------- replay class flags
def replay_class_flags(codes, signal_dates, close, amount, fin_cache,
                       annual_dps, ex_dps, sector, daily_basic):
    """Replay factors.build_scores, capturing per-(signal, code) class NaN
    flags, the quality bottom-decile flag, and predicted scores under both
    require_all_classes settings. Returns (flags, pred12, predA, diag_rows).

    flags: DataFrame indexed by signal date, columns MultiIndex
    (code, class) of bool "class value is NaN" + (code, 'q_bottom10').
    This is a line-for-line replay of build_scores (factors.py); only the
    capture is added, no rule is changed.
    """
    logret = np.log(close / close.shift(1))
    flag_rows, flag_pre_rows, pred12_rows, predA_rows = {}, {}, {}, {}
    diag_rows = []
    for sig in signal_dates:
        px = close.loc[:sig]
        if len(px) < 130:
            continue
        price = px.iloc[-1]
        eligible = replay_class_flags._mu.get(sig, codes)
        eligible = [c for c in eligible if c in close.columns]
        r = logret.loc[:sig]
        vol = r.tail(120).std(ddof=1) * np.sqrt(250) if len(r) >= 100 \
            else pd.Series(np.nan, index=close.columns)
        amt60 = amount.loc[:sig].tail(60)
        amt_mean, amt_n = amt60.mean(), amt60.count()
        first_date = close.apply(lambda s: s.first_valid_index())
        fac = {c: {} for c in eligible}
        for c in eligible:
            if pd.isna(price.get(c)):
                continue
            fd = first_date.get(c)
            if fd is None or fd > sig - pd.Timedelta(days=182):
                continue
            if amt_n.get(c, 0) < 40 or amt_mean.get(c, np.nan) < fc.TURNOVER_MIN:
                continue
            db_row = None
            if daily_basic is not None:
                db_row = pit.daily_basic_at(daily_basic, c, sig)
                if db_row is None:
                    continue
                tot, cir = db_row.get("total_mv", np.nan), db_row.get("circ_mv", np.nan)
                if pd.isna(tot) or tot < pit.TOTAL_MV_MIN_WAN:
                    continue
                if pd.isna(cir) or cir < pit.CIRC_MV_MIN_WAN:
                    continue
            fin = fin_cache.get(c)
            p = float(price[c])
            if p <= 0:
                continue
            ep = bpp = dy = np.nan
            pe = db_row.get("pe_ttm", np.nan)
            if pd.notna(pe) and pe > 0:
                ep = 1.0 / float(pe)
            pb = db_row.get("pb", np.nan)
            if pd.notna(pb) and pb > 0:
                bpp = 1.0 / float(pb)
            dv = db_row.get("dv_ttm", np.nan)
            if pd.notna(dv):
                dy = float(dv) / 100.0
            fac[c]["ep"], fac[c]["bp"], fac[c]["dy"] = ep, bpp, dy
            roe = cf = db = np.nan
            if fin:
                ra = fin["roe_annual"].loc[:sig]
                if len(ra):
                    roe = float(ra.iloc[-1])
                cr = fin["cf_ret"].loc[:sig]
                if len(cr):
                    cf = float(cr.iloc[-1])
                dr = fin["debt_ratio"].loc[:sig]
                if len(dr):
                    db = float(dr.iloc[-1])
            fac[c]["roe"], fac[c]["cf"], fac[c]["debt"] = roe, cf, db
            fac[c]["vol"] = float(vol.get(c, np.nan)) if c in vol.index else np.nan
            yrs, cv, pay, dy3 = np.nan, np.nan, np.nan, np.nan
            if c in daily_basic:
                comp = pit.annual_dv_ttm(daily_basic[c])
                comp = comp[comp.index < sig.year] / 100.0
                last5 = comp.tail(5)
                if len(last5) >= 3:
                    yrs = float((last5 > 0).sum())
                    mu = float(last5.mean())
                    cv = float(last5.std(ddof=1) / mu) if mu > 0 else np.nan
                    if mu == 0:
                        cv = float(last5.max() + 1.0) if len(last5) else np.nan
                    dy3 = float(last5.tail(3).mean())
            fac[c]["divyrs"], fac[c]["divcv"], fac[c]["payout"], fac[c]["dy3"] = \
                yrs, cv, pay, dy3
        F = pd.DataFrame(fac).T
        F = F.dropna(how="all")

        def class_mean(df, cols):
            sub = df[cols].copy()
            z = pd.DataFrame({col: fc._zscore(fc._winsorize(sub[col]))
                              for col in cols})
            z = pd.DataFrame({col: fc._neutralize(z[col], sector)
                              for col in cols})
            return z.mean(axis=1, skipna=True).where(z.notna().any(axis=1))

        value = class_mean(F, ["ep", "bp", "dy"])
        Fq = F.copy()
        Fq["debt"] = -Fq["debt"]
        quality = class_mean(Fq, ["roe", "cf", "debt"])
        lowvol = fc._neutralize(fc._zscore(-fc._winsorize(F["vol"])), sector)
        Fd = F.copy()
        Fd["divcv"] = -Fd["divcv"]
        dividend = class_mean(Fd, ["divyrs", "divcv", "payout", "dy3"])
        comp = pd.DataFrame({"value": value, "quality": quality,
                             "lowvol": lowvol, "dividend": dividend})
        q_bottom = pd.Series(False, index=comp.index)
        if quality.notna().sum() >= 10:
            q10 = quality.quantile(0.10)
            q_bottom = quality < q10
        # pre-exclusion flags (needed for the bottom-decile "would-be"
        # group: after the exclusion below, those stocks look missing
        # on all four classes, which would hide them)
        flag_pre = pd.DataFrame({k: comp[k].isna() for k in CLASSES})
        flag_pre["q_bottom10"] = q_bottom.reindex(flag_pre.index).fillna(False)
        flag_pre_rows[sig] = flag_pre
        if quality.notna().sum() >= 10:
            comp.loc[q_bottom] = np.nan
        score12 = comp.dropna().apply(
            lambda row: sum(W[k] * row[k] for k in W), axis=1)
        wsum = comp.notna().mul(pd.Series(W)).sum(axis=1)
        scoreA = (comp.mul(pd.Series(W)).sum(axis=1, skipna=True) / wsum
                  ).where(wsum > 0.5)
        flag = pd.DataFrame({k: comp[k].isna() for k in CLASSES})
        flag["q_bottom10"] = q_bottom.reindex(flag.index).fillna(False)
        flag_rows[sig] = flag
        pred12_rows[sig] = score12
        predA_rows[sig] = scoreA
        diag_rows.append({"signal_date": sig, "with_factors": int(F.shape[0]),
                          "n_value": int(value.notna().sum()),
                          "n_quality": int(quality.notna().sum()),
                          "n_lowvol": int(lowvol.notna().sum()),
                          "n_dividend": int(dividend.notna().sum()),
                          "pred_scored12": int(score12.notna().sum()),
                          "pred_scoredA": int(scoreA.notna().sum())})
        print(f"  replay {sig.date()} with_factors={len(F)} "
              f"pred12={len(score12)} predA={scoreA.notna().sum()}", flush=True)
    return flag_rows, flag_pre_rows, pred12_rows, predA_rows, pd.DataFrame(diag_rows)


def run_sim(scores, close, sector):
    be.HOLD_RANK_FRAC, be.REPLACE_GAP_Z = 0.70, 1.0
    res = be.simulate(close, scores, initial_capital=INITIAL,
                      target_names=40, equity_frac=EQUITY_FRAC,
                      sector=sector or None, return_daily=True,
                      rebalance_stock_bond=True, bond_frac=BOND_FRAC,
                      cash_frac=CASH_FRAC, bond_yield=BOND_YIELD,
                      cash_yield=CASH_YIELD)
    nav_m, trades, eng_metrics, elog, nav_d = res
    return nav_d, trades, eng_metrics


def main():
    print("== load scores / benchmarks ==", flush=True)
    scoresA = pd.read_csv(OUT / "scores.csv", index_col=0, parse_dates=True)
    scores12 = pd.read_csv(OUT12 / "scores.csv", index_col=0, parse_dates=True)
    scoresA.columns = scoresA.columns.astype(str).str.zfill(6)
    scores12.columns = scores12.columns.astype(str).str.zfill(6)
    scores12 = scores12.reindex(columns=scoresA.columns)
    assert (scoresA.index == scores12.index).all(), "score indexes differ"
    bench = pd.read_csv(OUT / "benchmarks.csv", index_col=0, parse_dates=True)["csi300"]
    navA_daily = pd.read_csv(OUT / "nav_daily.csv", index_col=0,
                             parse_dates=True).iloc[:, 0]
    nav12_daily = pd.read_csv(OUT12 / "nav_daily.csv", index_col=0,
                              parse_dates=True).iloc[:, 0]

    print("== load price panels + factor inputs (same as runner) ==", flush=True)
    all_codes = pit.load_all_universe()
    monthly_universe = pit.load_monthly_universes()
    prefer_sina, vendor_rows = fc.qfq_vendor_check(all_codes)
    close, amount = fc.load_price_panels(all_codes, prefer_sina=prefer_sina)
    codes = [c for c in all_codes if c in close.columns]
    fin_cache = {}
    for c in codes:
        f = fc.load_financials(c)
        if f is not None:
            fin_cache[c] = f
    annual_dps, ex_dps = fc.load_annual_dps(codes)
    sector_raw = fc.load_sector_map(codes)
    sector = {c: sector_raw.get(c, f"__none_{c}") for c in codes}
    daily_basic = pit.load_daily_basic(codes)
    print(f"universe {len(all_codes)} priced {len(codes)} "
          f"fin {len(fin_cache)} daily_basic {len(daily_basic)}", flush=True)

    calendar = be.rebalance_calendar(close)
    signal_dates = [s for s, _ in calendar if s.year >= 2015]
    print(f"signal months: {len(signal_dates)} "
          f"{signal_dates[0].date()}..{signal_dates[-1].date()}", flush=True)

    # ---- step 1: reproduce v1.2a full window from scores.csv ----
    print("== step 1: reproduce v1.2a ==", flush=True)
    nav_rep, tr_rep, m_rep = run_sim(scoresA, close, sector)
    rep_metrics = metrics_from_daily_nav(nav_rep)
    print("reproduced full-window:", json.dumps(rep_metrics, ensure_ascii=False),
          flush=True)
    print("published v1.2a strategy: ann 0.03565 dd -0.21518", flush=True)
    with open(LOGDIR / "decompose_v12a_reproduction.json", "w") as f:
        json.dump({"reproduced_daily_nav": rep_metrics,
                   "published_strategy_ann": 0.03564772039672026,
                   "published_strategy_dd": -0.2151814414309544,
                   "engine_metrics_reproduced": m_rep}, f,
                  ensure_ascii=False, indent=2, default=str)
    nav_rep.to_csv(LOGDIR / "decompose_v12a_nav_reproduced.csv",
                   encoding="utf-8-sig")

    # ---- step 2: replay class flags ----
    print("== step 2: replay class flags ==", flush=True)
    replay_class_flags._mu = monthly_universe
    flag_rows, flag_pre_rows, pred12_rows, predA_rows, diag_pred = \
        replay_class_flags(codes, signal_dates, close, amount, fin_cache,
                           annual_dps, ex_dps, sector, daily_basic)
    diag_pred.to_csv(LOGDIR / "decompose_v12a_replay_diag.csv", index=False)
    # validate predicted scored sets vs scores.csv
    val_rows = []
    for sig in signal_dates:
        for name, pred, actual in (("v1.2", pred12_rows.get(sig), scores12),
                                   ("v1.2a", predA_rows.get(sig), scoresA)):
            if pred is None:
                continue
            pset = set(pred.dropna().index)
            aset = set(actual.loc[sig].dropna().index) if sig in actual.index else set()
            val_rows.append({"signal_date": sig, "version": name,
                             "pred_n": len(pset), "actual_n": len(aset),
                             "pred_only": len(pset - aset),
                             "actual_only": len(aset - pset)})
    val = pd.DataFrame(val_rows)
    val.to_csv(LOGDIR / "decompose_v12a_replay_validation.csv", index=False)
    print(val.groupby("version")[["pred_only", "actual_only"]].sum(), flush=True)
    print("months with any mismatch:",
          int(((val["pred_only"] > 0) | (val["actual_only"] > 0)).sum()),
          "of", len(val), flush=True)

    # ---- step 3: classify newly scored stocks ----
    print("== step 3: classify newly scored ==", flush=True)
    # build long classification table
    recs = []
    for sig in signal_dates:
        flag = flag_rows.get(sig)
        if flag is None:
            continue
        a = scoresA.loc[sig].dropna()
        b = scores12.loc[sig].dropna()
        new_codes = [c for c in a.index if c not in set(b.index)]
        for c in new_codes:
            miss = tuple(k for k in CLASSES
                         if c in flag.index and bool(flag.loc[c, k]))
            if miss == ("dividend",):
                grp = "div_only"
            elif miss == ("quality",):
                grp = "qual_only"
            elif set(miss) == {"dividend", "quality"}:
                grp = "both"
            else:
                grp = "other:" + "+".join(miss) if miss else "other:none?"
            recs.append({"signal_date": sig, "code": c, "group": grp,
                         "miss": "+".join(miss),
                         "score_a": float(a.loc[c]),
                         "q_bottom10": bool(flag.loc[c, "q_bottom10"])
                         if c in flag.index else False})
        # also record top-40 proxy composition for this month
    cls = pd.DataFrame(recs)
    cls.to_csv(LOGDIR / "decompose_v12a_newly_scored.csv", index=False)
    # top-40 proxy shares (only months present in scores.csv: the replay
    # skips months with <130 price rows, so signal_dates starts 2015-01)
    sig_list = [s for s in signal_dates if s in scoresA.index]
    top_rows = []
    for sig in sig_list:
        a = scoresA.loc[sig].dropna().sort_values(ascending=False)
        top40 = list(a.index[:40])
        bset = set(scores12.loc[sig].dropna().index)
        grp_of = {r["code"]: r["group"] for _, r in
                  cls[cls["signal_date"] == sig].iterrows()}
        counts = {"old": 0, "div_only": 0, "qual_only": 0, "both": 0, "other": 0}
        for c in top40:
            if c in bset:
                counts["old"] += 1
            else:
                g = grp_of.get(c, "other?")
                counts["div_only" if g == "div_only" else
                       "qual_only" if g == "qual_only" else
                       "both" if g == "both" else "other"] += 1
        top_rows.append({"signal_date": sig, "n_scored_a": len(a),
                         "n_scored_12": len(bset),
                         "n_new": len(a) - len(bset),
                         "top40_old": counts["old"],
                         "top40_div_only": counts["div_only"],
                         "top40_qual_only": counts["qual_only"],
                         "top40_both": counts["both"],
                         "top40_other": counts["other"]})
    top = pd.DataFrame(top_rows)
    top.to_csv(LOGDIR / "decompose_v12a_top40_proxy.csv", index=False)
    print(top.describe().loc[["mean"]].T, flush=True)

    # group lookup: (sig, code) -> group
    grp_lookup = {(r["signal_date"], r["code"]): r["group"]
                  for _, r in cls.iterrows()}
    new_set = set(grp_lookup.keys())
    qual_missing = {(s, c) for (s, c), g in grp_lookup.items()
                    if g in ("qual_only", "both")}
    div_missing = {(s, c) for (s, c), g in grp_lookup.items()
                   if g in ("div_only", "both")}

    # ---- step 4: counterfactuals ----
    print("== step 4: counterfactuals ==", flush=True)
    bench_w = bench  # CSI300 TR daily NAV from v1.2a benchmarks.csv

    def mask_scores(keys):
        sc = scoresA.copy()
        for (sig, code) in keys:
            if sig in sc.index and code in sc.columns:
                sc.loc[sig, code] = np.nan
        return sc

    variants = [
        ("a_baseline_v12a", scoresA),
        ("b_mask_div_only", mask_scores({k for k, g in grp_lookup.items()
                                         if g == "div_only"})),
        ("c_mask_qual_only", mask_scores({k for k, g in grp_lookup.items()
                                          if g == "qual_only"})),
        ("d_mask_both", mask_scores({k for k, g in grp_lookup.items()
                                     if g == "both"})),
        ("e_mask_all_new", mask_scores(new_set)),
        ("f_mask_all_qual_missing", mask_scores(qual_missing)),
        ("g_mask_all_div_missing", mask_scores(div_missing)),
        ("h_v12_scores_direct", scores12),
    ]
    cf_rows = []
    for name, sc in variants:
        nav_d, tr, m = run_sim(sc, close, sector)
        wm = window_metrics(nav_d, bench_w)
        cf_rows.append({"variant": name, "annual_return_window": wm["annual_return"],
                        "annual_excess_vs_csi300": wm["annual_excess_vs_csi300"],
                        "bench_annual_return": wm["bench_annual_return"],
                        "n_months": wm["n_months"],
                        "base_value": wm["base_value"],
                        "end_value": wm["end_value"],
                        "max_drawdown_window": wm["max_drawdown_window"],
                        "mean_monthly_turnover": m.get("mean_monthly_turnover")})
        nav_d.to_csv(LOGDIR / f"decompose_v12a_nav_{name}.csv",
                     encoding="utf-8-sig")
        print(name, {k: round(v, 4) if isinstance(v, float) else v
                     for k, v in cf_rows[-1].items()}, flush=True)
    cf = pd.DataFrame(cf_rows)
    base_ann = float(cf.loc[cf["variant"] == "a_baseline_v12a",
                            "annual_return_window"].iloc[0])
    cf["drag_vs_baseline_pp"] = (cf["annual_return_window"] - base_ann) * 100
    cf.to_csv(LOGDIR / "decompose_v12a_counterfactuals.csv", index=False)

    # ---- step 5: group next-month returns (top-40 proxy) ----
    print("== step 5: group returns ==", flush=True)
    sigs = [s for s in signal_dates if s in scoresA.index]
    mret_rows = []
    for i, sig in enumerate(sigs[:-1]):
        nxt = sigs[i + 1]
        a = scoresA.loc[sig].dropna().sort_values(ascending=False)
        top40 = list(a.index[:40])
        bset = set(scores12.loc[sig].dropna().index)
        px0, px1 = close.loc[:sig].iloc[-1], close.loc[:nxt].iloc[-1]
        for c in top40:
            if c not in px0.index or pd.isna(px0.get(c)) or pd.isna(px1.get(c)) \
                    or px0[c] <= 0:
                continue
            g = "old" if c in bset else grp_lookup.get((sig, c), "other?")
            if g.startswith("other"):
                g = "other"
            mret_rows.append({"signal_date": sig, "next_signal": nxt,
                              "code": c, "group": g,
                              "ret_next_month": float(px1[c] / px0[c] - 1)})
        # bottom-decile-quality would-be group (excluded in both versions):
        # use PRE-exclusion flags: post-exclusion, these stocks look
        # missing on all four classes.
        flag = flag_pre_rows.get(sig)
        if flag is not None:
            comp_codes = [c for c in flag.index
                          if bool(flag.loc[c, "q_bottom10"])
                          and not bool(flag.loc[c, "value"])
                          and not bool(flag.loc[c, "lowvol"])
                          and not bool(flag.loc[c, "dividend"])]
            for c in comp_codes:
                if c not in px0.index or pd.isna(px0.get(c)) \
                        or pd.isna(px1.get(c)) or px0[c] <= 0:
                    continue
                mret_rows.append({"signal_date": sig, "next_signal": nxt,
                                  "code": c, "group": "q_bottom10_wouldbe",
                                  "ret_next_month": float(px1[c] / px0[c] - 1)})
    mr = pd.DataFrame(mret_rows)
    mr.to_csv(LOGDIR / "decompose_v12a_group_returns_long.csv", index=False)
    # monthly equal-weight group returns, window 2018-02..2026-11 signals
    # (signal 2018-01-31 -> return month Feb 2018, ..., signal 2026-10-30
    # -> return month Nov 2026)
    mgrp = mr.groupby(["signal_date", "group"])["ret_next_month"].mean().unstack()
    mgrp.to_csv(LOGDIR / "decompose_v12a_group_returns_monthly.csv")
    # benchmark monthly return aligned to signal dates: the return of the
    # month following signal t is bench[next_signal]/bench[t] - 1.
    bench_sig = bench.reindex(pd.DatetimeIndex(sigs)).ffill()
    bm_m = bench_sig.shift(-1) / bench_sig - 1
    bm_m = bm_m.dropna()
    summ = []
    win = mgrp.loc["2018-01-31":"2026-10-30"]
    for g in win.columns:
        s = win[g].dropna()
        summ.append({"group": g, "n_months": len(s),
                     "mean_monthly_ret_pct": float(s.mean() * 100),
                     "ann_mean_monthly_x12_pct": float(s.mean() * 12 * 100),
                     "ann_geometric_pct": float(((1 + s).prod() ** (12 / len(s)) - 1) * 100)
                     if len(s) else float("nan"),
                     "mean_excess_vs_bench_pp_m": float(
                         (s - bm_m.reindex(s.index)).mean() * 100)})
    gsum = pd.DataFrame(summ)
    gsum.to_csv(LOGDIR / "decompose_v12a_group_returns_summary.csv", index=False)
    print(gsum.to_string(), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
