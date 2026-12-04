"""Stage-3 factor construction (v1).

Builds monthly composite scores from cached data only (no network here):
- prices: data/stock_<code>_qfq.csv (Eastmoney, qfq close + amount)
- financials: data/fin_analysis_<code>.csv (Sina quarterly indicators)
- dividends: data/dividend_<yyyymmdd>.csv (stock_fhps_em, whole-market plans)
- industry (optional): data/spot_em.csv, column 行业 (CURRENT industry only)

Point-in-time discipline (design §1.3):
- Prices/factors use signal-date close and earlier only.
- Financials use a DISCLOSURE-DATE proxy, not the report period: Sina's
  indicator table has no announcement date, so disclosure = report date +
  a conservative lag (Q1 +60d, H1 +90d, Q3 +60d, annual +120d = Apr-30
  deadline). This is later than the true deadline for Q1-Q3, so it cannot
  look ahead; it may lag the true disclosure by up to ~1 month (disclosed).
- Dividends use 除权除息日 (ex-date) <= signal date.
- Constituents are the 2026-12-01 CURRENT CSI300 snapshot (no historical
  membership table exists in akshare) -> survivorship bias upward, disclosed
  in the report; main window is the recent 5 years to limit it.

v1 simplifications vs design §2 (all disclosed in the report):
- ROE uses the latest disclosed ANNUAL report's 净资产收益率 (not a TTM
  reconstruction: net-asset levels are not in the Sina table, so a TTM ROE
  cannot be built without share counts).
- FCF/资产比 is proxied by 资产的经营现金流量回报率 (operating-CF return
  on assets, latest disclosed quarter); capex is not in the Sina table.
- No historical market-cap series (no share counts) -> the §1.2 total/free
  market-cap screens are NOT applied in v1; only the turnover screen
  (60d mean amount >= CNY 20m) is applied. ST screen uses the current
  constituent names (no ST in the 2026-12-01 snapshot; no historical ST
  series exists in akshare).
- Industry neutralisation + 30% cap apply only if spot_em.csv exists;
  otherwise both are skipped and disclosed.
- Dividend sustainability uses annual DPS aggregated from fhps plans
  (DPS = 现金分红-现金分红比例 / 10, summed per ex-date calendar year).
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# Manual data-quality exclusions (v1): none currently — the vendor-agreement
# guard below (qfq_vendor_check) handles corrupt series by switching the
# affected names to Sina qfq instead of excluding them. Kept as an override.
EXCLUDE_CODES = set()
# Conservative disclosure lags (days after report-period end), by quarter.
LAG_DAYS = {3: 60, 6: 90, 9: 60, 12: 120}
TURNOVER_MIN = 20_000_000.0  # §1.2: 60d mean amount >= CNY 20m
WEIGHTS = {"value": 0.30, "quality": 0.25, "lowvol": 0.25, "dividend": 0.20}


def load_price_panels(codes, prefer_sina=None):
    """Return (close, amount) panels, forward-filled within each series.

    Source priority per code: the built ``*_qfq_final.csv`` (see
    src/build_final_prices.py) > Eastmoney qfq file (verified exact vs TX)
    > Sina qfq file (only for codes in prefer_sina, where TX is corrupt) >
    Tencent qfq file.

    Why a built file: Tencent qfq is WRONG before 2021 -- its adjustment is
    additive (close minus cumulative future cash dividends), so early prices
    go negative for high-dividend names (600519: -79.57 at 2015-12-31; 52/800
    files contain non-positive closes). It is exact vs Eastmoney only for
    2021-2026. The final file splices Sina qfq (internally consistent step
    -function factors, 2015-2020, re-based to the TX anchor over the 2021
    overlap) with TX qfq (2021-2026), uses Sina whole-window for the 271
    vendor-flagged names, and carries one manual repair (688615 2-for-1
    missed by both vendors' factor tables, ex-date 2024-10-09).
    Forward-fill carries the last close across suspensions (design §5.4:
    suspended holdings are carried at the pre-suspension close). A series
    ends at its last row (delisting): after that the price stays NaN and
    the name is written off at the next rebalance (disclosed).
    """
    prefer_sina = prefer_sina or set()
    closes, amounts = {}, {}
    for code in codes:
        if code in EXCLUDE_CODES:
            log.warning("excluded (manual data-quality override): %s", code)
            continue
        p = DATA / f"stock_{code}_qfq_final.csv"
        if not p.exists():
            p = DATA / f"stock_{code}_qfq.csv"
        if not p.exists() and code in prefer_sina:
            p = DATA / f"stock_{code}_sina_qfq.csv"
        if not p.exists():
            # Tencent fallback file (EM-compatible columns; qfq verified to
            # match EM exactly for 600519, see fetch_prices_tx.py).
            p = DATA / f"stock_{code}_tx_qfq.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p, encoding="utf-8-sig")
        if "sina_qfq" in p.name:
            df = df.rename(columns={"date": "日期", "close": "收盘",
                                    "amount": "成交额"})
            df["股票代码"] = code
        df["date"] = pd.to_datetime(df["日期"])
        df = df.sort_values("date").drop_duplicates("date")
        closes[code] = df.set_index("date")["收盘"]
        amounts[code] = df.set_index("date")["成交额"]
    close = pd.DataFrame(closes).sort_index()
    amount = pd.DataFrame(amounts).sort_index()
    # Quarantine corrupt prints: TX qfq occasionally emits non-positive
    # closes (e.g. 000408, 600188 in early 2021: negative OHLC with normal
    # volume/amount — an adjustment artefact, not a real price). A price
    # <= 0 can never be traded; treat it as missing so log-returns and
    # volatilities are not poisoned (ffill below carries the last good close).
    n_bad = int((close <= 0).sum().sum())
    if n_bad:
        log.warning("quarantined %d non-positive closes", n_bad)
        close = close.mask(close <= 0)
    close = close.ffill()
    return close, amount


def _quarterly_incremental(fin):
    """Reconstruct single-quarter EPS from YTD-cumulative quarterly EPS.

    Sina quarterly 摊薄每股收益 is cumulative within the year for Q2/Q3/Q4
    reports (Q4 = full-year EPS). Incremental Q_n = YTD_n - YTD_{n-1}.
    Returns a Series indexed by report date of single-quarter EPS.
    """
    eps = fin["摊薄每股收益(元)"].astype(float)
    out = {}
    by_year = {}
    for d, v in eps.items():
        by_year.setdefault(d.year, {})[d.month] = v
    for y, qs in by_year.items():
        prev = 0.0
        for m in (3, 6, 9, 12):
            if m in qs and pd.notna(qs[m]):
                out[pd.Timestamp(y, m, 1) + pd.offsets.MonthEnd(0)] = qs[m] - prev
                prev = qs[m]
    # map back to actual report dates (month-end)
    s = pd.Series(out)
    s.index = pd.to_datetime(s.index)
    return s


def load_financials(code):
    """Parse one stock's Sina quarterly table into point-in-time series.

    Returns dict of Series indexed by DISCLOSURE (proxy) date:
      eps_ttm, bps, roe_annual, cf_ret, debt_ratio, eps_annual (by report year)
    """
    p = DATA / f"fin_analysis_{code}.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, encoding="utf-8-sig")
    df["report_date"] = pd.to_datetime(df["日期"])
    df = df.sort_values("report_date").drop_duplicates("report_date")
    df = df.set_index("report_date")
    # disclosure proxy date per row
    disc = pd.Series(
        [d + pd.Timedelta(days=LAG_DAYS.get(d.month, 90)) for d in df.index],
        index=df.index)
    eps_q = _quarterly_incremental(df)
    # EPS_TTM: sum of last 4 single-quarter EPS as of each disclosure date
    eps_ttm = {}
    q_dates = sorted(eps_q.index)
    for d in df.index:
        dd = disc.loc[d]
        past = [q for q in q_dates if q <= d]
        if len(past) >= 4:
            eps_ttm[dd] = float(eps_q.loc[past[-4:]].sum())
    eps_ttm = pd.Series(eps_ttm).sort_index()
    eps_ttm = eps_ttm[~eps_ttm.index.duplicated(keep="last")]
    bps = pd.Series(df["每股净资产_调整后(元)"].astype(float).values, index=disc.values)
    bps = bps[~bps.index.duplicated(keep="last")].sort_index()
    debt = pd.Series(df["资产负债率(%)"].astype(float).values, index=disc.values)
    debt = debt[~debt.index.duplicated(keep="last")].sort_index()
    cfret = pd.Series(df["资产的经营现金流量回报率(%)"].astype(float).values,
                      index=disc.values)
    cfret = cfret[~cfret.index.duplicated(keep="last")].sort_index()
    # annual ROE: only Q4 rows
    ann = df[df.index.month == 12]
    roe_ann = pd.Series(ann["净资产收益率(%)"].astype(float).values,
                        index=[disc.loc[d] for d in ann.index])
    roe_ann = roe_ann[~roe_ann.index.duplicated(keep="last")].sort_index()
    eps_ann = pd.Series(ann["摊薄每股收益(元)"].astype(float).values,
                        index=ann.index.year)
    eps_ann = eps_ann[~eps_ann.index.duplicated(keep="last")].sort_index()
    return {"eps_ttm": eps_ttm, "bps": bps, "roe_annual": roe_ann,
            "cf_ret": cfret, "debt_ratio": debt, "eps_annual": eps_ann}


def load_annual_dps(codes):
    """Annual DPS per stock from fhps plan files, keyed by ex-date calendar year.

    DPS_year = sum over plans with 除权除息日 in that year of
    现金分红-现金分红比例 / 10. Returns {code: Series year -> DPS}.
    Also returns the per-plan ex-date DPS series for DY_TTM.
    """
    import glob
    annual, ex_series = {}, {}
    for f in sorted(glob.glob(str(DATA / "dividend_*.csv"))):
        try:
            df = pd.read_csv(f, encoding="utf-8-sig")
        except Exception as e:
            log.warning("cannot read %s: %s", f, e)
            continue
        if "代码" not in df.columns or "现金分红-现金分红比例" not in df.columns:
            continue
        df["code"] = df["代码"].astype(str).str.zfill(6)
        df["dps"] = pd.to_numeric(df["现金分红-现金分红比例"], errors="coerce") / 10.0
        df["ex"] = pd.to_datetime(df["除权除息日"], errors="coerce")
        df = df[df["code"].isin(codes) & df["dps"].notna() & df["ex"].notna()]
        for code, g in df.groupby("code"):
            for ex, dps in zip(g["ex"], g["dps"]):
                ex_series.setdefault(code, []).append((ex, float(dps)))
                annual.setdefault(code, {}).setdefault(ex.year, 0.0)
                annual[code][ex.year] += float(dps)
    annual = {c: pd.Series(v).sort_index() for c, v in annual.items()}
    ex_series = {c: sorted(v) for c, v in ex_series.items()}
    return annual, ex_series


def load_mktcap(codes):
    """Total market-cap panel (CNY) from Sina raw close x outstanding_share.

    Sina raw files carry outstanding_share (total shares, time-varying).
    Returns a date x code panel, forward-filled. Free-float cap is NOT
    available (no free-float share series) — disclosed in the report.
    """
    caps = {}
    for code in codes:
        p = DATA / f"stock_{code}_sina_raw.csv"
        if not p.exists():
            continue
        try:
            df = pd.read_csv(p, encoding="utf-8-sig")
        except Exception:
            continue
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").drop_duplicates("date")
        caps[code] = (df.set_index("date")["close"]
                      * df.set_index("date")["outstanding_share"])
    if not caps:
        return pd.DataFrame()
    return pd.DataFrame(caps).sort_index().ffill()


def qfq_vendor_check(codes, threshold=0.15):
    """Vendor-agreement check: TX qfq vs Sina qfq year-end closes.

    The two vendors compute forward adjustment independently. Normal
    inter-vendor drift is small (600519: Sina/EM level ratio 0.974-1.000
    over 2021-2026, i.e. <= ~3%). A corrupt TX factor (double-counted
    bonus, restructuring mishandling) shows up as a large level gap that
    persists across year-ends. A stock is switched to Sina qfq when
    max over year-ends 2015-2026 of |TX/Sina - 1| > threshold (15%).
    Low ratios alone are NOT a defect: BYD 002594 shows qfq/raw = 0.32 in
    BOTH vendors (real 10-for-8 bonus), so an absolute-ratio threshold
    would wrongly exclude it -- this check compares vendors, not levels.
    Returns (prefer_sina set, rows list of (code, worst_year, worst_dev)).
    """
    prefer, rows = set(), []
    for code in codes:
        tx_p = DATA / f"stock_{code}_tx_qfq.csv"
        si_p = DATA / f"stock_{code}_sina_qfq.csv"
        if not tx_p.exists() or not si_p.exists():
            continue
        try:
            tx = pd.read_csv(tx_p, encoding="utf-8-sig")
            si = pd.read_csv(si_p, encoding="utf-8-sig")
        except Exception:
            continue
        tx["date"] = pd.to_datetime(tx["日期"])
        si["date"] = pd.to_datetime(si["date"])
        tx = tx.sort_values("date").set_index("date")["收盘"]
        si = si.sort_values("date").set_index("date")["close"]
        worst, worst_y = 0.0, None
        for y in range(2015, 2027):
            try:
                a = tx.loc[tx.index.year == y].iloc[-1]
                b = si.loc[si.index.year == y].iloc[-1]
            except Exception:
                continue
            if pd.notna(a) and pd.notna(b) and b > 0:
                dev = abs(a / b - 1)
                if dev > worst:
                    worst, worst_y = dev, y
        if worst > threshold:
            prefer.add(code)
            rows.append((code, worst_y, round(float(worst), 3)))
            log.warning("qfq vendor check: %s -> Sina (worst dev %.1f%% at %d)",
                        code, 100 * worst, worst_y)
    return prefer, rows


def load_sector_map(codes):
    """Current industry per code, 申万一级 preferred (data/sector_sw.csv
    from Sina's 申万行业 boards), falling back to spot_em.csv if present.
    Returns {} when neither exists (neutralisation + cap then skipped)."""
    p = DATA / "sector_sw.csv"
    if p.exists():
        try:
            df = pd.read_csv(p, encoding="utf-8-sig")
            return {str(r["代码"]).zfill(6): str(r["行业"])
                    for _, r in df.iterrows()
                    if str(r["代码"]).zfill(6) in set(codes)}
        except Exception as e:
            log.warning("cannot read sector_sw.csv: %s", e)
    p = DATA / "spot_em.csv"
    if not p.exists():
        return {}
    try:
        df = pd.read_csv(p, encoding="utf-8-sig")
    except Exception:
        return {}
    code_col = next((c for c in ["代码", "code"] if c in df.columns), None)
    ind_col = next((c for c in ["行业", "industry"] if c in df.columns), None)
    if not code_col or not ind_col:
        return {}
    m = {str(r[code_col]).zfill(6): str(r[ind_col])
         for _, r in df.iterrows() if str(r[code_col]).zfill(6) in set(codes)}
    return m


def _winsorize(s: pd.Series, lo=0.01, hi=0.99) -> pd.Series:
    if s.dropna().shape[0] < 10:
        return s
    ql, qh = s.quantile(lo), s.quantile(hi)
    return s.clip(lower=ql, upper=qh)


def _zscore(s: pd.Series) -> pd.Series:
    sd = s.std(ddof=0)
    if not sd or sd == 0 or s.dropna().shape[0] < 3:
        return pd.Series(np.nan, index=s.index)
    return (s - s.mean()) / sd


def _neutralize(z: pd.Series, sector: dict) -> pd.Series:
    """Subtract the industry mean of z (design §3.3); no map -> unchanged."""
    if not sector:
        return z
    out = z.copy()
    groups = {}
    for c in z.index:
        groups.setdefault(sector.get(c, "unknown"), []).append(c)
    for members in groups.values():
        if len(members) >= 3:
            out.loc[members] = z.loc[members] - z.loc[members].mean()
    return out


def build_scores(codes, signal_dates, close, amount, fin_cache, annual_dps,
                 ex_dps, sector, require_all_classes=True, weights=None,
                 mktcap=None, monthly_universe=None, daily_basic=None,
                 use_daily_basic=False, required_classes=None):
    """Compute monthly composite z-scores.

    Returns (scores DataFrame indexed by signal date, diagnostics DataFrame).
    mktcap: optional total-market-cap panel (CNY); when given, the §1.2
    total-cap >= CNY 5bn screen is enforced at each signal date.

    required_classes (v1.2b, new; default None = old behaviour): when given
    and require_all_classes is False, only these classes are mandatory
    (any of them NaN -> no score); the remaining classes are optional and
    renormalised over the available classes (weight sum must still exceed
    0.5). v1.2b passes ("value", "quality", "lowvol") so dividend is the
    only optional class. Existing callers pass nothing here, so the v1.2
    (require_all_classes=True) and v1.2a (require_all_classes=False)
    code paths are byte-identical to before.

    v1.2 additions (all optional, defaults reproduce v1.1 exactly):
    - monthly_universe: {signal Timestamp: [6-digit codes]} — the
      point-in-time CSI800 constituents for that month; only those names
      are scored that month (removes look-ahead joiners).
    - daily_basic: {code: DataFrame indexed by trade_date} from tushare
      daily_basic; when use_daily_basic is True, value E/P = 1/pe_ttm,
      B/P = 1/pb and dividend yield = dv_ttm/100 come from the signal-date
      row, the total/free-float cap screens use total_mv/circ_mv (万元),
      and dividend sustainability uses year-end dv_ttm history. Quality
      and low-vol still use financials/prices.
    """
    W = dict(WEIGHTS)
    if weights:
        W.update(weights)
    logret = np.log(close / close.shift(1))
    rows, diag = {}, []
    for sig in signal_dates:
        px = close.loc[:sig]
        if len(px) < 130:
            continue
        price = px.iloc[-1]
        # v1.2: point-in-time candidate pool for this month
        eligible = monthly_universe.get(sig, codes) if monthly_universe else codes
        eligible = [c for c in eligible if c in close.columns]
        # --- low vol: 120d annualised vol on data up to signal date ---
        r = logret.loc[:sig]
        vol = r.tail(120).std(ddof=1) * np.sqrt(250) if len(r) >= 100 else pd.Series(np.nan, index=close.columns)
        # 60d mean amount (turnover screen)
        amt60 = amount.loc[:sig].tail(60)
        amt_mean = amt60.mean()
        amt_n = amt60.count()
        first_date = close.apply(lambda s: s.first_valid_index())
        fac = {c: {} for c in eligible}
        for c in eligible:
            if pd.isna(price.get(c)):
                continue
            # listing >= 6 months + turnover screen
            fd = first_date.get(c)
            if fd is None or fd > sig - pd.Timedelta(days=182):
                continue
            if amt_n.get(c, 0) < 40 or amt_mean.get(c, np.nan) < TURNOVER_MIN:
                continue
            # --- market-cap screens (§1.2) ---
            db_row = None
            if use_daily_basic and daily_basic is not None:
                from pit_data import (CIRC_MV_MIN_WAN, TOTAL_MV_MIN_WAN,
                                      daily_basic_at)
                db_row = daily_basic_at(daily_basic, c, sig)
                if db_row is None:
                    continue
                tot = db_row.get("total_mv", np.nan)
                cir = db_row.get("circ_mv", np.nan)
                if pd.isna(tot) or tot < TOTAL_MV_MIN_WAN:
                    continue
                if pd.isna(cir) or cir < CIRC_MV_MIN_WAN:
                    continue
            elif mktcap is not None and not mktcap.empty and c in mktcap.columns:
                mc = mktcap[c].loc[:sig]
                if len(mc) == 0 or pd.isna(mc.iloc[-1]) or mc.iloc[-1] < 5_000_000_000:
                    continue
            fin = fin_cache.get(c)
            p = float(price[c])
            if p <= 0:
                continue
            # --- value ---
            ep = bpp = dy = np.nan
            if use_daily_basic and db_row is not None:
                # tushare daily_basic is point-in-time by construction;
                # pe_ttm is NaN (not negative) for loss-makers.
                pe = db_row.get("pe_ttm", np.nan)
                if pd.notna(pe) and pe > 0:
                    ep = 1.0 / float(pe)
                pb = db_row.get("pb", np.nan)
                if pd.notna(pb) and pb > 0:
                    bpp = 1.0 / float(pb)
                dv = db_row.get("dv_ttm", np.nan)
                if pd.notna(dv):
                    dy = float(dv) / 100.0
            else:
                if fin:
                    e = fin["eps_ttm"].loc[:sig]
                    if len(e) and e.iloc[-1] > 0:
                        ep = float(e.iloc[-1]) / p
                    b = fin["bps"].loc[:sig]
                    if len(b) and b.iloc[-1] > 0:
                        bpp = float(b.iloc[-1]) / p
                dps_ttm = 0.0
                if c in ex_dps:
                    dps_ttm = sum(d for ex, d in ex_dps[c]
                                  if sig - pd.Timedelta(days=365) < ex <= sig)
                if dps_ttm is not None:
                    dy = dps_ttm / p
            fac[c]["ep"], fac[c]["bp"], fac[c]["dy"] = ep, bpp, dy
            # --- quality ---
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
            # --- low vol ---
            fac[c]["vol"] = float(vol.get(c, np.nan)) if c in vol.index else np.nan
            # --- dividend sustainability (completed calendar years only) ---
            yrs, cv, pay, dy3 = np.nan, np.nan, np.nan, np.nan
            if use_daily_basic and daily_basic is not None and c in daily_basic:
                # year-end dv_ttm history replaces the fhps DPS history;
                # payout cannot be derived from a yield, so it stays NaN
                # (class mean renormalises over the available sub-factors).
                from pit_data import annual_dv_ttm
                comp = annual_dv_ttm(daily_basic[c])
                comp = comp[comp.index < sig.year] / 100.0
                last5 = comp.tail(5)
                if len(last5) >= 3:
                    yrs = float((last5 > 0).sum())
                    mu = float(last5.mean())
                    cv = float(last5.std(ddof=1) / mu) if mu > 0 else np.nan
                    if mu == 0:
                        cv = float(last5.max() + 1.0) if len(last5) else np.nan
                    dy3 = float(last5.tail(3).mean())
            dps_s = annual_dps.get(c)
            if dps_s is not None and len(dps_s) and not use_daily_basic:
                comp = dps_s[dps_s.index < sig.year]  # completed years only
                last5 = comp.tail(5)
                if len(last5) >= 3:
                    yrs = float((last5 > 0).sum())
                    mu = float(last5.mean())
                    cv = float(last5.std(ddof=1) / mu) if mu > 0 else np.nan
                    if mu == 0:
                        cv = float(last5.max() + 1.0) if len(last5) else np.nan
                    # payout: last 3 completed years, EPS>0 years only
                    eps_ann = fin["eps_annual"] if fin else None
                    pays = []
                    for y in comp.tail(3).index:
                        if eps_ann is not None and y in eps_ann.index \
                                and eps_ann.loc[y] > 0:
                            pays.append(float(comp.loc[y]) / float(eps_ann.loc[y]))
                    if pays:
                        po = float(np.mean(pays))
                        pay = 1.0 - min(abs(po - 0.5) / 0.5, 1.0)
                    # 3y mean year-end yield
                    dys = []
                    for y in comp.tail(3).index:
                        try:
                            ye_px = close.loc[close.index.year == y].iloc[-1].get(c)
                        except Exception:
                            ye_px = np.nan
                        if pd.notna(ye_px) and ye_px > 0:
                            dys.append(float(comp.loc[y]) / float(ye_px))
                    if dys:
                        dy3 = float(np.mean(dys))
            fac[c]["divyrs"], fac[c]["divcv"], fac[c]["payout"], fac[c]["dy3"] = yrs, cv, pay, dy3
        F = pd.DataFrame(fac).T
        F = F.dropna(how="all")
        # --- class scores ---
        def class_mean(df, cols):
            sub = df[cols].copy()
            z = pd.DataFrame({col: _zscore(_winsorize(sub[col])) for col in cols})
            z = pd.DataFrame({col: _neutralize(z[col], sector) for col in cols})
            return z.mean(axis=1, skipna=True).where(z.notna().any(axis=1))
        value = class_mean(F, ["ep", "bp", "dy"])
        # debt enters negatively: flip before class mean
        Fq = F.copy()
        Fq["debt"] = -Fq["debt"]
        quality = class_mean(Fq, ["roe", "cf", "debt"])
        lowvol = _neutralize(_zscore(-_winsorize(F["vol"])), sector)
        Fd = F.copy()
        Fd["divcv"] = -Fd["divcv"]
        dividend = class_mean(Fd, ["divyrs", "divcv", "payout", "dy3"])
        comp = pd.DataFrame({"value": value, "quality": quality,
                             "lowvol": lowvol, "dividend": dividend})
        # quality bottom-10% exclusion (design §2.2)
        if quality.notna().sum() >= 10:
            q10 = quality.quantile(0.10)
            comp.loc[quality < q10] = np.nan
        if require_all_classes:
            score = comp.dropna().apply(
                lambda row: sum(W[k] * row[k] for k in W), axis=1)
        elif required_classes is not None:
            # v1.2b: the listed classes are mandatory (any NaN -> no
            # score); the rest are optional and renormalised over the
            # available classes (weight sum must still exceed 0.5).
            req = list(required_classes)
            ok = comp[req].notna().all(axis=1)
            wsum = comp.notna().mul(pd.Series(W)).sum(axis=1)
            score = (comp.mul(pd.Series(W)).sum(axis=1, skipna=True) / wsum
                     ).where(ok & (wsum > 0.5))
        else:
            wsum = comp.notna().mul(pd.Series(W)).sum(axis=1)
            score = (comp.mul(pd.Series(W)).sum(axis=1, skipna=True) / wsum
                     ).where(wsum > 0.5)
        rows[sig] = score
        diag.append({"signal_date": sig, "universe": len(eligible),
                     "priced": int(price.notna().sum()),
                     "with_factors": int(F.shape[0]),
                     "scored": int(score.notna().sum()),
                     "n_value": int(value.notna().sum()),
                     "n_quality": int(quality.notna().sum()),
                     "n_lowvol": int(lowvol.notna().sum()),
                     "n_dividend": int(dividend.notna().sum())})
        log.info("signal %s scored %d/%d", sig.date(), int(score.notna().sum()), len(codes))
    scores = pd.DataFrame(rows).T.sort_index()
    return scores, pd.DataFrame(diag)
