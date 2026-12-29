from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy import stats


def _calc_perf(ret: pd.Series, rf_annual: float, periods: int = 252) -> Dict[str, float]:
    clean = ret.dropna()
    if len(clean) == 0:
        return {"cagr_pct": 0.0, "annual_vol_pct": 0.0, "sharpe_ratio": 0.0, "max_drawdown_pct": 0.0, "calmar_ratio": 0.0}
    cum = (1.0 + clean).cumprod()
    n_years = len(clean) / periods
    cagr = (cum.iloc[-1] ** (1.0 / n_years) - 1.0) * 100.0 if n_years > 0 and cum.iloc[-1] > 0 else 0.0
    std_d = float(clean.std(ddof=1))
    ann_vol = std_d * np.sqrt(periods) * 100.0
    excess_daily = clean - (rf_annual / periods)
    sharpe = (float(excess_daily.mean()) / std_d) * np.sqrt(periods) if std_d > 0 else 0.0
    mdd = float(((cum / cum.cummax()) - 1.0).min() * 100.0)
    calmar = cagr / abs(mdd) if mdd < 0 else 0.0
    return {
        "cagr_pct": round(float(cagr), 2),
        "annual_vol_pct": round(float(ann_vol), 2),
        "sharpe_ratio": round(float(sharpe), 3),
        "max_drawdown_pct": round(float(mdd), 2),
        "calmar_ratio": round(float(calmar), 3),
    }


def _safe_pearson(x: pd.Series, y: pd.Series) -> Tuple[float, float]:
    valid = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(valid) < 10:
        return 0.0, 1.0
    r, p = stats.pearsonr(valid["x"], valid["y"])
    return float(r), float(p)


def _newey_west_slope_test(y: pd.Series, x: pd.Series, max_lag: int) -> Tuple[float, float, float]:
    """
    순수 NumPy 기반 단변량 OLS + Newey-West(Bartlett 커널) HAC 표준오차 검정.
    중첩 수익률의 자기상관으로 인한 p-value 과대 유의를 보정합니다.
    """
    valid = pd.DataFrame({"y": y, "x": x}).dropna()
    n = len(valid)
    if n < max(20, max_lag + 5):
        return 0.0, 0.0, 1.0
    yv = valid["y"].to_numpy(dtype=float)
    xv = valid["x"].to_numpy(dtype=float)
    X = np.column_stack([np.ones(n), xv])
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ yv)
    resid = yv - X @ beta

    Xu = X * resid[:, None]
    S = Xu.T @ Xu
    L = min(int(max_lag), n - 2)
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        gamma = Xu[lag:].T @ Xu[:-lag]
        S += w * (gamma + gamma.T)

    cov = XtX_inv @ S @ XtX_inv
    se_slope = float(np.sqrt(max(cov[1, 1], 1e-18)))
    t_hac = float(beta[1] / se_slope)
    p_hac = float(2.0 * stats.t.sf(abs(t_hac), df=n - 2))
    return float(beta[1]), t_hac, p_hac


def _ma_credit_robust_test(
    df: pd.DataFrame,
    flag_col: str,
    val_col: str,
    block_step: int = 60,
) -> Dict[str, float]:
    """
    5주·20주 이동평균선 상회/이탈 구간의 60영업일 크레딧 수익률 비교:
    1) 전체 일별 평균 + 단순 Welch p값 (중첩 자기상관 참고용)
    2) 전체 일별 Newey-West HAC 검정 (lag = block_step - 1)
    3) 비중첩(non-overlapping) 블록 표본(step=60영업일) Welch t-test
    4) 월말 표본 참고 t-test (pandas 1.x–3.x 호환)
    """
    valid = df[[flag_col, val_col]].dropna()
    above = valid.loc[valid[flag_col] == 0, val_col]
    below = valid.loc[valid[flag_col] == 1, val_col]
    _, p_naive = stats.ttest_ind(below, above, equal_var=False, nan_policy="omit")

    diff_nw, t_nw, p_nw = _newey_west_slope_test(valid[val_col], valid[flag_col].astype(float), max_lag=block_step - 1)

    non_ovlp = valid.iloc[::block_step]
    no_above = non_ovlp.loc[non_ovlp[flag_col] == 0, val_col]
    no_below = non_ovlp.loc[non_ovlp[flag_col] == 1, val_col]
    if len(no_above) >= 3 and len(no_below) >= 3:
        t_no, p_no = stats.ttest_ind(no_below, no_above, equal_var=False, nan_policy="omit")
    else:
        t_no, p_no = 0.0, 1.0

    monthly = valid.groupby(valid.index.to_period("M")).last().dropna()
    m_above = monthly.loc[monthly[flag_col] == 0, val_col]
    m_below = monthly.loc[monthly[flag_col] == 1, val_col]
    if len(m_above) >= 5 and len(m_below) >= 5:
        _, p_m = stats.ttest_ind(m_below, m_above, equal_var=False, nan_policy="omit")
    else:
        p_m = 1.0

    return {
        "above_pct": round(float(above.mean()), 2),
        "below_pct": round(float(below.mean()), 2),
        "diff_pct_p": round(float(diff_nw), 2),
        "p_naive": float(p_naive),
        "t_nw": round(float(t_nw), 3),
        "p_nw": float(p_nw),
        "n_nonoverlap": int(len(non_ovlp)),
        "t_nonoverlap": round(float(t_no), 3),
        "p_nonoverlap": float(p_no),
        "n_monthly": int(len(monthly)),
        "p_monthly": float(p_m),
    }


def run_empirical_credit_analysis(
    market_panel: pd.DataFrame,
    credit_panel: pd.DataFrame,
    fred_panel: pd.DataFrame,
    config: Dict,
) -> Tuple[Dict, pd.DataFrame, pd.DataFrame]:
    """
    실제 시장 데이터 기반 정량 검증 (미래참조 .shift(1) 완전 차단):
    1) 장기 매크로 연동성 (2006–2026): 환율, 미 10년물, VIX vs 코스피·코스닥
    2) 장기 크레딧 스트레스 국면 (2007–2026 HYG-IEF): 평시 vs 약세/확대 수익률 (Welch t-test)
    3) 크레딧 신호 5일 변화 -> 향후 1/5/10/20영업일 증시 선행 상관관계 (단순 p + HAC p 병기)
    4) 코스피 5주선·20주선 이탈 구간 크레딧 60일 성과 (Newey-West HAC 및 비중첩 블록 검정)
    5) FRED 실제 일별 OAS(HY/IG/BBB) 동행 상관관계 (공개 관측 구간 그대로 투명 보고)
    6) 5대 전략 실제 데이터 장기 백테스트 (2007–2026 공통 기간)
    """
    rf = float(config["study"]["risk_free_rate_annual"])
    periods = int(config["study"]["trading_days_per_year"])
    win = int(config["study"].get("credit_stress_window", 60))

    r_fx_ks, p_fx_ks = _safe_pearson(market_panel["usdkrw_ret"], market_panel["kospi_ret"])
    r_fx_kq, p_fx_kq = _safe_pearson(market_panel["usdkrw_ret"], market_panel["kosdaq_ret"])
    r_us10y_ks, p_us10y_ks = _safe_pearson(market_panel["us10y_chg_bp"], market_panel["kospi_ret"])
    r_vix_ks, p_vix_ks = _safe_pearson(market_panel["vix_ret"], market_panel["kospi_ret"])

    regime_sig = credit_panel["credit_stress_regime"].shift(1).dropna()
    aligned = credit_panel.loc[regime_sig.index].copy()
    aligned["lag_stress"] = regime_sig

    normal_ks = aligned.loc[aligned["lag_stress"] == 0, "kospi_ret"]
    stress_ks = aligned.loc[aligned["lag_stress"] == 1, "kospi_ret"]
    normal_kq = aligned.loc[aligned["lag_stress"] == 0, "kosdaq_ret"]
    stress_kq = aligned.loc[aligned["lag_stress"] == 1, "kosdaq_ret"]

    t_ks, p_ks = stats.ttest_ind(stress_ks, normal_ks, equal_var=False, nan_policy="omit")
    t_kq, p_kq = stats.ttest_ind(stress_kq, normal_kq, equal_var=False, nan_policy="omit")

    r_cred_ks, p_cred_ks = _safe_pearson(credit_panel["hyg_minus_ief_ret"], credit_panel["kospi_ret"])
    r_cred_kq, p_cred_kq = _safe_pearson(credit_panel["hyg_minus_lqd_ret"], credit_panel["kosdaq_ret"])

    cred_5d_chg = credit_panel["hyg_ief_ratio"].pct_change(5).replace([np.inf, -np.inf], np.nan)
    lead_rows = []
    for horizon in [1, 5, 10, 20]:
        fwd_ks = credit_panel["kospi"].pct_change(horizon).replace([np.inf, -np.inf], np.nan).shift(-horizon)
        fwd_kq = credit_panel["kosdaq"].pct_change(horizon).replace([np.inf, -np.inf], np.nan).shift(-horizon)
        valid = pd.DataFrame({"cred_chg_5d": cred_5d_chg, "fwd_ks": fwd_ks, "fwd_kq": fwd_kq}).dropna()
        r_l_ks, pv_l_ks = _safe_pearson(valid["cred_chg_5d"], valid["fwd_ks"])
        r_l_kq, pv_l_kq = _safe_pearson(valid["cred_chg_5d"], valid["fwd_kq"])
        nw_lag = max(horizon - 1, 0)
        _, _, pv_nw_ks = _newey_west_slope_test(valid["fwd_ks"], valid["cred_chg_5d"], max_lag=nw_lag)
        _, _, pv_nw_kq = _newey_west_slope_test(valid["fwd_kq"], valid["cred_chg_5d"], max_lag=nw_lag)
        lead_rows.append(
            {
                "horizon_days": horizon,
                "kospi_corr": round(r_l_ks, 4),
                "kospi_pvalue": round(pv_l_ks, 6),
                "kospi_nw_pvalue": round(pv_nw_ks, 6),
                "kosdaq_corr": round(r_l_kq, 4),
                "kosdaq_pvalue": round(pv_l_kq, 6),
                "kosdaq_nw_pvalue": round(pv_nw_kq, 6),
            }
        )
    lead_lag_df = pd.DataFrame(lead_rows)

    ma5_stats = _ma_credit_robust_test(credit_panel.dropna(subset=["kospi_ma5w"]), "kospi_below_ma5w", "hyg_ief_60d_pct", block_step=win)
    ma20_stats = _ma_credit_robust_test(credit_panel.dropna(subset=["kospi_ma20w"]), "kospi_below_ma20w", "hyg_ief_60d_pct", block_step=win)

    if not fred_panel.empty and len(fred_panel) >= 30 and "hy_oas_chg_bp" in fred_panel.columns:
        fred_n = int(len(fred_panel))
        fred_start = str(fred_panel.index.min().date())
        fred_end = str(fred_panel.index.max().date())
        r_hy_oas_ks, p_hy_oas_ks = _safe_pearson(fred_panel["hy_oas_chg_bp"], fred_panel["kospi_ret"])
        r_bbb_oas_kq, p_bbb_oas_kq = (
            _safe_pearson(fred_panel["bbb_oas_chg_bp"], fred_panel["kosdaq_ret"])
            if "bbb_oas_chg_bp" in fred_panel.columns
            else (0.0, 1.0)
        )
        latest_hy_oas_bp = round(float(fred_panel["hy_oas_bp"].iloc[-1]), 1)
        latest_bbb_oas_bp = round(float(fred_panel["bbb_oas_bp"].iloc[-1]), 1) if "bbb_oas_bp" in fred_panel.columns else None
    else:
        fred_n, fred_start, fred_end = 0, "N/A", "N/A"
        r_hy_oas_ks, p_hy_oas_ks, r_bbb_oas_kq, p_bbb_oas_kq = 0.0, 1.0, 0.0, 1.0
        latest_hy_oas_bp, latest_bbb_oas_bp = None, None

    cash_daily = rf / periods
    stress_lag = credit_panel["credit_stress_regime"].shift(1).fillna(0.0)
    below_ma20_lag = credit_panel["kospi_below_ma20w"].shift(1).fillna(0.0)

    w_ks_buf = np.where(stress_lag == 1, 0.50, 1.00)
    ret_buf = w_ks_buf * credit_panel["kospi_ret"] + (1.0 - w_ks_buf) * cash_daily

    defensive_on = ((stress_lag == 1) | (below_ma20_lag == 1)).astype(int)
    w_eq = np.where(defensive_on == 1, 0.40, 0.70)
    w_fx = np.where(defensive_on == 1, 0.30, 0.15)
    w_ca = 1.0 - w_eq - w_fx
    ret_hyean = w_eq * credit_panel["kospi_ret"] + w_fx * credit_panel["usdkrw_ret"].fillna(0.0) + w_ca * cash_daily

    strategies = {
        "1. 100% KOSPI Buy & Hold": credit_panel["kospi_ret"],
        "2. 100% KOSDAQ Buy & Hold": credit_panel["kosdaq_ret"],
        "3. Static 50% KOSPI + 50% KOSDAQ": 0.5 * credit_panel["kospi_ret"] + 0.5 * credit_panel["kosdaq_ret"],
        "4. Credit-Stress Cash Buffer (KOSPI)": ret_buf,
        "5. Hyean Credit-Defense (KOSPI+FX+Cash)": ret_hyean,
    }
    backtest_df = pd.DataFrame([{"strategy": name, **_calc_perf(s, rf, periods)} for name, s in strategies.items()])

    metrics = {
        "market_n_days": int(len(market_panel)),
        "market_start_date": str(market_panel.index.min().date()),
        "market_end_date": str(market_panel.index.max().date()),
        "credit_n_days": int(len(credit_panel)),
        "credit_start_date": str(credit_panel.index.min().date()),
        "credit_end_date": str(credit_panel.index.max().date()),
        "fred_n_days": fred_n,
        "fred_start_date": fred_start,
        "fred_end_date": fred_end,
        "normal_ks_ann_pct": round(float(normal_ks.mean() * periods * 100), 2),
        "stress_ks_ann_pct": round(float(stress_ks.mean() * periods * 100), 2),
        "t_ks": float(t_ks),
        "p_ks": float(p_ks),
        "normal_kq_ann_pct": round(float(normal_kq.mean() * periods * 100), 2),
        "stress_kq_ann_pct": round(float(stress_kq.mean() * periods * 100), 2),
        "t_kq": float(t_kq),
        "p_kq": float(p_kq),
        "r_fx_ks": r_fx_ks,
        "p_fx_ks": p_fx_ks,
        "r_fx_kq": r_fx_kq,
        "p_fx_kq": p_fx_kq,
        "r_us10y_ks": r_us10y_ks,
        "p_us10y_ks": p_us10y_ks,
        "r_vix_ks": r_vix_ks,
        "p_vix_ks": p_vix_ks,
        "r_cred_ks": r_cred_ks,
        "p_cred_ks": p_cred_ks,
        "r_cred_kq": r_cred_kq,
        "p_cred_kq": p_cred_kq,
        "r_hy_oas_ks": r_hy_oas_ks,
        "p_hy_oas_ks": p_hy_oas_ks,
        "r_bbb_oas_kq": r_bbb_oas_kq,
        "p_bbb_oas_kq": p_bbb_oas_kq,
        "latest_hy_oas_bp": latest_hy_oas_bp,
        "latest_bbb_oas_bp": latest_bbb_oas_bp,
        "hyg_ief_above_5w_pct": ma5_stats["above_pct"],
        "hyg_ief_below_5w_pct": ma5_stats["below_pct"],
        "ma5_diff_pct_p": ma5_stats["diff_pct_p"],
        "p_ma5_naive": ma5_stats["p_naive"],
        "t_ma5_nw": ma5_stats["t_nw"],
        "p_ma5_nw": ma5_stats["p_nw"],
        "p_ma5_nonoverlap": ma5_stats["p_nonoverlap"],
        "p_ma5_monthly": ma5_stats["p_monthly"],
        "hyg_ief_above_20w_pct": ma20_stats["above_pct"],
        "hyg_ief_below_20w_pct": ma20_stats["below_pct"],
        "ma20_diff_pct_p": ma20_stats["diff_pct_p"],
        "p_ma20_naive": ma20_stats["p_naive"],
        "t_ma20_nw": ma20_stats["t_nw"],
        "p_ma20_nw": ma20_stats["p_nw"],
        "p_ma20_nonoverlap": ma20_stats["p_nonoverlap"],
        "n_ma20_nonoverlap": ma20_stats["n_nonoverlap"],
        "p_ma20_monthly": ma20_stats["p_monthly"],
        "n_ma20_monthly": ma20_stats["n_monthly"],
    }
    return metrics, lead_lag_df, backtest_df
