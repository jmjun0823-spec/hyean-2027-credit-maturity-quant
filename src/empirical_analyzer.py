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


def run_empirical_credit_analysis(
    market_panel: pd.DataFrame,
    credit_panel: pd.DataFrame,
    fred_panel: pd.DataFrame,
    config: Dict,
) -> Tuple[Dict, pd.DataFrame, pd.DataFrame]:
    """
    실제 시장 데이터 기반 정량 검증 (미래참조 .shift(1) 완전 차단):
    1) 장기 매크로 연동성 (2006~2026): 환율, 미 10년물, VIX vs 코스피·코스닥
    2) 장기 크레딧 스트레스 국면 (2007~2026 HYG-IEF): 평시 vs 약세/확대 수익률 (Welch t-test)
    3) 크레딧 신호 5일 변화 -> 향후 1/5/10/20영업일 증시 선행 상관관계 (Lead-Lag)
    4) 코스피 5주선(25영업일)·20주선(100영업일) 이탈 구간 크레딧 성과 비교
    5) FRED 실제 일별 OAS(HY/IG/BBB) 동행 상관관계 (공개 관측 구간 투명 보고)
    6) 5대 전략 실제 데이터 장기 백테스트 (2007~2026 공통 기간)
    """
    rf = float(config["study"]["risk_free_rate_annual"])
    periods = int(config["study"]["trading_days_per_year"])

    # 1. 장기 매크로 연동성 (2006~2026)
    r_fx_ks, p_fx_ks = _safe_pearson(market_panel["usdkrw_ret"], market_panel["kospi_ret"])
    r_fx_kq, p_fx_kq = _safe_pearson(market_panel["usdkrw_ret"], market_panel["kosdaq_ret"])
    r_us10y_ks, p_us10y_ks = _safe_pearson(market_panel["us10y_chg_bp"], market_panel["kospi_ret"])
    r_vix_ks, p_vix_ks = _safe_pearson(market_panel["vix_ret"], market_panel["kospi_ret"])

    # 2. 장기 크레딧 ETF 스트레스 국면 (.shift(1) 엄수)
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

    # 3. 선행성 검증 (t일 5D HYG/IEF 변화율 vs t+k일 누적 수익률)
    cred_5d_chg = credit_panel["hyg_ief_ratio"].pct_change(5).replace([np.inf, -np.inf], np.nan)
    lead_rows = []
    for horizon in [1, 5, 10, 20]:
        fwd_ks = credit_panel["kospi"].pct_change(horizon).replace([np.inf, -np.inf], np.nan).shift(-horizon)
        fwd_kq = credit_panel["kosdaq"].pct_change(horizon).replace([np.inf, -np.inf], np.nan).shift(-horizon)
        valid = pd.DataFrame({"cred_chg_5d": cred_5d_chg, "fwd_ks": fwd_ks, "fwd_kq": fwd_kq}).dropna()
        r_l_ks, pv_l_ks = _safe_pearson(valid["cred_chg_5d"], valid["fwd_ks"])
        r_l_kq, pv_l_kq = _safe_pearson(valid["cred_chg_5d"], valid["fwd_kq"])
        lead_rows.append(
            {
                "horizon_days": horizon,
                "kospi_corr": round(r_l_ks, 4),
                "kospi_pvalue": round(pv_l_ks, 6),
                "kosdaq_corr": round(r_l_kq, 4),
                "kosdaq_pvalue": round(pv_l_kq, 6),
            }
        )
    lead_lag_df = pd.DataFrame(lead_rows)

    # 4. 5주선(25영업일)·20주선(100영업일) 이탈 시 크레딧 성과 비교
    ma5_valid = credit_panel.dropna(subset=["kospi_ma5w"])
    z_above_5w = ma5_valid.loc[ma5_valid["kospi_below_ma5w"] == 0, "hyg_ief_60d_pct"]
    z_below_5w = ma5_valid.loc[ma5_valid["kospi_below_ma5w"] == 1, "hyg_ief_60d_pct"]
    _, p_ma5 = stats.ttest_ind(z_below_5w, z_above_5w, equal_var=False, nan_policy="omit")

    ma20_valid = credit_panel.dropna(subset=["kospi_ma20w"])
    z_above_20w = ma20_valid.loc[ma20_valid["kospi_below_ma20w"] == 0, "hyg_ief_60d_pct"]
    z_below_20w = ma20_valid.loc[ma20_valid["kospi_below_ma20w"] == 1, "hyg_ief_60d_pct"]
    _, p_ma20 = stats.ttest_ind(z_below_20w, z_above_20w, equal_var=False, nan_policy="omit")

    # 5. FRED 실제 일별 OAS 동행 상관 (관측 구간 그대로 사용)
    if not fred_panel.empty and len(fred_panel) >= 30:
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

    # 6. 5대 전략 실제 데이터 백테스트 (.shift(1) 엄수)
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
        "hyg_ief_above_5w_pct": round(float(z_above_5w.mean()), 2),
        "hyg_ief_below_5w_pct": round(float(z_below_5w.mean()), 2),
        "p_ma5": float(p_ma5),
        "hyg_ief_above_20w_pct": round(float(z_above_20w.mean()), 2),
        "hyg_ief_below_20w_pct": round(float(z_below_20w.mean()), 2),
        "p_ma20": float(p_ma20),
    }
    return metrics, lead_lag_df, backtest_df
