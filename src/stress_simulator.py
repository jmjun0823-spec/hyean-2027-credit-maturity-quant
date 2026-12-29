from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd


def run_credit_stress_simulation(config: Dict) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    [가상 시나리오 스트레스 테스트 - 20% 비중]
    1) Base / Caution / Stress 3대 시나리오별:
       - AA- 스프레드(Base: 60~70bp 박스권, Caution: 70~75bp 경보선, Stress: 90bp 돌파)
       - A- 조달 금리(Caution: 5.97%, 5.5~6.0%대 진입) 및 BBB+ 금리(Stress: +100bp 이상 급등)
       - 이자보상배율(ICR) 민감도: A-(기준 4.6x, 과거 3.80%), BBB+ 중위(2.2x, 5.80%), BBB+ 취약(1.5x, 5.80%)
       - 단기자금시장(CP·전자단기사채) 전이 스프레드 가정
    2) 2,000경로 몬테카를로 스트레스 테스트 (R 독립 OLS 교차검증 입력용)
    """
    st_cfg = config["stress_test"]
    snap_spreads = config["official_snapshot_2026_12"]["kr_rating_spreads_bp"]
    base_ktb = float(st_cfg["base_ktb_3y_pct"])

    scenario_rows = []
    for name, params in st_cfg["scenarios"].items():
        ktb_new = base_ktb + (float(params["us10y_shock_bp"]) / 100.0) * 0.65
        aa_spread_bp = snap_spreads["AA-"] + float(params["aa_minus_spread_shock_bp"])
        a_minus_spread_bp = snap_spreads["A-"] + float(params["a_minus_spread_shock_bp"])
        bbb_plus_spread_bp = snap_spreads["BBB+"] + float(params["bbb_spread_shock_bp"])

        aa_rate = ktb_new + aa_spread_bp / 100.0
        a_minus_rate = ktb_new + a_minus_spread_bp / 100.0
        bbb_plus_rate = ktb_new + bbb_plus_spread_bp / 100.0

        icr_a_minus = float(st_cfg["start_icr_a_minus"]) * (float(st_cfg["old_coupon_a_minus_pct"]) / a_minus_rate)
        icr_bbb_mid = float(st_cfg["start_icr_bbb_mid"]) * (float(st_cfg["old_coupon_bbb_plus_pct"]) / bbb_plus_rate)
        icr_bbb_frag = float(st_cfg["start_icr_bbb_fragile"]) * (float(st_cfg["old_coupon_bbb_plus_pct"]) / bbb_plus_rate)

        eq_ret = float(params["equity_shock_pct"])
        def_ret = 0.50 * eq_ret + 0.20 * float(params["fx_shock_pct"]) + 0.30 * 0.25

        scenario_rows.append(
            {
                "scenario": name,
                "ktb_3y_pct": round(ktb_new, 2),
                "aa_minus_spread_bp": round(aa_spread_bp, 1),
                "aa_minus_rate_pct": round(aa_rate, 2),
                "a_minus_rate_pct": round(a_minus_rate, 2),
                "bbb_plus_rate_pct": round(bbb_plus_rate, 2),
                "cp_spillover_bp": round(float(params["cp_spillover_bp"]), 1),
                "icr_a_minus_post": round(icr_a_minus, 2),
                "icr_bbb_mid_post": round(icr_bbb_mid, 2),
                "icr_bbb_fragile_post": round(icr_bbb_frag, 2),
                "equity_100_ret_pct": round(eq_ret, 2),
                "hyean_defense_ret_pct": round(def_ret, 2),
                "defense_outperf_pct_p": round(def_ret - eq_ret, 2),
            }
        )
    scenario_df = pd.DataFrame(scenario_rows)

    rng = np.random.default_rng(int(st_cfg["seed"]))
    n = int(st_cfg["n_paths"])

    spread_shock_bp = rng.normal(loc=25.0, scale=45.0, size=n)
    fx_shock_pct = 0.025 * spread_shock_bp + rng.normal(loc=0.1, scale=1.5, size=n)
    liquidity_drag_pct = np.clip(rng.normal(loc=0.35, scale=0.30, size=n), 0.0, 2.5)

    eq_ret_paths = -0.065 * spread_shock_bp - 0.9 * liquidity_drag_pct + rng.normal(0.0, 2.8, size=n)
    def_ret_paths = 0.50 * eq_ret_paths + 0.20 * fx_shock_pct + 0.30 * 0.25
    outperf_paths = def_ret_paths - eq_ret_paths

    mc_df = pd.DataFrame(
        {
            "path_id": np.arange(1, n + 1),
            "spread_shock_bp": np.round(spread_shock_bp, 2),
            "fx_shock_pct": np.round(fx_shock_pct, 3),
            "liquidity_drag_pct": np.round(liquidity_drag_pct, 3),
            "equity_100_ret_pct": np.round(eq_ret_paths, 3),
            "hyean_defense_ret_pct": np.round(def_ret_paths, 3),
            "outperformance_pct_p": np.round(outperf_paths, 3),
        }
    )
    return scenario_df, mc_df
