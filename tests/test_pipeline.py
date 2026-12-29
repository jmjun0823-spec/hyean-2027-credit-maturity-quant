from pathlib import Path
import pandas as pd


OUTPUT_DIR = Path("outputs")


def test_required_artifacts_exist():
    required = [
        "empirical_market_panel.csv",
        "empirical_credit_etf_panel.csv",
        "empirical_fred_oas_panel.csv",
        "all_credit_claims_audit.csv",
        "backtest_summary.csv",
        "credit_stress_scenarios.csv",
        "mc_credit_stress_paths.csv",
        "verification_report.md",
        "chart_1_maturity_and_spread_polarization.png",
        "chart_2_empirical_credit_lead_and_regime.png",
        "chart_3_refinancing_icr_stress_scenarios.png",
        "chart_4_empirical_strategy_backtest.png",
        "chart_5_ma_deviation_and_fred_oas.png",
    ]
    for fname in required:
        fpath = OUTPUT_DIR / fname
        assert fpath.exists() and fpath.stat().st_size > 0, f"Missing or empty: {fname}"


def test_claims_audit_schema_and_count():
    df = pd.read_csv(OUTPUT_DIR / "all_credit_claims_audit.csv")
    assert len(df) == 18
    expected_cols = {"claim_id", "section", "claim", "key_metric", "evidence_type", "status"}
    assert expected_cols.issubset(set(df.columns))
    assert not df.isna().any().any()
    valid_types = {"OFFICIAL_SNAPSHOT", "EMPIRICAL_REAL_DATA", "SCENARIO_STRESS_TEST", "MANUAL_CHECKLIST_NO_API"}
    assert set(df["evidence_type"]).issubset(valid_types)


def test_empirical_panels_integrity():
    market = pd.read_csv(OUTPUT_DIR / "empirical_market_panel.csv")
    assert len(market) > 4000, "2006–2026 시장 패널 데이터 길이가 충분해야 합니다."
    for col in ["kospi_ret", "kosdaq_ret", "usdkrw_ret", "vix_ret", "kospi_below_ma5w", "kospi_below_ma20w"]:
        assert col in market.columns
        assert market[col].notna().sum() > 3500, f"Insufficient non-null rows in {col}"

    credit = pd.read_csv(OUTPUT_DIR / "empirical_credit_etf_panel.csv")
    assert len(credit) > 3500, "2008–2026 크레딧 ETF 패널 데이터 길이가 충분해야 합니다."
    r_cols = ["kospi_ret", "hyg_minus_ief_ret", "hyg_minus_lqd_ret", "usdkrw_ret", "vix_ret", "credit_stress_regime"]
    for col in r_cols:
        assert col in credit.columns
        assert credit[col].notna().sum() > 3500, f"Insufficient non-null rows in {col}"
    assert credit[["kospi_ret", "hyg_minus_ief_ret", "usdkrw_ret", "vix_ret"]].dropna().shape[0] > 3500

    fred = pd.read_csv(OUTPUT_DIR / "empirical_fred_oas_panel.csv")
    if len(fred) > 0:
        assert "hy_oas_bp" in fred.columns
        assert fred["hy_oas_bp"].isna().sum() == 0


def test_backtest_stress_and_report_sanity():
    bt = pd.read_csv(OUTPUT_DIR / "backtest_summary.csv")
    assert len(bt) == 5
    assert (bt["max_drawdown_pct"] <= 0).all()

    sc = pd.read_csv(OUTPUT_DIR / "credit_stress_scenarios.csv")
    assert len(sc) == 3

    mc = pd.read_csv(OUTPUT_DIR / "mc_credit_stress_paths.csv")
    assert len(mc) == 2000
    assert not mc.isna().any().any()

    report_text = (OUTPUT_DIR / "verification_report.md").read_text(encoding="utf-8")
    assert "Limitations & Assumptions" in report_text
