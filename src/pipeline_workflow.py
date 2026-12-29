from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
import yaml

from src.empirical_analyzer import run_empirical_credit_analysis
from src.real_data_loader import build_official_snapshot_tables, fetch_market_panels
from src.stress_simulator import run_credit_stress_simulation
from src.visualizer import generate_all_charts


def _sig_status(p_val: float) -> str:
    return "SIGNIFICANT (p<0.05)" if p_val < 0.05 else "NOT_SIGNIFICANT (p>=0.05)"


def _fmt_p(p_val: float) -> str:
    return f"{p_val:.2e}" if p_val < 0.001 else f"{p_val:.4f}"


def build_claims_audit(
    config: dict,
    metrics: dict,
    lead_lag_df: pd.DataFrame,
    scenario_df: pd.DataFrame,
    mc_df: pd.DataFrame,
    backtest_df: pd.DataFrame,
) -> pd.DataFrame:
    snap = config["official_snapshot_2026_12"]
    mat = snap["maturity_trillion_krw"]
    rates = snap["kr_3y_rates_pct"]
    sp = snap["kr_rating_spreads_bp"]

    base_sc = scenario_df.loc[scenario_df["scenario"] == "Base"].iloc[0]
    caut_sc = scenario_df.loc[scenario_df["scenario"] == "Caution"].iloc[0]
    strs_sc = scenario_df.loc[scenario_df["scenario"] == "Stress"].iloc[0]

    hyean_bt = backtest_df.loc[backtest_df["strategy"].str.contains("Hyean")].iloc[0]
    ks_bt = backtest_df.loc[backtest_df["strategy"].str.contains("100% KOSPI")].iloc[0]
    win_rate_mc = float((mc_df["outperformance_pct_p"] > 0).mean() * 100.0)
    lead_1d = lead_lag_df.loc[lead_lag_df["horizon_days"] == 1].iloc[0]
    lead_20d = lead_lag_df.loc[lead_lag_df["horizon_days"] == 20].iloc[0]

    h1_low_pct = round(mat["h1_2027"] / mat["full_year_2027_low"] * 100.0, 1)
    h1_high_pct = round(mat["h1_2027"] / mat["full_year_2027_high"] * 100.0, 1)
    echo_ratio = round(mat["jan_2027"] / mat["jan_2024_3y_issuance"] * 100.0, 1)

    if metrics["fred_n_days"] > 0:
        fred_metric = (
            f"HY-KOSPI r={metrics['r_hy_oas_ks']:+.3f} (p={_fmt_p(metrics['p_hy_oas_ks'])}), "
            f"BBB-KOSDAQ r={metrics['r_bbb_oas_kq']:+.3f} ({metrics['fred_start_date']}–{metrics['fred_end_date']}, n={metrics['fred_n_days']})"
        )
        fred_status = _sig_status(metrics["p_hy_oas_ks"])
    else:
        key_hint = "FRED_API_KEY 시크릿 미설정" if not os.getenv("FRED_API_KEY", "").strip() else "FRED API·CSV 접속 실패"
        fred_metric = f"{key_hint} — 장기 HYG/IEF ETF 실증으로 대체 보고"
        fred_status = "UNAVAILABLE_AT_RUNTIME"

    rows = [
        ("C01", "1. 만기 구조 · 연간 규모", "2027년 연간 회사채 만기 도래 규모 72.3–75.0조 원대", f"{mat['full_year_2027_low']}–{mat['full_year_2027_high']}조 원", "OFFICIAL_SNAPSHOT", "SNAPSHOT_RECORDED"),
        ("C02", "1. 만기 구조 · 상반기 집중도", "전체 만기 물량의 66.8%(약 48.3조 원) 상반기 집중(72.3조 하단 기준)", f"48.3/72.3={h1_low_pct}% (75.0조 기준 {h1_high_pct}%)", "OFFICIAL_SNAPSHOT", "SNAPSHOT_RECORDED"),
        ("C03", "1. 만기 구조 · 1–2월 발행 에코", "1월 11.7조, 1–2월 24.0조 원 및 2024년 1월 13.1조 원 3년물 에코", f"1월 {mat['jan_2027']}조 / 1–2월 {mat['jan_feb_2027']}조 (24.1월 대비 {echo_ratio}%)", "OFFICIAL_SNAPSHOT", "SNAPSHOT_RECORDED"),
        ("C04", "1. 만기 구조 · 공사채·여신채 병목", "LH 공사채 순발행 및 카드·캐피탈 여신채 차환 물량 중첩", "공개 일별 자동 API 미제공 — 발행 집계 수동 모니터링 필요", "MANUAL_CHECKLIST_NO_API", "CONTEXT_MONITORING"),
        ("C05", "2. 신용스프레드 · 우량채 기준", "2026년 12월 국고채 3년물 3.40–3.74%, AA- 4.405%(스프레드 66.4bp)", f"역산 국고3년 {rates['aa_minus_3y_early_dec'] - rates['aa_minus_spread_bp_early_dec'] / 100.0:.3f}% / AA- {rates['aa_minus_spread_bp_early_dec']}bp", "OFFICIAL_SNAPSHOT", "SNAPSHOT_RECORDED"),
        ("C06", "2. 신용스프레드 · 등급별 양극화", "AAA(45bp)–BBB-(646bp) 분포 및 AA- vs BBB+ 337bp 격차", f"AA- vs BBB+ +{sp['BBB+'] - sp['AA-']}bp / AAA vs BBB- +{sp['BBB-'] - sp['AAA']}bp", "OFFICIAL_SNAPSHOT", "SNAPSHOT_RECORDED"),
        ("C07", "2. 실증 · 크레딧 국면(코스피)", "장기 크레딧 스트레스 국면(HYG/IEF z<-0.75) 코스피 연환산 수익률", f"스트레스 {metrics['stress_ks_ann_pct']:+.2f}% vs 평시 {metrics['normal_ks_ann_pct']:+.2f}% (p={_fmt_p(metrics['p_ks'])})", "EMPIRICAL_REAL_DATA", _sig_status(metrics["p_ks"])),
        ("C08", "2. 실증 · 크레딧 국면(코스닥)", "장기 크레딧 스트레스 국면에서 성장주 비중 코스닥 수익률 취약성", f"스트레스 {metrics['stress_kq_ann_pct']:+.2f}% vs 평시 {metrics['normal_kq_ann_pct']:+.2f}% (p={_fmt_p(metrics['p_kq'])})", "EMPIRICAL_REAL_DATA", _sig_status(metrics["p_kq"])),
        ("C09", "2. 실증 · 매크로·크레딧 연동성", "원/달러 환율, 미 10년물, VIX, HYG-IEF 초과수익과 코스피 상관", f"FX r={metrics['r_fx_ks']:+.3f} / US10Y r={metrics['r_us10y_ks']:+.3f} / VIX r={metrics['r_vix_ks']:+.3f} / HYG-IEF r={metrics['r_cred_ks']:+.3f}", "EMPIRICAL_REAL_DATA", _sig_status(metrics["p_fx_ks"])),
        ("C10", "2. 실증 · FRED 실제 OAS 검증", "글로벌 HY·BBB OAS 일별 확대와 국내 증시 동행 상관관계 점검", fred_metric, "EMPIRICAL_REAL_DATA", fred_status),
        ("C11", "4. 실증 · 5주·20주 이평선 이탈", "코스피 5주·20주선 이탈 시 크레딧 60일 수익률 동행 격차(중첩 보정)", f"5주 {metrics['hyg_ief_below_5w_pct']:+.2f}% vs {metrics['hyg_ief_above_5w_pct']:+.2f}% / 20주 격차 {metrics['ma20_diff_pct_p']:+.2f}%p (HAC p={_fmt_p(metrics['p_ma20_nw'])}, 비중첩 n={metrics['n_ma20_nonoverlap']} p={_fmt_p(metrics['p_ma20_nonoverlap'])})", "EMPIRICAL_REAL_DATA", _sig_status(metrics["p_ma20_nonoverlap"])),
        ("C12", "4. 실증 · 크레딧 단기 시차 상관", "5일 HYG/IEF 변화율과 +1D/+20D 코스피·코스닥 선행 상관 점검", f"+1D KOSPI r={lead_1d['kospi_corr']:+.3f} (시차 포함) vs +20D r={lead_20d['kospi_corr']:+.4f} (HAC p={_fmt_p(lead_20d['kospi_nw_pvalue'])})", "EMPIRICAL_REAL_DATA", _sig_status(lead_20d["kospi_nw_pvalue"])),
        ("C13", "4. 실증 · 장기 방어 백테스트", "혜안 크레딧 방어(코스피+달러+현금) vs 코스피 100% MDD·Sharpe", f"혜안 MDD {hyean_bt['max_drawdown_pct']:.2f}% / Sharpe {hyean_bt['sharpe_ratio']:+.3f} vs 코스피 MDD {ks_bt['max_drawdown_pct']:.2f}%", "EMPIRICAL_REAL_DATA", "EMPIRICAL_REPORTED"),
        ("C14", "3. 스트레스 · Base & KOFIA 경보선", "Base AA- 60–70bp 박스권 유지 vs Caution 70–75bp 돌파", f"Base AA- {base_sc['aa_minus_spread_bp']}bp / Caution AA- {caut_sc['aa_minus_spread_bp']}bp (경보선 70–75bp)", "SCENARIO_STRESS_TEST", "STRESS_MODELED"),
        ("C15", "3. 스트레스 · Caution A- 금리·ICR", "A급 이하 +30–50bp 확대, A- 5.5–6.0%대 진입 및 ICR 경고선 하회", f"Caution A- {caut_sc['a_minus_rate_pct']}% (ICR {caut_sc['icr_a_minus_post']}x, 경고선 3.0x)", "SCENARIO_STRESS_TEST", "STRESS_MODELED"),
        ("C16", "3. 스트레스 · Stress BBB·CP 전이", "BBB급 +100bp+ 급등, 한계기업 ICR 1배 하회 및 CP·전단채 전이", f"Stress BBB+ {strs_sc['bbb_plus_rate_pct']}% (취약 ICR {strs_sc['icr_bbb_fragile_post']}x, CP +{strs_sc['cp_spillover_bp']}bp)", "SCENARIO_STRESS_TEST", "STRESS_MODELED"),
        ("C17", "3. 스트레스 · 2,000경로 방어 성과", "연초 스프레드 확대·유동성 마찰 2,000경로 방어 초과성과 분포", f"평균 {mc_df['outperformance_pct_p'].mean():+.2f}%p (방어 우위 {win_rate_mc:.1f}%, n=2,000)", "SCENARIO_STRESS_TEST", "STRESS_MODELED"),
        ("C18", "4. 체크리스트 · 수요예측·종목 필터", "1월 수요예측 언더/오버 격차 및 상반기 만기·단기차입금·ICR 필터", "개별 종목 공시·수요예측 API 부재 — 수동 체크리스트 항목으로 분리", "MANUAL_CHECKLIST_NO_API", "CONTEXT_MONITORING"),
    ]
    return pd.DataFrame(rows, columns=["claim_id", "section", "claim", "key_metric", "evidence_type", "status"])


def write_report(
    output_dir: Path,
    metrics: dict,
    audit_df: pd.DataFrame,
    backtest_df: pd.DataFrame,
    scenario_df: pd.DataFrame,
    r_summary_path: Path | None,
) -> None:
    r_block = ""
    if r_summary_path and r_summary_path.exists():
        r_block = f"\n## 3. R 독립 교차검증 요약 (`{r_summary_path.name}`)\n```text\n{r_summary_path.read_text(encoding='utf-8').strip()}\n```\n"

    fred_line = (
        f"`{metrics['fred_start_date']}`–`{metrics['fred_end_date']}` (`{metrics['fred_n_days']:,}` 영업일, ICE BofA 3년 롤링 제한 적용)"
        if metrics["fred_n_days"] > 0
        else "런타임 수집 불가 (`FRED_API_KEY` 시크릿 확인 필요 — 장기 HYG/IEF 실측치로 대체)"
    )

    md = f"""# 2027년 회사채 만기 도래 및 신용스프레드 양극화 정량 검증 리포트 (80% 실제 데이터 / 20% 스트레스 테스트)
- **시장 패널 실증 기간**: `{metrics['market_start_date']}`–`{metrics['market_end_date']}` (`{metrics['market_n_days']:,}` 영업일, `yfinance`)
- **장기 크레딧 ETF 실증 기간**: `{metrics['credit_start_date']}`–`{metrics['credit_end_date']}` (`{metrics['credit_n_days']:,}` 영업일, `HYG·LQD·IEF`)
- **FRED 실제 OAS 관측 기간**: {fred_line}
- **검증 원칙**: 순환 검증 배제, `.shift(1)` 미래참조 차단, 중첩 수익률 자기상관 보정(Newey-West HAC·비중첩 블록) 및 p-value 투명 보고

## 0. 원문 18대 핵심 명제 실증·스트레스 감사표 (`all_credit_claims_audit.csv`)
{audit_df.to_markdown(index=False)}

## 1. 5대 전략 실제 데이터 장기 백테스트 요약 (`backtest_summary.csv`)
{backtest_df.to_markdown(index=False)}

## 2. [가상 시나리오] 3대 차환 스트레스 테스트 요약 (`credit_stress_scenarios.csv`)
{scenario_df.to_markdown(index=False)}
{r_block}
## 한계와 가정 (Limitations & Assumptions)
1. `EMPIRICAL_REAL_DATA` 항목은 실제 공개 시장 데이터(`yfinance`, FRED)에 기반하나, 거래비용·세금·체결 슬리피지는 반영하지 않았습니다.
2. 국내 일별 등급별 신용스프레드(KOFIA/한국기업평가) 장기 공개 API 부재와 FRED ICE BofA OAS 3년 롤링 제한(2026년 4월 이후)을 고려해, 2026년 12월 국내 수치는 `OFFICIAL_SNAPSHOT`으로 분리하고 장기 실증에는 `HYG·LQD·IEF` 실측 ETF를 사용했습니다.
3. `Chart 2B`의 `+1D` 단기 상관은 한·미 시장 시차 효과를 포함하며 `+20D` 구간은 유의성이 약화됩니다. `Chart 5A`의 단순 일별 p-value(20주선 `{_fmt_p(metrics['p_ma20_naive'])}`)는 60일 중첩 수익률 자기상관 때문에 과대 계상되므로, 감사표에는 Newey-West HAC(`p={_fmt_p(metrics['p_ma20_nw'])}`)와 비중첩 60영업일 블록 검정(`p={_fmt_p(metrics['p_ma20_nonoverlap'])}`)을 기준 보고합니다.
4. `SCENARIO_STRESS_TEST` 항목(3대 시나리오 초기 쿠폰·ICR 가정 및 2,000경로 CP 전이·방어 성과)은 미래 차환 이벤트에 대한 가상 스트레스 가정이며, 실제 2027년 조기상환(Call) 여부 및 '연초 효과' 강도에 따라 결과는 달라질 수 있습니다.
"""
    (output_dir / "verification_report.md").write_text(md, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/study_config.yaml")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--r-summary", default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    market_panel, credit_panel, fred_panel = fetch_market_panels(config)
    maturity_df, spread_df = build_official_snapshot_tables(config)
    metrics, lead_lag_df, backtest_df = run_empirical_credit_analysis(market_panel, credit_panel, fred_panel, config)
    scenario_df, mc_df = run_credit_stress_simulation(config)
    audit_df = build_claims_audit(config, metrics, lead_lag_df, scenario_df, mc_df, backtest_df)

    market_panel.to_csv(out / "empirical_market_panel.csv")
    credit_panel.to_csv(out / "empirical_credit_etf_panel.csv")
    fred_panel.to_csv(out / "empirical_fred_oas_panel.csv", index=not fred_panel.empty)
    maturity_df.to_csv(out / "official_2027_maturity_snapshot.csv", index=False)
    spread_df.to_csv(out / "official_kr_spread_snapshot.csv", index=False)
    lead_lag_df.to_csv(out / "empirical_credit_lead_lag.csv", index=False)
    backtest_df.to_csv(out / "backtest_summary.csv", index=False)
    scenario_df.to_csv(out / "credit_stress_scenarios.csv", index=False)
    mc_df.to_csv(out / "mc_credit_stress_paths.csv", index=False)
    audit_df.to_csv(out / "all_credit_claims_audit.csv", index=False)

    generate_all_charts(out, maturity_df, spread_df, fred_panel, metrics, lead_lag_df, scenario_df, mc_df, backtest_df)

    r_path = Path(args.r_summary) if args.r_summary else None
    write_report(out, metrics, audit_df, backtest_df, scenario_df, r_path)


if __name__ == "__main__":
    main()
