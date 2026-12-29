# hyean-2027-credit-maturity-quant

2027년 연초 72.3–75조 원대 회사채 만기 도래와 신용스프레드 양극화 이슈를 **80% 실제 시장 데이터**(`yfinance` + FRED, 2006–2026)와 **20% 가상 시나리오 스트레스 테스트**로 분리해 검증하는 Python-R 교차검증 저장소입니다.

## 주요 산출물 (`outputs/`)
- `all_credit_claims_audit.csv`: 원문 18대 핵심 명제별 스냅샷·실증·스트레스·수동체크 감사표
- `backtest_summary.csv`: 5대 전략 실제 데이터 장기 백테스트 요약표 (CAGR, Vol, Sharpe, MDD, Calmar)
- `empirical_market_panel.csv`: 2006–2026년 실제 시장 패널 (KOSPI, KOSDAQ, US10Y, USD/KRW, VIX, 5주/20주 이평선)
- `empirical_credit_etf_panel.csv`: 2007–2026년 실제 크레딧 ETF 패널 (`HYG`, `LQD`, `IEF` 기반 초과수익·국면)
- `empirical_fred_oas_panel.csv`: FRED 공개 기간 내 실제 일별 OAS 시계열 (`HY`, `IG`, `BBB`)
- `credit_stress_scenarios.csv` / `mc_credit_stress_paths.csv`: 3대 차환 시나리오(ICR 3.0x·1.0x 민감도, CP 전이) 및 2,000경로 방어 초과성과
- `chart_1`–`chart_5`: 만기 집중도·스프레드 양극화·실증 국면/선행성·스트레스 테스트·백테스트·5주/20주선 이탈 차트 5종
- `verification_report.md` / `credit_r_summary.txt`: 종합 리포트 및 R 독립 교차검증 요약

## 실행 방법
```bash
pip install -r requirements.txt
python -m src.pipeline_workflow --output-dir outputs
Rscript r_analytics/credit_cross_validation.R outputs/empirical_credit_etf_panel.csv outputs/empirical_fred_oas_panel.csv outputs/mc_credit_stress_paths.csv outputs/credit_r_summary.txt
python -m src.pipeline_workflow --output-dir outputs --r-summary outputs/credit_r_summary.txt
pytest -v
```
