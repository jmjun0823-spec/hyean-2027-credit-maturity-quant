# hyean-2027-credit-maturity-quant

2027년 연초 72.3–75.0조 원대 회사채 만기 도래와 신용스프레드 양극화 이슈를 **80% 실제 시장 데이터**(`yfinance` + FRED)와 **20% 가상 시나리오 스트레스 테스트**로 분리해 점검하는 Python–R 교차검증 저장소입니다.

과거 통계로 모든 주장을 단정하지 않으며, 공식 집계 스냅샷·실제 시장 시계열·가상 시나리오·수동 체크리스트를 모듈과 감사표에서 명확히 구분해 투명하게 보고합니다.

## 프로젝트 구조

```text
hyean-2027-credit-maturity-quant/
├── .github/
│   └── workflows/
│       └── ci.yml                       # GitHub Actions CI (Python 3.14 + R 4.6.2)
├── config/
│   └── study_config.yaml                # 데이터 기간·티커·공식 스냅샷·스트레스 가정
├── r_analytics/
│   └── credit_cross_validation.R        # R 독립 회귀 교차검증 (Part 1–3)
├── src/
│   ├── __init__.py
│   ├── real_data_loader.py              # 80% 실제 시장·크레딧 ETF·FRED OAS 수집
│   ├── empirical_analyzer.py            # 통계 검정(Newey-West HAC·비중첩)·백테스트
│   ├── stress_simulator.py              # 20% 3대 시나리오 ICR·2,000경로 시뮬레이터
│   ├── visualizer.py                    # 검증 차트 5종 생성 (Chart 1–5)
│   └── pipeline_workflow.py             # 전체 실행·18대 명제 감사표·리포트 생성
├── tests/
│   └── test_pipeline.py                 # 스키마·결측치·산출물 무결성 테스트 (pytest)
├── pyproject.toml
├── requirements.txt
└── README.md
```

## 최종 실행 결과 요약 (CI Run #7 · 2026-12-29 기준)

- **파이프라인 실행**: `verify-pipeline` 전체 통과 (`1m 31s`, `FRED_API_KEY` 시크릿 연동 완료)
- **FRED 공식 API 수신**: `BAMLH0A0HYM2` 784행 · `BAMLC0A0CM` 783행 · `BAMLC0A4CBBB` 784행 (2026년 4월 이후 ICE BofA OAS 3년 롤링 제공 구간)
- **실증 데이터 기간**
  - 시장 패널(`yfinance`): `2006-01-03`–`2026-12-24` (5,470영업일)
  - 장기 크레딧 ETF(`HYG·LQD·IEF`): `2008-06-19`–`2026-12-24` (4,828영업일)
  - FRED 실제 OAS(`HY·IG·BBB`): `2024-01-01`–`2026-12-24` (776영업일, 국내 영업일 교집합·일별 차분 기준)
- **검증 원칙**: 순환 검증 배제, `.shift(1)` 미래참조 차단, 중첩 수익률 자기상관 보정(Newey-West HAC·비중첩 60영업일 블록), 비유의 결과(`p >= 0.05`) 투명 보고

### 원문 18대 핵심 명제 점검 요약 (`all_credit_claims_audit.csv`, C01–C18)

| 구분 | 항목 | 핵심 결과 | 상태 |
| :--- | :--- | :--- | :--- |
| 공식 스냅샷 (C01–C03) | 만기 집중도 | 2027년 72.3–75.0조 원, 상반기 48.3조 원 (72.3조 기준 `66.8%`, 75.0조 기준 `64.4%`), 1월 11.7조 / 1–2월 24.0조 원 (24.1월 13.1조 대비 `89.3%`) | `SNAPSHOT_RECORDED` |
| 공식 스냅샷 (C05–C06) | 국내 3년물 스프레드 | 12월 국고3년 `3.40–3.74%`, AA- `4.405%` (`66.4bp`, 역산 국고3년 `3.741%`), AAA `45bp`–BBB- `646bp`, AA- vs BBB+ `+337bp` / AAA vs BBB- `+601bp` | `SNAPSHOT_RECORDED` |
| 실증 · 국면 비교 (C07–C08) | 평시 vs 스트레스 | KOSPI 스트레스 `+0.49%` vs 평시 `+11.41%` (`p = 0.3772`) / KOSDAQ `-2.15%` vs `+6.68%` (`p = 0.5366`) | `NOT_SIGNIFICANT (p>=0.05)` |
| 실증 · 매크로 (C09) | 환율·금리·VIX·ETF | FX `r = -0.239` / US10Y `r = +0.104` / VIX `r = -0.138` / HYG-IEF `r = +0.199` | `SIGNIFICANT (p<0.05)` |
| 실증 · FRED OAS (C10) | 실제 HY·BBB 연동 | HY–KOSPI `r = -0.189` (`p = 1.20e-07`), BBB–KOSDAQ `r = -0.206` (`2024-01-01`–`2026-12-24`, `n = 776`) | `SIGNIFICANT (p<0.05)` |
| 실증 · 이평선 동행 (C11) | 5주·20주 이탈 격차 | 5주선 `-0.19%` vs `+1.38%` / 20주선 `-1.72%` vs `+2.39%` (격차 `-4.11%p`, HAC `p = 1.63e-05`, 비중첩 `n = 81` `p = 0.0049`) | `SIGNIFICANT (p<0.05)` |
| 실증 · 단기 시차 (C12) | 5일 변화율 선행성 | `+1D` KOSPI `r = +0.119` (한·미 시차 포함) vs `+20D` `r = -0.0001` (HAC `p = 0.9978`) | `NOT_SIGNIFICANT (p>=0.05)` |
| 실증 · 백테스트 (C13) | 장기 방어 성과 | 혜안 방어 MDD `-32.95%` / Sharpe `+0.288` vs KOSPI MDD `-48.46%` | `EMPIRICAL_REPORTED` |
| 스트레스 (C14–C16) | 3대 시나리오 ICR·CP | Base AA- `65.0bp` / Caution AA- `75.0bp` · A- `5.97%` (ICR `2.93x`) / Stress BBB+ `9.16%` (취약 ICR `0.95x`, CP `+85.0bp`) | `STRESS_MODELED` |
| 스트레스 (C17) | 2,000경로 방어 | 주식 100% 대비 방어 배분(주식 50 / 달러 20 / 현금 30) 평균 `+1.23%p` (방어 우위 `71.7%`, `n = 2,000`) | `STRESS_MODELED` |
| 수동 모니터링 (C04, C18) | 공사채·수요예측·재무 | LH 공사채·여신채 중첩, 1월 수요예측 언더/오버 격차, 개별 종목 단기차입금·ICR 필터 (공개 일별 API 부재) | `CONTEXT_MONITORING` |

### 5대 전략 실제 데이터 장기 백테스트 (`backtest_summary.csv`, 2008–2026)

| 전략 | CAGR | Sharpe | MDD |
| :--- | :---: | :---: | :---: |
| 1. 100% KOSPI Buy & Hold | `+5.82%` | `+0.222` | `-48.46%` |
| 2. 100% KOSDAQ Buy & Hold | `+0.95%` | `+0.038` | `-57.25%` |
| 3. Static 50% KOSPI + 50% KOSDAQ | `+3.71%` | `+0.133` | `-51.69%` |
| 4. Credit-Stress Cash Buffer (KOSPI) | `+6.96%` | `+0.279` | `-44.10%` |
| 5. Hyean Credit-Defense (KOSPI+FX+Cash) | `+6.10%` | `+0.288` | `-32.95%` |

### R 독립 교차검증 요약 (`credit_r_summary.txt`)

- **Part 1 (실제 크레딧 ETF OLS, `n = 4,828`, `Adj R² = 0.0960`)**: `hyg_minus_ief_ret` `+0.2408` (`t = +8.79`, `p = 2.01e-18`), `usdkrw_ret` `-0.4008` (`t = -17.07`, `p = 1.64e-63`), `vix_ret` `-0.0110` (`t = -3.99`, `p = 6.83e-05`) — Python `C09` 단변량 상관 부호와 모두 일치합니다.
- **Part 2 (실제 FRED HY OAS OLS, `n = 776`, `Adj R² = 0.1020`)**: `hy_oas_chg_bp` `-0.000634` (`+10bp` 확대 시 약 `-0.63%`, `t = -5.62`, `p = 2.72e-08`), `usdkrw_ret` `-0.9959` (`t = -7.71`, `p = 4.02e-14`) — Python `C10`과 방향성이 일치하며, 원/달러 추가 시 설명력이 약 `+6.63%p` 상승합니다.
- **Part 3 (가상 스트레스 2,000경로 OLS, `Adj R² = 0.5983`)**: 평균 초과성과 `+1.2304%p`, `spread_shock_bp` `+0.0315` (`t = +34.99`), `fx_shock_pct` `+0.2288` (`t = +10.94`), `liquidity_drag_pct` `+0.3285` (`t = +2.81`, `p = 0.0049`). Python 시뮬레이터(`seed = 20261228`) 산출값의 **Python–R 산식 재현성**을 확인한 결과이며, 실제 시장의 인과관계를 의미하지 않습니다.

### 가상 스트레스 3대 시나리오 요약 (`credit_stress_scenarios.csv`)

| 시나리오 | 국고 3년 | AA- 스프레드 | A- 금리 (ICR, 기준 4.6x) | BBB+ 금리 (중위 2.2x / 취약 1.5x) | CP 전이 가정 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base | `3.65%` | `65.0bp` | `5.49%` (`3.18x`) | `7.77%` (`1.64x` / `1.12x`) | `+5bp` |
| Caution | `3.78%` | `75.0bp` | `5.97%` (`2.93x`) | `8.40%` (`1.52x` / `1.04x`) | `+25bp` |
| Stress | `3.94%` | `90.0bp` | `6.48%` (`2.70x`) | `9.16%` (`1.39x` / `0.95x`) | `+85bp` |

## 주요 산출물 (`outputs/`)

GitHub Actions 실행 후 `hyean-2027-credit-quant-outputs` 아티팩트에 아래 파일이 저장됩니다.

- `all_credit_claims_audit.csv`: 원문 18대 핵심 명제별 스냅샷·실증·스트레스·수동체크 감사표
- `official_2027_maturity_snapshot.csv` / `official_kr_spread_snapshot.csv`: 2026년 12월 국내 공개 집계 스냅샷 표
- `empirical_market_panel.csv`: 2006–2026년 실제 시장 패널 (KOSPI, KOSDAQ, US10Y, USD/KRW, VIX, 5주·20주 이평선)
- `empirical_credit_etf_panel.csv`: 2008–2026년 실제 크레딧 ETF 패널 (`HYG`, `LQD`, `IEF` 기반 초과수익·국면)
- `empirical_fred_oas_panel.csv`: FRED 공개 구간 내 실제 일별 OAS 시계열 (`HY`, `IG`, `BBB`)
- `empirical_credit_lead_lag.csv`: 5일 `HYG/IEF` 변화율 대비 향후 `+1D/+5D/+10D/+20D` 시차 상관 및 HAC p값
- `backtest_summary.csv`: 5대 전략 실제 데이터 장기 백테스트 요약표 (CAGR, Vol, Sharpe, MDD, Calmar)
- `credit_stress_scenarios.csv` / `mc_credit_stress_paths.csv`: 3대 차환 시나리오 및 2,000경로 방어 초과성과
- `credit_r_summary.txt` / `verification_report.md`: R 독립 교차검증 결과 및 GitHub Job Summary 종합 리포트
- `chart_1_maturity_and_spread_polarization.png`: 2027년 만기 집중도 및 국내 3년물 등급별 스프레드 양극화
- `chart_2_empirical_credit_lead_and_regime.png`: 장기 크레딧 국면별 수익률 및 단기 시차 상관
- `chart_3_refinancing_icr_stress_scenarios.png`: 3대 시나리오 ICR 압박 및 2,000경로 방어 초과성과 분포
- `chart_4_empirical_strategy_backtest.png`: 5대 전략 실제 데이터 장기 백테스트 비교
- `chart_5_ma_deviation_and_fred_oas.png`: 코스피 5주·20주선 이탈 동행 관계(HAC·비중첩) 및 FRED 실제 OAS 시계열

## 실행 방법

### 로컬 실행

```bash
pip install -r requirements.txt

# (선택) FRED 공식 API 키 설정 — 미설정 시 fredgraph.csv 폴백 시도
export FRED_API_KEY="YOUR_FRED_API_KEY"

python -m src.pipeline_workflow --output-dir outputs
Rscript r_analytics/credit_cross_validation.R outputs/empirical_credit_etf_panel.csv outputs/empirical_fred_oas_panel.csv outputs/mc_credit_stress_paths.csv outputs/credit_r_summary.txt
python -m src.pipeline_workflow --output-dir outputs --r-summary outputs/credit_r_summary.txt
pytest -v
```

### GitHub Actions 자동 실행

1. FRED 계정에서 무료 API 키를 발급받습니다.
2. 저장소의 **Settings → Security and quality → Secrets and variables → Actions → Repository secrets**에서 Name을 `FRED_API_KEY`로 등록합니다. (코드나 `README.md`에 실제 키 문자열을 직접 기재하지 마세요.)
3. `main` 브랜치 푸시 또는 **Actions → Hyean 2027 Credit Maturity Quant CI → Run workflow**로 수동 실행하면 `Summary` 리포트와 `outputs/` 아티팩트가 자동 생성됩니다.

## 한계와 가정 (Limitations & Assumptions)

1. `EMPIRICAL_REAL_DATA` 항목은 실제 공개 시장 데이터(`yfinance`, FRED)에 기반하나, 거래비용·세금·체결 슬리피지는 반영하지 않았습니다.
2. 국내 일별 등급별 신용스프레드(KOFIA/한국기업평가)의 장기 공개 API 부재와 FRED ICE BofA OAS 3년 롤링 제한(2026년 4월 이후)으로 인해, 2026년 12월 국내 수치는 `OFFICIAL_SNAPSHOT`으로 분리하고 장기 실증에는 `HYG·LQD·IEF` 실측 ETF를 사용했습니다.
3. 장기 크레딧 스트레스 국면 수익률 차이(`C07`, `C08`)와 `+20D` 장기 선행성(`C12`)은 통계적으로 유의하지 않았으며(`p >= 0.05`), `+1D` 단기 상관에는 한·미 시장 시차가 포함됩니다. R 회귀의 일반 OLS 표준오차 역시 일별 이분산성 미보정 상태이므로 방향성 참고 지표로 해석해야 합니다.
4. `SCENARIO_STRESS_TEST` 항목(`C14`–`C17`)과 R `Part 3` 회귀는 미래 차환 환경에 대한 가상 가정 및 산식 재현성 확인이며, 실제 2027년 조기상환(Call) 여부 및 기관 '연초 효과' 강도에 따라 결과는 달라질 수 있습니다.
