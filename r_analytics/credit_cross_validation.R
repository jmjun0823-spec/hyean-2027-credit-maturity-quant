args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4) {
  stop("Usage: Rscript credit_cross_validation.R <credit_etf_panel.csv> <fred_oas_panel.csv> <mc_stress_paths.csv> <out_summary.txt>")
}

credit <- read.csv(args[1], stringsAsFactors = FALSE)
fred <- read.csv(args[2], stringsAsFactors = FALSE)
mc <- read.csv(args[3], stringsAsFactors = FALSE)
out_path <- args[4]

# Part 1: 실제 장기 크레딧 ETF 데이터 OLS (KOSPI 수익률 ~ HYG-IEF + 환율 + VIX)
credit_clean <- na.omit(credit[, c("kospi_ret", "hyg_minus_ief_ret", "usdkrw_ret", "vix_ret")])
emp_fit <- lm(kospi_ret ~ hyg_minus_ief_ret + usdkrw_ret + vix_ret, data = credit_clean)
emp_sum <- summary(emp_fit)

# Part 2: FRED 실제 OAS 데이터 OLS (관측치 충분할 때만 실행)
has_fred <- nrow(fred) >= 30 && all(c("kospi_ret", "hy_oas_chg_bp", "usdkrw_ret") %in% names(fred))
if (has_fred) {
  fred_clean <- na.omit(fred[, c("kospi_ret", "hy_oas_chg_bp", "usdkrw_ret")])
  fred_fit <- lm(kospi_ret ~ hy_oas_chg_bp + usdkrw_ret, data = fred_clean)
  fred_sum <- summary(fred_fit)
}

# Part 3: 스트레스 테스트 2,000경로 다중회귀 교차검증
mc_fit <- lm(outperformance_pct_p ~ spread_shock_bp + fx_shock_pct + liquidity_drag_pct, data = mc)
mc_sum <- summary(mc_fit)

sink(out_path)
cat("=== R Independent Cross-Validation (Empirical + Stress Test) ===\n\n")
cat("[Part 1: Empirical Real Credit ETF OLS (KOSPI ~ HYG-IEF + USDKRW + VIX)]\n")
cat(sprintf("Obs: %d | Adj R2: %.4f\n", nrow(credit_clean), emp_sum$adj.r.squared))
print(emp_sum$coefficients)

cat("\n[Part 2: Empirical FRED Real OAS OLS (KOSPI ~ HY OAS Chg + USDKRW)]\n")
if (has_fred) {
  cat(sprintf("Obs: %d | Adj R2: %.4f\n", nrow(fred_clean), fred_sum$adj.r.squared))
  print(fred_sum$coefficients)
} else {
  cat("Skipped: FRED OAS observations < 30 or unavailable in this environment.\n")
}

cat("\n[Part 3: Stress Test 2,000-Path OLS Regression]\n")
cat(sprintf("Paths: %d | Mean Outperformance: %+.4f%%p | Adj R2: %.4f\n",
            nrow(mc), mean(mc$outperformance_pct_p), mc_sum$adj.r.squared))
print(mc_sum$coefficients)
sink()
