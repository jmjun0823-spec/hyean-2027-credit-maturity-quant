args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4) {
  stop("Usage: Rscript credit_cross_validation.R <credit_etf_panel.csv> <fred_oas_panel.csv> <mc_stress_paths.csv> <out_summary.txt>")
}

safe_read_csv <- function(path) {
  if (!file.exists(path) || is.na(file.info(path)$size) || file.info(path)$size == 0) {
    return(data.frame())
  }
  tryCatch(read.csv(path, stringsAsFactors = FALSE), error = function(e) data.frame())
}

to_numeric_df <- function(df, cols) {
  if (!all(cols %in% names(df)) || nrow(df) == 0) {
    return(data.frame())
  }
  out <- df[, cols, drop = FALSE]
  for (col in cols) {
    out[[col]] <- suppressWarnings(as.numeric(out[[col]]))
  }
  out
}

credit <- safe_read_csv(args[1])
fred <- safe_read_csv(args[2])
mc <- safe_read_csv(args[3])
out_path <- args[4]

# Part 1: 실제 장기 크레딧 ETF 데이터 OLS (na.omit 이후 행 수 검사)
req_credit <- c("kospi_ret", "hyg_minus_ief_ret", "usdkrw_ret", "vix_ret")
credit_num <- to_numeric_df(credit, req_credit)
credit_clean <- if (nrow(credit_num) > 0) na.omit(credit_num) else data.frame()
if (nrow(credit_clean) < 30) {
  detail <- if (nrow(credit_num) > 0) {
    cnts <- sapply(credit_num, function(x) sum(!is.na(x)))
    paste(names(cnts), cnts, sep = "=", collapse = ", ")
  } else {
    sprintf("missing columns or empty file (rows=%d)", nrow(credit))
  }
  stop(sprintf("Part 1 failed: non-NA rows=%d (<30). Details: %s", nrow(credit_clean), detail))
}
emp_fit <- lm(kospi_ret ~ hyg_minus_ief_ret + usdkrw_ret + vix_ret, data = credit_clean)
emp_sum <- summary(emp_fit)

# Part 2: FRED 실제 OAS 데이터 OLS (na.omit 이후 행 수 검사)
req_fred <- c("kospi_ret", "hy_oas_chg_bp", "usdkrw_ret")
fred_num <- to_numeric_df(fred, req_fred)
fred_clean <- if (nrow(fred_num) > 0) na.omit(fred_num) else data.frame()
has_fred <- nrow(fred_clean) >= 30
if (has_fred) {
  fred_fit <- lm(kospi_ret ~ hy_oas_chg_bp + usdkrw_ret, data = fred_clean)
  fred_sum <- summary(fred_fit)
}

# Part 3: 스트레스 테스트 2,000경로 다중회귀 교차검증
req_mc <- c("outperformance_pct_p", "spread_shock_bp", "fx_shock_pct", "liquidity_drag_pct")
mc_num <- to_numeric_df(mc, req_mc)
mc_clean <- if (nrow(mc_num) > 0) na.omit(mc_num) else data.frame()
if (nrow(mc_clean) < 30) {
  stop(sprintf("Part 3 failed: non-NA MC rows=%d (<30).", nrow(mc_clean)))
}
mc_fit <- lm(outperformance_pct_p ~ spread_shock_bp + fx_shock_pct + liquidity_drag_pct, data = mc_clean)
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
  cat(sprintf("Skipped: FRED OAS non-NA observations=%d (<30) or unavailable.\n", nrow(fred_clean)))
}

cat("\n[Part 3: Stress Test 2,000-Path OLS Regression]\n")
cat(sprintf("Paths: %d | Mean Outperformance: %+.4f%%p | Adj R2: %.4f\n",
            nrow(mc_clean), mean(mc_clean$outperformance_pct_p), mc_sum$adj.r.squared))
print(mc_sum$coefficients)
sink()
