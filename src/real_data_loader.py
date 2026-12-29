from __future__ import annotations

import io
import json
import os
import time
import urllib.parse
import urllib.request
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import yfinance as yf


def _parse_fred_json(raw_text: str, series_id: str, start_date: str, end_date: str) -> pd.Series:
    payload = json.loads(raw_text)
    if "error_message" in payload:
        raise ValueError(f"FRED API error for {series_id}: {payload['error_message']}")
    obs = payload.get("observations", [])
    if not obs:
        raise ValueError(f"FRED API returned empty observations for {series_id}")
    df = pd.DataFrame(obs)[["date", "value"]]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date")
    s = df.set_index("date")["value"].loc[start_date:end_date]
    s = s[~s.index.duplicated(keep="last")]
    s.name = series_id
    return s


def _parse_fred_csv(raw_text: str, series_id: str, start_date: str, end_date: str) -> pd.Series:
    df = pd.read_csv(io.StringIO(raw_text))
    if df.shape[1] < 2:
        raise ValueError(f"Unexpected FRED CSV format for {series_id}")
    date_col, val_col = df.columns[0], df.columns[1]
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col)
    s = df.set_index(date_col)[val_col].loc[start_date:end_date]
    s = s[~s.index.duplicated(keep="last")]
    s.name = series_id
    return s


def fetch_fred_series(
    series_id: str,
    start_date: str,
    end_date: str,
    retries: int = 3,
    backoff_sec: float = 2.0,
) -> pd.Series:
    """
    FRED 실제 일별 신용스프레드(OAS) 시계열 수집:
    1순위: 환경변수 FRED_API_KEY가 있으면 공식 JSON REST API 사용 (CI IP 차단 방지)
    2순위: 무키 공개 엔드포인트 fredgraph.csv 폴백
    참고: BAMLH0A0HYM2 등 ICE BofA OAS는 2026년 4월 이후 FRED에서 최근 3년 관측치만 제공합니다.
    """
    api_key = os.getenv("FRED_API_KEY", "").strip()
    if api_key:
        params = urllib.parse.urlencode(
            {
                "series_id": series_id,
                "api_key": api_key,
                "file_type": "json",
                "observation_start": start_date,
                "observation_end": end_date,
            }
        )
        api_url = f"https://api.stlouisfed.org/fred/series/observations?{params}"
        for attempt in range(1, retries + 1):
            try:
                req = urllib.request.Request(
                    api_url,
                    headers={"User-Agent": "hyean-quant-pipeline/2.1", "Accept": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=25) as resp:
                    raw = resp.read().decode("utf-8")
                s = _parse_fred_json(raw, series_id, start_date, end_date)
                valid_n = int(s.notna().sum())
                if valid_n > 0:
                    print(f"[INFO] FRED {series_id}: {valid_n} valid rows via official API.")
                    return s
                raise ValueError(f"FRED API returned 0 non-null rows for {series_id}")
            except Exception as exc:  # noqa: BLE001
                err_msg = str(exc).replace(api_key, "***")
                print(f"[WARN] FRED API attempt {attempt}/{retries} failed for {series_id}: {err_msg}")
                if attempt < retries:
                    time.sleep(backoff_sec * attempt)
    else:
        print(f"[INFO] FRED_API_KEY not set; trying public fredgraph.csv fallback for {series_id}.")

    csv_url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={urllib.parse.quote(series_id)}"
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                csv_url,
                headers={"User-Agent": "Mozilla/5.0", "Accept": "text/csv,*/*"},
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                raw = resp.read().decode("utf-8")
            s = _parse_fred_csv(raw, series_id, start_date, end_date)
            valid_n = int(s.notna().sum())
            if valid_n > 0:
                print(f"[INFO] FRED {series_id}: {valid_n} valid rows via fredgraph.csv.")
                return s
            raise ValueError(f"fredgraph.csv returned 0 non-null rows for {series_id}")
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < retries:
                time.sleep(backoff_sec * attempt)

    print(f"[WARN] FRED series {series_id} unavailable after all attempts: {last_err}")
    return pd.Series(dtype="float64", name=series_id)


def _extract_close_panel(raw: pd.DataFrame, tickers: Dict[str, str]) -> pd.DataFrame:
    if raw is None or raw.empty:
        raise RuntimeError("yfinance returned empty data.")
    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" in raw.columns.get_level_values(0):
            close = raw["Close"].copy()
        elif "Close" in raw.columns.get_level_values(1):
            close = raw.xs("Close", axis=1, level=1).copy()
        else:
            raise RuntimeError("yfinance MultiIndex response missing 'Close' level.")
    else:
        col = "Close" if "Close" in raw.columns else raw.columns[0]
        close = raw[[col]].copy()
        if len(tickers) == 1:
            only_key = next(iter(tickers.keys()))
            close.columns = [only_key]

    inv_map = {v: k for k, v in tickers.items()}
    close = close.rename(columns=inv_map)
    for c in close.columns:
        close[c] = pd.to_numeric(close[c], errors="coerce")

    idx = pd.to_datetime(close.index, errors="coerce")
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    close.index = idx
    close = close.loc[close.index.notna()].sort_index()
    close = close[~close.index.duplicated(keep="last")]
    return close


def _download_close_with_retry(
    tickers: Dict[str, str],
    start: str,
    end: str,
    retries: int = 3,
    backoff_sec: float = 2.0,
) -> pd.DataFrame:
    """yfinance 일괄 다운로드 후 누락 또는 전량 결측 티커를 개별 재시도합니다."""
    expected_years = max(1.0, (pd.Timestamp(end) - pd.Timestamp(start)).days / 365.25)
    min_valid_rows = int(max(50, min(expected_years * 120, 1000)))

    try:
        raw = yf.download(
            list(tickers.values()),
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
            threads=False,
        )
        close = _extract_close_panel(raw, tickers) if (raw is not None and not raw.empty) else pd.DataFrame()
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] Batch yfinance download failed ({exc}); switching to per-ticker retry.")
        close = pd.DataFrame()

    for key, symbol in tickers.items():
        if (key in close.columns) and (int(close[key].notna().sum()) >= min_valid_rows):
            continue
        for attempt in range(1, retries + 1):
            print(f"[WARN] Retrying missing/sparse yfinance ticker {symbol} ({attempt}/{retries})...")
            time.sleep(backoff_sec * attempt)
            try:
                sub_raw = yf.download(
                    symbol,
                    start=start,
                    end=end,
                    auto_adjust=True,
                    progress=False,
                    threads=False,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[WARN] Download error for {symbol}: {exc}")
                continue
            if sub_raw is None or sub_raw.empty:
                continue
            sub_close = _extract_close_panel(sub_raw, {key: symbol})
            valid_n = int(sub_close[key].notna().sum()) if key in sub_close.columns else 0
            if valid_n >= min_valid_rows:
                if close.empty:
                    close = sub_close[[key]].copy()
                else:
                    close = close.reindex(close.index.union(sub_close.index)).sort_index()
                    close[key] = sub_close[key]
                print(f"[INFO] Recovered {symbol}: {valid_n} valid rows.")
                break

    counts = {k: (int(close[k].notna().sum()) if k in close.columns else 0) for k in tickers}
    bad = [k for k, cnt in counts.items() if cnt < min_valid_rows]
    if bad:
        raise RuntimeError(f"Missing or insufficient yfinance data after retries: {bad} | counts={counts}")
    print(f"[INFO] yfinance valid row counts: {counts}")
    return close


def _safe_pct_change(series: pd.Series, periods: int = 1) -> pd.Series:
    return series.pct_change(periods=periods).replace([np.inf, -np.inf], np.nan)


def fetch_market_panels(config: Dict) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    실제 시장 데이터(yfinance + FRED)를 분리 수집합니다. 합성 데이터는 일절 혼입하지 않습니다.
    1) market_panel: 2006–2026년 장기 실측 패널 (KOSPI, KOSDAQ, US10Y, USDKRW, VIX)
    2) credit_panel: 2008–2026년 크레딧 ETF 실측 패널 (HYG, LQD, IEF 기반 초과수익·국면)
    3) fred_panel: FRED 공개 범위 내 실제 일별 OAS 시계열 (HY, IG, BBB)
    """
    start = config["study"]["start_date"]
    end = config["study"]["end_date"]
    tickers = config["tickers"]

    close = _download_close_with_retry(tickers, start, end)
    required_core = ["kospi", "kosdaq", "us10y", "usdkrw", "vix"]
    missing_core = [c for c in required_core if c not in close.columns]
    if missing_core:
        raise RuntimeError(f"Missing required market tickers: {missing_core}")

    market_panel = close[required_core].ffill().dropna(subset=["kospi", "kosdaq"]).copy()
    market_panel["kospi_ret"] = _safe_pct_change(market_panel["kospi"])
    market_panel["kosdaq_ret"] = _safe_pct_change(market_panel["kosdaq"])
    market_panel["usdkrw_ret"] = _safe_pct_change(market_panel["usdkrw"])
    market_panel["vix_ret"] = _safe_pct_change(market_panel["vix"])
    market_panel["us10y_chg_bp"] = market_panel["us10y"].diff() * 100.0
    market_panel["vix_chg"] = market_panel["vix"].diff()
    market_panel["kospi_ma5w"] = market_panel["kospi"].rolling(25).mean()
    market_panel["kospi_ma20w"] = market_panel["kospi"].rolling(100).mean()
    market_panel["kospi_below_ma5w"] = (market_panel["kospi"] < market_panel["kospi_ma5w"]).astype(int)
    market_panel["kospi_below_ma20w"] = (market_panel["kospi"] < market_panel["kospi_ma20w"]).astype(int)
    market_panel = market_panel.dropna(subset=["kospi_ret", "kosdaq_ret"]).copy()

    etf_cols = [c for c in ["hyg", "lqd", "ief"] if c in close.columns]
    if len(etf_cols) != 3:
        raise RuntimeError(f"Missing required credit ETF tickers from yfinance: {set(['hyg', 'lqd', 'ief']) - set(etf_cols)}")

    base_cols = [
        "kospi", "kosdaq", "kospi_ret", "kosdaq_ret", "usdkrw_ret",
        "us10y_chg_bp", "vix_ret", "kospi_ma5w", "kospi_ma20w",
        "kospi_below_ma5w", "kospi_below_ma20w",
    ]
    credit_panel = market_panel[base_cols].join(
        close[["hyg", "lqd", "ief"]].ffill(),
        how="inner",
    )
    credit_panel = credit_panel.dropna(subset=["hyg", "lqd", "ief"]).copy()
    credit_panel["hyg_ret"] = _safe_pct_change(credit_panel["hyg"])
    credit_panel["lqd_ret"] = _safe_pct_change(credit_panel["lqd"])
    credit_panel["ief_ret"] = _safe_pct_change(credit_panel["ief"])
    credit_panel["hyg_minus_ief_ret"] = credit_panel["hyg_ret"] - credit_panel["ief_ret"]
    credit_panel["hyg_minus_lqd_ret"] = credit_panel["hyg_ret"] - credit_panel["lqd_ret"]
    credit_panel["hyg_ief_ratio"] = credit_panel["hyg"] / credit_panel["ief"]

    win = int(config["study"].get("credit_stress_window", 60))
    z_thr = float(config["study"].get("credit_stress_z_threshold", 0.75))
    credit_panel["hyg_ief_60d_pct"] = _safe_pct_change(credit_panel["hyg_ief_ratio"], periods=win) * 100.0
    mu = credit_panel["hyg_ief_60d_pct"].rolling(252).mean()
    sd = credit_panel["hyg_ief_60d_pct"].rolling(252).std(ddof=1).replace(0.0, np.nan)
    credit_panel["credit_stress_z"] = (credit_panel["hyg_ief_60d_pct"] - mu) / sd
    credit_panel["credit_stress_regime"] = (credit_panel["credit_stress_z"] < -z_thr).astype(int)
    credit_panel = credit_panel.dropna(subset=["hyg_minus_ief_ret", "hyg_minus_lqd_ret", "credit_stress_z"]).copy()

    # R 회귀 필수 컬럼 교집합 사전 점검 (전량 NA 상태로 R에 넘어가는 문제 차단)
    r_req = ["kospi_ret", "hyg_minus_ief_ret", "usdkrw_ret", "vix_ret"]
    non_na_overlap = int(credit_panel[r_req].dropna().shape[0])
    if non_na_overlap < 200:
        col_cnts = {c: int(credit_panel[c].notna().sum()) for c in r_req}
        raise RuntimeError(f"Insufficient complete cases in credit_panel for R OLS: overlap={non_na_overlap} | counts={col_cnts}")

    fred_frames = {
        key: fetch_fred_series(sid, start, end)
        for key, sid in config["fred_series"].items()
    }
    fred_raw = pd.DataFrame(fred_frames).sort_index()
    if not fred_raw.empty and fred_raw.notna().any().any():
        idx = pd.to_datetime(fred_raw.index)
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_localize(None)
        fred_raw.index = idx
        fred_panel = market_panel[["kospi_ret", "kosdaq_ret", "usdkrw_ret", "us10y_chg_bp"]].join(
            fred_raw.ffill(),
            how="inner",
        )
        valid_oas_cols = [c for c in ["hy_oas", "ig_oas", "bbb_oas"] if c in fred_panel.columns and fred_panel[c].notna().any()]
        if valid_oas_cols:
            fred_panel = fred_panel.dropna(subset=valid_oas_cols).copy()
            for c in valid_oas_cols:
                fred_panel[f"{c}_bp"] = fred_panel[c] * 100.0
                fred_panel[f"{c}_chg_bp"] = fred_panel[f"{c}_bp"].diff()
            if "bbb_oas_bp" in fred_panel.columns and "ig_oas_bp" in fred_panel.columns:
                fred_panel["bbb_ig_gap_bp"] = fred_panel["bbb_oas_bp"] - fred_panel["ig_oas_bp"]
            req_chg = "hy_oas_chg_bp" if "hy_oas_chg_bp" in fred_panel.columns else f"{valid_oas_cols[0]}_chg_bp"
            fred_panel = fred_panel.dropna(subset=[req_chg]).copy()
        else:
            fred_panel = pd.DataFrame()
    else:
        fred_panel = pd.DataFrame()

    if fred_panel.empty:
        fred_panel = pd.DataFrame(
            columns=["kospi_ret", "kosdaq_ret", "usdkrw_ret", "us10y_chg_bp", "hy_oas_bp", "hy_oas_chg_bp", "bbb_oas_bp", "bbb_oas_chg_bp"]
        )

    return market_panel, credit_panel, fred_panel


def build_official_snapshot_tables(config: Dict) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """글 1–2장의 금융투자협회·한국기업평가 공개 원천 수치를 감사 표로 정리합니다."""
    snap = config["official_snapshot_2026_12"]
    mat = snap["maturity_trillion_krw"]
    maturity_df = pd.DataFrame(
        [
            {"period": "2024년 1월 발행(3년물 원인)", "amount_trillion_krw": mat["jan_2024_3y_issuance"], "share_of_2027_low_pct": round(mat["jan_2024_3y_issuance"] / mat["full_year_2027_low"] * 100, 1)},
            {"period": "2027년 1월 만기", "amount_trillion_krw": mat["jan_2027"], "share_of_2027_low_pct": round(mat["jan_2027"] / mat["full_year_2027_low"] * 100, 1)},
            {"period": "2027년 1–2월 합산", "amount_trillion_krw": mat["jan_feb_2027"], "share_of_2027_low_pct": round(mat["jan_feb_2027"] / mat["full_year_2027_low"] * 100, 1)},
            {"period": "2027년 상반기 합산", "amount_trillion_krw": mat["h1_2027"], "share_of_2027_low_pct": mat["h1_share_pct"]},
            {"period": "2027년 연간 총계(하단)", "amount_trillion_krw": mat["full_year_2027_low"], "share_of_2027_low_pct": 100.0},
            {"period": "2027년 연간 총계(상단)", "amount_trillion_krw": mat["full_year_2027_high"], "share_of_2027_low_pct": round(mat["full_year_2027_high"] / mat["full_year_2027_low"] * 100, 1)},
        ]
    )

    spreads = snap["kr_rating_spreads_bp"]
    aa_minus = spreads["AA-"]
    spread_df = pd.DataFrame(
        [
            {
                "rating": rating,
                "spread_bp": bp,
                "spread_pct_p": round(bp / 100.0, 2),
                "gap_vs_aa_minus_bp": bp - aa_minus,
            }
            for rating, bp in spreads.items()
        ]
    )
    return maturity_df, spread_df
