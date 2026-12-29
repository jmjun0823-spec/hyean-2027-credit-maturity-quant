from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.rcParams["axes.unicode_minus"] = False


def _fmt_p(p_val: float) -> str:
    if p_val < 0.001:
        return f"{p_val:.2e}"
    return f"{p_val:.3f}"


def generate_all_charts(
    output_dir: Path,
    maturity_df: pd.DataFrame,
    spread_df: pd.DataFrame,
    fred_panel: pd.DataFrame,
    metrics: Dict,
    lead_lag_df: pd.DataFrame,
    scenario_df: pd.DataFrame,
    mc_df: pd.DataFrame,
    backtest_df: pd.DataFrame,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    w = 0.34
    save_kw = {"bbox_inches": "tight", "pad_inches": 0.25}

    # Chart 1: 2027 Maturity Wall & KR Credit Spread Polarization (Official Snapshot)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=150)

    labels_1a = ["2024 Jan\n(3Y Issue)", "2027 Jan\nMaturity", "2027 Jan-Feb\nMaturity", "2027 H1\n(66.8%*)", "2027 FY\n(Low)", "2027 FY\n(High)"]
    vals_1a = maturity_df["amount_trillion_krw"].values
    colors_1a = ["#607D8B", "#E67E22", "#D35400", "#C0392B", "#1F4E78", "#15324E"]
    bars1 = ax1.bar(labels_1a, vals_1a, color=colors_1a, edgecolor="black", linewidth=0.8)
    for bar, v in zip(bars1, vals_1a):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}T", ha="center", va="bottom", fontweight="bold", fontsize=8.5)
    ax1.set_title("Chart 1A: 2027 KR Corporate Bond Maturity Wall (KRW Trillion)", fontweight="bold", fontsize=11)
    ax1.set_ylabel("Amount (KRW Trillion)")
    ax1.set_xlabel("*H1 48.3T = 66.8% of 72.3T low bound (64.4% of 75.0T high bound)", fontsize=8, color="#555555")
    ax1.set_ylim(0, float(np.max(vals_1a)) * 1.20)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    ratings = spread_df["rating"].values
    bps = spread_df["spread_bp"].values
    colors_1b = ["#1F4E78", "#2980B9", "#5DADE2", "#F39C12", "#E67E22", "#C0392B"]
    bars2 = ax2.bar(ratings, bps, color=colors_1b, edgecolor="black", linewidth=0.8)
    for bar, v in zip(bars2, bps):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 15, f"{int(v)}bp", ha="center", va="bottom", fontweight="bold", fontsize=9)
    ax2.annotate(
        "AA- vs BBB+ Gap:\n+337bp (3.37%p)",
        xy=(4, 402),
        xytext=(0.9, 520),
        arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.5),
        fontsize=9,
        fontweight="bold",
        color="#C0392B",
    )
    ax2.set_title("Chart 1B: KR 3Y Credit Spread Polarization (Dec 2026 Snapshot)", fontweight="bold", fontsize=11)
    ax2.set_ylabel("Credit Spread (bp)")
    ax2.set_xlabel("Early Dec 2026 AA- 4.405% (66.4bp) -> Implied KTB 3Y 3.741%", fontsize=8, color="#555555")
    ax2.set_ylim(0, float(np.max(bps)) * 1.20)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(output_dir / "chart_1_maturity_and_spread_polarization.png", **save_kw)
    plt.close()

    # Chart 2: Empirical Credit Regime Returns & Short-Term Lead-Lag Correlation (2007-2026)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=150)

    x = np.arange(2)
    ks_vals = [metrics["normal_ks_ann_pct"], metrics["stress_ks_ann_pct"]]
    kq_vals = [metrics["normal_kq_ann_pct"], metrics["stress_kq_ann_pct"]]
    b1 = ax1.bar(x - w / 2, ks_vals, w, label="KOSPI Ann. Return", color="#1F4E78", edgecolor="black")
    b2 = ax1.bar(x + w / 2, kq_vals, w, label="KOSDAQ Ann. Return", color="#D96B27", edgecolor="black")
    all_vals = ks_vals + kq_vals
    y_span = max(max(all_vals) - min(all_vals), 10.0)
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            offset = y_span * 0.04 if v >= 0 else -y_span * 0.10
            ax1.text(bar.get_x() + bar.get_width() / 2, v + offset, f"{v:+.1f}%", ha="center", fontweight="bold", fontsize=9)
    sig_tag = "NS" if metrics["p_ks"] >= 0.05 else "Sig"
    ax1.axhline(0, color="black", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Normal Credit\n(HYG/IEF z >= -0.75)", "Credit Stress\n(HYG/IEF z < -0.75)"])
    ax1.set_ylim(min(min(all_vals), 0) - y_span * 0.25, max(max(all_vals), 0) + y_span * 0.30)
    ax1.set_ylabel("Annualized Mean Return (%)")
    ax1.set_title(f"Chart 2A: Credit Regime Returns (KOSPI p={_fmt_p(metrics['p_ks'])}, {sig_tag})", fontweight="bold", fontsize=11)
    ax1.legend(loc="upper right")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    horizons = [f"+{h}D" for h in lead_lag_df["horizon_days"]]
    xh = np.arange(len(horizons))
    b2_ks = ax2.bar(xh - w / 2, lead_lag_df["kospi_corr"], w, label="HYG/IEF 5D Chg vs Fwd KOSPI", color="#2C3E50", edgecolor="black")
    b2_kq = ax2.bar(xh + w / 2, lead_lag_df["kosdaq_corr"], w, label="HYG/IEF 5D Chg vs Fwd KOSDAQ", color="#E67E22", edgecolor="black")
    corr_vals = np.concatenate([lead_lag_df["kospi_corr"].values, lead_lag_df["kosdaq_corr"].values])
    c_span = max(float(corr_vals.max() - corr_vals.min()), 0.08)
    for bars in (b2_ks, b2_kq):
        for bar in bars:
            v = bar.get_height()
            offset = c_span * 0.03 if v >= 0 else -c_span * 0.08
            ax2.text(bar.get_x() + bar.get_width() / 2, v + offset, f"{v:+.3f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.8, fontweight="bold")
    ax2.axhline(0, color="black", linewidth=0.9)
    ax2.set_xticks(xh)
    ax2.set_xticklabels(horizons)
    ax2.set_ylim(min(float(corr_vals.min()), 0.0) - c_span * 0.22, max(float(corr_vals.max()), 0.0) + c_span * 0.28)
    ax2.set_ylabel("Pearson Correlation (r)")
    ax2.set_xlabel("Note: +1D includes US-to-KR timezone lag; +20D fades near 0", fontsize=8, color="#555555")
    ax2.set_title("Chart 2B: Short-Term Credit-to-Equity Lag Corr (2007-2026)", fontweight="bold", fontsize=11)
    ax2.legend(loc="upper right")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(output_dir / "chart_2_empirical_credit_lead_and_regime.png", **save_kw)
    plt.close()

    # Chart 3: [Stress Test] 3-Scenario ICR Pressure & 2,000-Path Defense
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=150)

    xs = np.arange(len(scenario_df))
    bw = 0.26
    bars_am = ax1.bar(xs - bw, scenario_df["icr_a_minus_post"], bw, label="A- Post-Refi ICR (Base 4.6x)", color="#2980B9", edgecolor="black")
    bars_bm = ax1.bar(xs, scenario_df["icr_bbb_mid_post"], bw, label="BBB+ Mid ICR (Base 2.2x)", color="#E67E22", edgecolor="black")
    bars_bf = ax1.bar(xs + bw, scenario_df["icr_bbb_fragile_post"], bw, label="BBB+ Fragile ICR (Base 1.5x)", color="#C0392B", edgecolor="black")
    for bars in (bars_am, bars_bm, bars_bf):
        for bar in bars:
            v = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.06,
                f"{v:.2f}x",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85),
            )
    ax1.axhline(3.0, color="#1E8449", linestyle="--", linewidth=1.4, label="Warning Line (3.0x)")
    ax1.axhline(1.0, color="#641E16", linestyle=":", linewidth=1.6, label="Distress Line (1.0x)")
    xt_labels = [
        f"{r['scenario']}\n(A- {r['a_minus_rate_pct']:.2f}% | CP +{int(r['cp_spillover_bp'])}bp)"
        for _, r in scenario_df.iterrows()
    ]
    ax1.set_xticks(xs)
    ax1.set_xticklabels(xt_labels, fontsize=8.5)
    ax1.set_ylim(0, float(scenario_df["icr_a_minus_post"].max()) * 1.45)
    ax1.set_ylabel("Interest Coverage Ratio (x)")
    ax1.set_title("Chart 3A: [Stress Test] 3-Scenario Refinancing ICR & Yields", fontweight="bold", fontsize=11)
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    outperf = mc_df["outperformance_pct_p"]
    mean_op = float(outperf.mean())
    win_rate = float((outperf > 0).mean() * 100.0)
    ax2.hist(outperf, bins=35, color="#3498DB", edgecolor="black", alpha=0.8)
    ax2.axvline(mean_op, color="#C0392B", linestyle="--", linewidth=2, label=f"Mean: {mean_op:+.2f}%p (Win: {win_rate:.1f}%)")
    ax2.axvline(0.0, color="black", linestyle="-", linewidth=1.0, alpha=0.6)
    ax2.set_xlabel("Outperformance vs 100% Equity (%p)")
    ax2.set_ylabel("Frequency")
    ax2.set_title("Chart 3B: [Stress Test] Defense Outperf. (2,000 Paths)", fontweight="bold", fontsize=11)
    ax2.legend(loc="upper right", fontsize=9)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(output_dir / "chart_3_refinancing_icr_stress_scenarios.png", **save_kw)
    plt.close()

    # Chart 4: Empirical Strategy Backtest Comparison (No Look-Ahead Bias)
    fig, ax = plt.subplots(figsize=(13.2, 5.4), dpi=150)
    y_pos = np.arange(len(backtest_df))
    bar_colors = ["#C0392B", "#E67E22", "#5D6D7E", "#2980B9", "#009966"]
    sharpes = backtest_df["sharpe_ratio"].values
    ax.barh(y_pos, sharpes, height=0.55, color=bar_colors, edgecolor="black")
    ax.axvline(0, color="black", linewidth=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(backtest_df["strategy"], fontweight="bold")
    ax.invert_yaxis()

    for idx, row in backtest_df.iterrows():
        label = f"Sharpe {row['sharpe_ratio']:+.3f} | CAGR {row['cagr_pct']:+.2f}% | MDD {row['max_drawdown_pct']:.2f}%"
        ax.text(max(float(row["sharpe_ratio"]), 0.0) + 0.02, idx, label, va="center", fontweight="bold", fontsize=9)

    ax.set_xlim(min(0.0, float(np.min(sharpes))) - 0.1, max(float(np.max(sharpes)) + 0.72, 1.05))
    ax.set_xlabel("Annualized Sharpe Ratio (Empirical 2007-2026, excl. fees & taxes)", fontweight="bold")
    ax.set_title("Chart 4: Empirical Strategy Backtest Comparison (No Look-Ahead Bias)", fontweight="bold", fontsize=11.5)
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(output_dir / "chart_4_empirical_strategy_backtest.png", **save_kw)
    plt.close()

    # Chart 5: 5W/20W MA Deviation (Autocorrelation-Adjusted) & FRED Real OAS Series
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=150)

    ma_labels = ["Above 5W MA", "Below 5W MA", "Above 20W MA", "Below 20W MA"]
    ma_vals = [
        metrics["hyg_ief_above_5w_pct"],
        metrics["hyg_ief_below_5w_pct"],
        metrics["hyg_ief_above_20w_pct"],
        metrics["hyg_ief_below_20w_pct"],
    ]
    ma_colors = ["#2980B9", "#E67E22", "#1F4E78", "#C0392B"]
    mbars = ax1.bar(ma_labels, ma_vals, color=ma_colors, edgecolor="black")
    mspan = max(max(ma_vals) - min(ma_vals), 2.0)
    for bar, v in zip(mbars, ma_vals):
        offset = mspan * 0.05 if v >= 0 else -mspan * 0.11
        ax1.text(bar.get_x() + bar.get_width() / 2, v + offset, f"{v:+.2f}%", ha="center", fontweight="bold", fontsize=9)
    ax1.axhline(0, color="black", linewidth=0.9)
    ax1.set_ylim(min(min(ma_vals), 0) - mspan * 0.30, max(max(ma_vals), 0) + mspan * 0.30)
    ax1.set_ylabel("Mean 60D HYG/IEF Return (%)")
    ax1.set_xlabel(
        f"Co-movement check | 20W Non-Overlap (60D, n={metrics['n_ma20_nonoverlap']}): p={_fmt_p(metrics['p_ma20_nonoverlap'])} | HAC p={_fmt_p(metrics['p_ma20_nw'])}",
        fontsize=7.8,
        color="#555555",
    )
    ax1.set_title(
        f"Chart 5A: Credit 60D Perf. by KOSPI 5W/20W MA (20W HAC p={_fmt_p(metrics['p_ma20_nw'])})",
        fontweight="bold",
        fontsize=10.5,
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    if not fred_panel.empty and "hy_oas_bp" in fred_panel.columns:
        ax2.plot(fred_panel.index, fred_panel["hy_oas_bp"], label="US HY OAS (bp)", color="#C0392B", linewidth=1.4)
        if "bbb_oas_bp" in fred_panel.columns:
            ax2.plot(fred_panel.index, fred_panel["bbb_oas_bp"], label="US BBB OAS (bp)", color="#2980B9", linewidth=1.2)
        if "ig_oas_bp" in fred_panel.columns:
            ax2.plot(fred_panel.index, fred_panel["ig_oas_bp"], label="US IG OAS (bp)", color="#1E8449", linewidth=1.0, linestyle="--")
        ax2.xaxis.set_major_locator(mdates.AutoDateLocator())
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax2.tick_params(axis="x", rotation=25)
        ax2.set_title(f"Chart 5B: FRED Real OAS ({metrics['fred_start_date']} to {metrics['fred_end_date']})", fontweight="bold", fontsize=10.8)
        ax2.set_ylabel("Option-Adjusted Spread (bp)")
        ax2.set_xlabel("Note: ICE BofA OAS capped at 3Y rolling window on FRED since Apr 2026", fontsize=7.8, color="#555555")
        ax2.legend(loc="upper right", fontsize=8.5)
        ax2.grid(True, linestyle="--", alpha=0.4)
    else:
        ax2.text(
            0.5,
            0.5,
            "FRED OAS series unavailable.\nSet FRED_API_KEY in GitHub Secrets\n(or check fredgraph.csv access).",
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color="#555555",
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#F4F6F7", edgecolor="#BDC3C7"),
        )
        ax2.set_title("Chart 5B: FRED Real OAS (Unavailable)", fontweight="bold", fontsize=10.8)
        ax2.axis("off")

    plt.tight_layout()
    plt.savefig(output_dir / "chart_5_ma_deviation_and_fred_oas.png", **save_kw)
    plt.close()
