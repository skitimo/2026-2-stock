"""Clean, separated, publication-grade visualizations for thesis & presentation slides.

Instead of cramming 8 overlapping lines into one cluttered figure, each figure has a
single clear message, crisp typography, direct end-of-line/bar annotations, and 300 DPI.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import warnings

from src.backtest import BacktestResult

# Clean modern academic styling
plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def plot_clean_wealth_comparison(
    ticker: str,
    selected_results: dict[str, BacktestResult],
    out_path: Path,
) -> None:
    """Figure 1: Focused Wealth Curve (only 4 key models — zero clutter!)."""
    fig, ax = plt.subplots(figsize=(12, 6))

    styles = [
        ("#222222", "--", 2.3),  # Vanilla DCA
        ("#9467bd", "-", 1.7),   # Causal EMD-TI-LSTM
        ("#1f77b4", "-", 2.0),   # Stage 1 HMM+HARVol
        ("#d62728", "-", 2.6),   # Proposed Monotonic Hybrid
    ]

    first_ec = next(iter(selected_results.values())).equity_curve
    ax.fill_between(
        first_ec.index,
        0,
        first_ec["total_invested"] / 1000.0,
        color="#e5e7eb",
        alpha=0.55,
        label="Total Cash Contributed ($240K)",
    )

    end_points: list[tuple[float, str, str]] = []
    for (name, res), (color, ls, lw) in zip(selected_results.items(), styles):
        ec = res.equity_curve
        y_k = ec["nav"] / 1000.0
        ax.plot(ec.index, y_k, label=name, color=color, linestyle=ls, linewidth=lw)
        end_points.append((float(y_k.iloc[-1]), f" ${y_k.iloc[-1]:,.0f}K", color))

    # Avoid overlapping end labels vertically
    end_points.sort(key=lambda x: x[0])
    y_max = max(p[0] for p in end_points)
    min_gap = y_max * 0.045
    placed_y: list[float] = []
    x_end = first_ec.index[-1]
    for val, txt, color in end_points:
        y_pos = val
        for py in placed_y:
            if abs(y_pos - py) < min_gap:
                y_pos = py + min_gap
        placed_y.append(y_pos)
        ax.text(x_end, y_pos, txt, color=color, fontsize=9.5, fontweight="bold", va="center")

    ax.set_title(f"{ticker}: Portfolio Growth — Key Models vs. Vanilla DCA (2006–2025, $1,000/mo)")
    ax.set_ylabel("Portfolio Value ($ Thousands)")
    ax.set_xlabel("Year")
    ax.set_xlim(first_ec.index[0], first_ec.index[-1] + pd.DateOffset(months=18))
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9)
    ax.grid(True)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_clean_drawdown_comparison(
    ticker: str,
    dca_res: BacktestResult,
    hmm_res: BacktestResult,
    hybrid_res: BacktestResult,
    out_path: Path,
) -> None:
    """Figure 2: Clean Drawdown Comparison (shows crash protection visually at a glance)."""
    fig, ax = plt.subplots(figsize=(12, 5.2))

    def _dd(res: BacktestResult) -> pd.Series:
        idx = res.equity_curve["twr_index"]
        return (idx / idx.cummax() - 1.0) * 100.0

    dd_dca = _dd(dca_res)
    dd_hmm = _dd(hmm_res)
    dd_hyb = _dd(hybrid_res)

    ax.fill_between(
        dd_dca.index, dd_dca, 0, color="#6b7280", alpha=0.22,
        label=f"Vanilla DCA (Max DD: {dd_dca.min():.1f}%)"
    )
    ax.plot(dd_dca.index, dd_dca, color="#374151", linestyle="--", linewidth=1.4)
    ax.plot(
        dd_hmm.index, dd_hmm, color="#1f77b4", linewidth=1.8,
        label=f"Stage 1: HMM + HAR-RV (Max DD: {dd_hmm.min():.1f}%)"
    )
    ax.plot(
        dd_hyb.index, dd_hyb, color="#d62728", linewidth=2.2,
        label=f"Proposed Monotonic Hybrid (Max DD: {dd_hyb.min():.1f}%)"
    )

    # Highlight major historical crash zones subtly
    for label, s, e in [
        ("2008 GFC", "2008-01-01", "2009-06-30"),
        ("COVID", "2020-02-01", "2020-06-01"),
        ("2022 Rate Hike", "2022-01-01", "2022-12-31"),
    ]:
        ax.axvspan(pd.Timestamp(s), pd.Timestamp(e), color="#fee2e2", alpha=0.35, zorder=0)
        ax.text(
            pd.Timestamp(s) + (pd.Timestamp(e) - pd.Timestamp(s)) / 2,
            -3.0,
            label,
            ha="center",
            va="top",
            fontsize=8.5,
            color="#991b1b",
            fontweight="bold",
        )

    ax.set_title(f"{ticker}: Crash Protection — Time-Weighted Drawdown vs. Vanilla DCA")
    ax.set_ylabel("Drawdown (%)")
    ax.set_xlabel("Year")
    ax.set_ylim(min(dd_dca.min() - 5, -60), 2)
    ax.legend(loc="lower right", frameon=True, facecolor="white")
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_multi_asset_hero(
    multi_results: dict[str, BacktestResult],
    weights_multi: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 3: Multi-Asset Hero Chart (Wealth Curve + Clean Stacked Area Allocation)."""
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 8.5), gridspec_kw={"height_ratios": [1.35, 1.0]}, sharex=True)

    styles = {
        "Vanilla DCA (SPY 100%)": ("#6b7280", "--", 1.8),
        "Vanilla DCA (50/50 SPY+QQQ)": ("#1f77b4", "--", 2.0),
        "Vanilla DCA (QQQ 100%)": ("#111827", ":", 2.1),
        "Proposed Hero: Multi-Asset Regime Rotator": ("#d62728", "-", 2.8),
    }

    first_ec = next(iter(multi_results.values())).equity_curve
    axes[0].fill_between(
        first_ec.index, 0, first_ec["total_invested"] / 1000.0,
        color="#e5e7eb", alpha=0.5, label="Total Invested ($240K)"
    )

    end_pts = []
    for name, res in multi_results.items():
        ec = res.equity_curve
        c, ls, lw = styles.get(name, ("#2ca02c", "-", 2.0))
        yk = ec["nav"] / 1000.0
        axes[0].plot(ec.index, yk, label=name, color=c, linestyle=ls, linewidth=lw)
        end_pts.append((float(yk.iloc[-1]), f" ${yk.iloc[-1]:,.0f}K", c))

    end_pts.sort(key=lambda x: x[0])
    y_max = max(p[0] for p in end_pts)
    placed = []
    for val, txt, c in end_pts:
        yp = val
        for py in placed:
            if abs(yp - py) < y_max * 0.055:
                yp = py + y_max * 0.055
        placed.append(yp)
        axes[0].text(first_ec.index[-1], yp, txt, color=c, fontsize=9.5, fontweight="bold", va="center")

    axes[0].set_title("Multi-Asset Hero: Regime-Aware Rotation (SPY + QQQ + US3M) vs. Vanilla DCA")
    axes[0].set_ylabel("Portfolio Value ($K)")
    axes[0].set_xlim(first_ec.index[0], first_ec.index[-1] + pd.DateOffset(months=18))
    axes[0].legend(loc="upper left", frameon=True, facecolor="white", fontsize=9)
    axes[0].grid(True)

    # Panel 2: Monthly Stacked Area Allocation (SPY vs QQQ vs US3M Cash)
    w_oos = weights_multi.loc[first_ec.index[0] : first_ec.index[-1]].resample("ME").last().ffill()
    w_spy = (w_oos["SPY"] * 100.0).clip(0, 100)
    w_qqq = (w_oos["QQQ"] * 100.0).clip(0, 100)
    w_cash = (100.0 - w_spy - w_qqq).clip(0, 100)

    axes[1].stackplot(
        w_oos.index,
        w_qqq,
        w_spy,
        w_cash,
        labels=["QQQ (Growth)", "SPY (Core/Defensive)", "US3M T-Bills (Safe Harbor)"],
        colors=["#ef4444", "#3b82f6", "#9ca3af"],
        alpha=0.82,
    )
    axes[1].set_title("Dynamic Portfolio Allocation Over Time (Stacked %)")
    axes[1].set_ylabel("Allocation (%)")
    axes[1].set_xlabel("Year")
    axes[1].set_ylim(0, 100)
    axes[1].legend(loc="lower left", ncol=3, frameon=True, facecolor="white", fontsize=9)
    axes[1].grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_metrics_bar_dashboard(
    asset_label: str,
    summary_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 4: Ultra-readable 4-panel horizontal bar dashboard comparing ALL models."""
    sub = summary_df[summary_df["Asset"] == asset_label].copy().iloc[::-1]

    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))
    fig.suptitle(
        f"{asset_label}: Side-by-Side Model Comparison Dashboard (2006–2025, 10 bps Fee)",
        fontsize=14,
        fontweight="bold",
    )

    def _bar_colors(names: pd.Series) -> list[str]:
        cols = []
        for n in names:
            if "Vanilla DCA" in n:
                cols.append("#4b5563")
            elif "Proposed" in n or "Monotonic" in n or "Rotator" in n:
                cols.append("#dc2626")
            elif "HMM" in n:
                cols.append("#2563eb")
            elif "EMD" in n:
                cols.append("#7c3aed")
            else:
                cols.append("#0d9488")
        return cols

    colors = _bar_colors(sub["Strategy"])
    y_pos = np.arange(len(sub))

    panels = [
        (axes[0, 0], "XIRR_Pct", "Annualized XIRR (%)", "{:.2f}%", False),
        (axes[0, 1], "Sharpe", "Sharpe Ratio (vs. US3M)", "{:.2f}", False),
        (axes[1, 0], "Max_DD_Pct", "Max Drawdown (%) — Closer to 0 is Better", "{:.1f}%", True),
        (axes[1, 1], "Calmar", "Calmar Ratio (CAGR / |Max DD|)", "{:.2f}", False),
    ]

    for ax, col, title, fmt, is_neg in panels:
        vals = sub[col].to_numpy(dtype=float)
        bars = ax.barh(y_pos, vals, color=colors, height=0.65, alpha=0.9)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sub["Strategy"], fontsize=9.5)
        ax.set_title(title, fontsize=11.5)
        ax.grid(True, axis="x")

        # Highlight DCA reference line cleanly
        dca_rows = sub[sub["Strategy"].str.contains("Vanilla DCA")]
        if len(dca_rows) > 0:
            ref_val = float(dca_rows[col].iloc[0])
            ax.axvline(ref_val, color="#111827", linestyle=":", linewidth=1.3, alpha=0.8)

        span = max(abs(vals.max() - vals.min()), 1.0)
        for bar, v in zip(bars, vals):
            if is_neg:
                ax.text(v - span * 0.02, bar.get_y() + bar.get_height() / 2, fmt.format(v),
                        va="center", ha="right", fontsize=9, fontweight="bold", color="#111827")
            else:
                ax.text(v + span * 0.02, bar.get_y() + bar.get_height() / 2, fmt.format(v),
                        va="center", ha="left", fontsize=9, fontweight="bold", color="#111827")

        if is_neg:
            ax.set_xlim(min(vals.min() * 1.18, -10), 0)
        else:
            ax.set_xlim(0, vals.max() * 1.22)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_risk_return_scatter(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Figure 5: Risk-Return Efficiency Map (Max Drawdown vs. XIRR across all models)."""
    fig, ax = plt.subplots(figsize=(11.5, 6.8))

    marker_map = {"SPY": "o", "QQQ": "s", "MULTI": "D"}
    color_map = {"SPY": "#2563eb", "QQQ": "#059669", "MULTI": "#dc2626"}

    for _, row in summary_df.iterrows():
        asset = row["Asset"]
        name = row["Strategy"]
        # Skip duplicate single-asset benchmarks inside MULTI group so labels never collide
        if asset == "MULTI" and ("SPY 100%" in name or "QQQ 100%" in name):
            continue
        x = abs(float(row["Max_DD_Pct"]))
        y = float(row["XIRR_Pct"])
        is_hero = "Proposed" in name or "Monotonic" in name or "Rotator" in name
        is_dca = "Vanilla DCA" in name

        size = 190 if is_hero else (135 if is_dca else 85)
        edge = "#111827" if (is_hero or is_dca) else "white"
        lw = 1.8 if (is_hero or is_dca) else 0.8

        ax.scatter(
            x, y,
            s=size,
            c=color_map.get(asset, "#4b5563"),
            marker=marker_map.get(asset, "o"),
            edgecolors=edge,
            linewidths=lw,
            alpha=0.92,
            zorder=4 if is_hero else 3,
        )

        # Label key points cleanly with zero overlap
        if is_hero or is_dca or "HMM" in name:
            short = name.replace("0. ", "").replace("2. ", "").replace("7. ", "")
            short = short.replace("Proposed Hero: ", "★ ").replace("Proposed: ", "★ ")
            if "Rotator" in name:
                x_off, y_off, ha = -10, -14, "right"
            elif x > 50:
                x_off, y_off, ha = -12, -10, "right"
            elif is_hero:
                x_off, y_off, ha = 8, 8, "left"
            else:
                x_off, y_off, ha = 8, -13, "left"
            ax.annotate(
                f"{asset}: {short}",
                (x, y),
                textcoords="offset points",
                xytext=(x_off, y_off),
                ha=ha,
                fontsize=8.5,
                fontweight="bold" if is_hero else "normal",
                color="#111827",
            )

    ax.set_title("Risk-Return Efficiency Map: Top-Left = Higher Return & Smaller Crash (2006–2025)")
    ax.set_xlabel("Maximum Drawdown Magnitude |Max DD| (%)  ← Safer")
    ax.set_ylabel("Annualized XIRR (%)  ↑ Higher Return")
    ax.set_xlim(18, 60)
    ax.grid(True)

    # Legend for asset shapes
    for a, m in marker_map.items():
        ax.scatter([], [], s=90, c=color_map[a], marker=m, label=f"{a} Models")
    ax.legend(loc="lower right", frameon=True, facecolor="white")

    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_subperiod_heatmap(sub_df: pd.DataFrame, ticker: str, out_path: Path) -> None:
    """Figure 6: Sub-period Stress Test Heatmap (Return & Max DD across 5 Economic Eras)."""
    sub = sub_df[sub_df["Asset"] == ticker].copy()
    era_order = [
        "2008-2009 GFC",
        "2010-2019 Bull",
        "2020 COVID",
        "2022 Rate Hike",
        "2023-2025 AI Boom",
    ]
    strat_order = list(sub["Strategy"].drop_duplicates())

    piv_ret = sub.pivot(index="Strategy", columns="Era", values="TWR_Return_Pct").reindex(
        index=strat_order, columns=era_order
    )
    piv_mdd = sub.pivot(index="Strategy", columns="Era", values="Max_DD_Pct").reindex(
        index=strat_order, columns=era_order
    )

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), sharey=True)
    fig.suptitle(f"{ticker}: Stress Test Across 5 Economic Eras (2008–2025)", fontsize=13.5, fontweight="bold")

    sns.heatmap(
        piv_ret, annot=True, fmt=".1f", cmap="RdYlGn", center=0.0,
        linewidths=0.6, ax=axes[0], cbar_kws={"label": "Total Return (%)"}
    )
    axes[0].set_title("Cumulative Return (%) by Era")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("")

    sns.heatmap(
        piv_mdd, annot=True, fmt=".1f", cmap="YlOrRd_r",
        linewidths=0.6, ax=axes[1], cbar_kws={"label": "Max Drawdown (%)"}
    )
    axes[1].set_title("Maximum Drawdown (%) by Era (Lighter = Safer)")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_hmm_regimes(ticker: str, df: pd.DataFrame, stage1_df: pd.DataFrame, out_path: Path) -> None:
    """Figure 7: Clean HMM Market Regime Timeline."""
    sub_p = df.loc["2006-01-01":"2025-12-30", "Close"]
    sub_s1 = stage1_df.loc["2006-01-01":"2025-12-30"]

    fig, axes = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True, gridspec_kw={"height_ratios": [1.5, 1.0]})
    fig.suptitle(f"{ticker}: Walk-Forward Causal HMM Market Regimes (2006–2025)", fontsize=13, fontweight="bold")

    axes[0].plot(sub_p.index, sub_p, color="#111827", linewidth=1.4, label=f"{ticker} Close")
    crisis = sub_s1["hmm_state"] == 2
    trans = sub_s1["hmm_state"] == 1
    axes[0].fill_between(sub_p.index, sub_p.min(), sub_p.max(), where=crisis, color="#ef4444", alpha=0.25, label="Crisis Regime")
    axes[0].fill_between(sub_p.index, sub_p.min(), sub_p.max(), where=trans, color="#f59e0b", alpha=0.14, label="Transition Regime")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Price (Log Scale)")
    axes[0].legend(loc="upper left", frameon=True, facecolor="white")
    axes[0].grid(True)

    axes[1].fill_between(sub_s1.index, 0, sub_s1["hmm_p_crisis"] * 100.0, color="#ef4444", alpha=0.35, label="P(Crisis) %")
    axes[1].plot(sub_s1.index, sub_s1["har_vol_pred"] * 100.0, color="#2563eb", linewidth=1.3, label="HAR-RV Vol Forecast (%)")
    axes[1].set_ylabel("Prob / Ann. Vol (%)")
    axes[1].set_xlabel("Year")
    axes[1].legend(loc="upper right", frameon=True, facecolor="white")
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_shap_importance(ticker: str, explain_bundle: dict, out_path: Path) -> None:
    """Figure 8: Clean Top-12 SHAP Feature Importance Chart."""
    if not explain_bundle:
        return
    clf = explain_bundle["clf"]
    X_sample = explain_bundle["X_sample"]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        explainer = shap.TreeExplainer(clf)
        shap_vals = explainer.shap_values(X_sample)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[-1]
        elif shap_vals.ndim == 3:
            shap_vals = shap_vals[:, :, -1]

    mean_abs = np.abs(shap_vals).mean(axis=0)
    imp = pd.Series(mean_abs, index=explain_bundle["feature_names"]).sort_values(ascending=True).tail(12)

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    bars = ax.barh(imp.index, imp.values, color="#2563eb", height=0.65, alpha=0.9)
    for bar, v in zip(bars, imp.values):
        ax.text(v + imp.values.max() * 0.015, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", fontsize=9)
    ax.set_title(f"{ticker}: Top 12 Risk & Volatility Predictors (SHAP Importance)")
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_xlim(0, imp.values.max() * 1.18)
    ax.grid(True, axis="x")

    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close(fig)
