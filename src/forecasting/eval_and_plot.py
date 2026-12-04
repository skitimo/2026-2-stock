"""Evaluation metrics & clean separated charts for Stock Forecasting + Forecast-Driven DCA."""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.backtest import BacktestResult, run_single_asset_dca
from src.evaluation import evaluate_backtest

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def compute_forecast_metrics(
    actual_price: pd.Series,
    pred_price: pd.Series,
    actual_ret: pd.Series,
    pred_ret: pd.Series,
) -> dict[str, float]:
    """Compute RMSE ($), MAE ($), MAPE (%), R^2, and Directional Accuracy (%)."""
    err = pred_price - actual_price
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    mape = float(np.mean(np.abs(err / actual_price)) * 100.0)

    ss_res = float(np.sum((actual_price - pred_price) ** 2))
    ss_tot = float(np.sum((actual_price - actual_price.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else np.nan

    # Directional Accuracy: % of days where predicted sign matches actual move sign
    actual_up = actual_ret > 0.0
    pred_up = pred_ret > 0.0
    da = float(np.mean(actual_up == pred_up) * 100.0)

    return {
        "RMSE": rmse,
        "MAE": mae,
        "MAPE_Pct": mape,
        "R2": r2,
        "Dir_Acc_Pct": da,
    }


def forecast_to_dca_weight(
    pred_logret: pd.Series,
    rf_daily: pd.Series,
    horizon: int,
) -> pd.Series:
    """Translate a forecasting model's predicted h-day return into a clean DCA weight.

    Same transparent rule for EVERY forecasting model (apples-to-apples comparison):
    - Predicts strong positive return above US3M -> 100% invested
    - Predicts mild positive return -> 75%–100% invested
    - Predicts negative return -> smoothly scales down to 25%–50% (parked in US3M)
    """
    rf_h = rf_daily.reindex(pred_logret.index).fillna(0.0) * horizon
    pred_ex = pred_logret - rf_h

    # Scale smoothly relative to typical horizon return magnitude
    scale = 0.004 * np.sqrt(horizon)
    z = pred_ex / max(scale, 1e-4)
    # Centered so neutral forecast ~0.85 equity, strong bullish = 1.0, bearish = 0.25
    w = 0.25 + 0.75 / (1.0 + np.exp(-(z + 0.8)))
    return w.clip(0.25, 1.0)


def evaluate_horizon_models(
    ticker: str,
    horizon: int,
    df: pd.DataFrame,
    pred_prices: pd.DataFrame,
    pred_logrets: pd.DataFrame,
    out_dir: Path,
    monthly_contrib: float = 1000.0,
    fee_bps: float = 10.0,
) -> pd.DataFrame:
    """Evaluate all 7 models on Forecasting Accuracy + Forecast-Driven DCA vs. Vanilla DCA,
    and save clean separated charts + CSVs into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)

    model_names = [
        c for c in pred_prices.columns if c not in ("Current_Close", "Actual_Future_Close")
    ]
    start_dt = pred_prices.index[0]
    end_dt = pred_prices.index[-1]

    # Vanilla DCA reference over exact same test window
    dca_res = run_single_asset_dca(
        df,
        pd.Series(1.0, index=df.index),
        name="Vanilla DCA",
        asset=ticker,
        mode="buy_only",
        monthly_contribution=monthly_contrib,
        fee_bps=fee_bps,
        rebalance_freq="monthly",
        start_date=start_dt,
        end_date=end_dt,
    )
    dca_m = evaluate_backtest(dca_res)

    rebal_freq = "monthly" if horizon >= 21 else ("weekly" if horizon >= 5 else "weekly")

    rows = [
        {
            "Asset": ticker,
            "Horizon_d": horizon,
            "Model": "Vanilla DCA (Benchmark)",
            "RMSE": np.nan,
            "MAE": np.nan,
            "MAPE_Pct": np.nan,
            "R2": np.nan,
            "Dir_Acc_Pct": np.nan,
            "Final_Wealth": dca_m["Final_Wealth"],
            "XIRR_Pct": dca_m["XIRR_Pct"],
            "Sharpe": dca_m["Sharpe"],
            "Max_DD_Pct": dca_m["Max_DD_Pct"],
            "Calmar": dca_m["Calmar"],
        }
    ]

    bt_results: dict[str, BacktestResult] = {"Vanilla DCA": dca_res}

    for name in model_names:
        f_metrics = compute_forecast_metrics(
            pred_prices["Actual_Future_Close"],
            pred_prices[name],
            pred_logrets["Actual_LogRet"],
            pred_logrets[name],
        )

        # Forecast-Driven DCA backtest using this model's predictions
        if name == "Naive (Random Walk)":
            # Naive predicts 0 return -> hold 100% DCA for reference
            sig = pd.Series(1.0, index=df.index)
            mode = "buy_only"
        else:
            w_test = forecast_to_dca_weight(pred_logrets[name], df["rf_daily"], horizon)
            sig = w_test.reindex(df.index).ffill().fillna(1.0)
            mode = "tactical"

        bt = run_single_asset_dca(
            df,
            sig,
            name=name,
            asset=ticker,
            mode=mode,
            monthly_contribution=monthly_contrib,
            fee_bps=fee_bps,
            rebalance_freq=rebal_freq,
            rebalance_threshold=0.08,
            start_date=start_dt,
            end_date=end_dt,
        )
        bt_results[name] = bt
        bm = evaluate_backtest(bt)

        rows.append(
            {
                "Asset": ticker,
                "Horizon_d": horizon,
                "Model": name,
                **f_metrics,
                "Final_Wealth": bm["Final_Wealth"],
                "XIRR_Pct": bm["XIRR_Pct"],
                "Sharpe": bm["Sharpe"],
                "Max_DD_Pct": bm["Max_DD_Pct"],
                "Calmar": bm["Calmar"],
            }
        )

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(out_dir / "metrics.csv", index=False)
    pred_prices.to_csv(out_dir / "predictions.csv")

    # Generate 3 clean, separated charts inside this horizon folder
    _plot_actual_vs_predicted(ticker, horizon, pred_prices, metrics_df, out_dir / "01_actual_vs_predicted.png")
    _plot_accuracy_bars(ticker, horizon, metrics_df, out_dir / "02_accuracy_metrics.png")
    _plot_forecast_vs_dca(ticker, horizon, bt_results, metrics_df, out_dir / "03_forecast_vs_dca.png")

    return metrics_df


def _plot_actual_vs_predicted(
    ticker: str,
    horizon: int,
    pred_prices: pd.DataFrame,
    metrics_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Clean 2-panel chart: Top = Full 5Y Test (2021-2025), Bottom = Zoomed 2024-2025."""
    # Pick top 4 clean representative models so lines never clutter
    show_models = [
        ("LightGBM", "#0d9488", "-"),
        ("LSTM (TI Only)", "#2563eb", "-"),
        ("Causal EMD-TI-LSTM", "#7c3aed", "-"),
        ("Causal EMD-TI-Macro-LSTM", "#dc2626", "-"),
    ]

    fig, axes = plt.subplots(2, 1, figsize=(13, 8.5))
    fig.suptitle(
        f"{ticker} ({horizon}-Day Ahead Forecast): Actual vs. Predicted Price (Out-of-Sample 2021–2025)",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: Full 2021-2025
    axes[0].plot(
        pred_prices.index,
        pred_prices["Actual_Future_Close"],
        color="#111827",
        linewidth=2.2,
        label="Actual Future Close",
    )
    for m_name, color, ls in show_models:
        if m_name in pred_prices.columns:
            mape = float(metrics_df.loc[metrics_df["Model"] == m_name, "MAPE_Pct"].iloc[0])
            axes[0].plot(
                pred_prices.index,
                pred_prices[m_name],
                color=color,
                linestyle=ls,
                linewidth=1.35,
                alpha=0.85,
                label=f"{m_name} (MAPE: {mape:.2f}%)",
            )
    axes[0].set_title("1. Full Out-of-Sample Test Period (2021–2025)", loc="left", fontsize=10.5)
    axes[0].set_ylabel("Price ($)")
    axes[0].legend(loc="upper left", frameon=True, facecolor="white", fontsize=9)
    axes[0].grid(True)

    # Panel 2: Zoomed Last 18 Months (2024-06 to 2025-12) so differences are crystal clear
    zoom = pred_prices.loc["2024-06-01":]
    axes[1].plot(
        zoom.index,
        zoom["Actual_Future_Close"],
        color="#111827",
        linewidth=2.4,
        label="Actual Future Close",
    )
    for m_name, color, ls in show_models:
        if m_name in zoom.columns:
            axes[1].plot(
                zoom.index,
                zoom[m_name],
                color=color,
                linestyle=ls,
                linewidth=1.5,
                alpha=0.88,
                label=m_name,
            )
    axes[1].set_title("2. Zoomed View (Mid-2024 to End-2025)", loc="left", fontsize=10.5)
    axes[1].set_ylabel("Price ($)")
    axes[1].set_xlabel("Forecast Origin Date")
    axes[1].grid(True)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def _plot_accuracy_bars(
    ticker: str,
    horizon: int,
    metrics_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Clean 3-panel bar dashboard: RMSE ($), MAPE (%), and Directional Accuracy (%)."""
    sub = metrics_df[metrics_df["Model"] != "Vanilla DCA (Benchmark)"].copy().iloc[::-1]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), sharey=True)
    fig.suptitle(
        f"{ticker} ({horizon}-Day Ahead): Forecasting Accuracy Comparison (Lower RMSE/MAPE & Higher DA% = Better)",
        fontsize=12.5,
        fontweight="bold",
    )

    colors = []
    for n in sub["Model"]:
        if "Naive" in n or "ARIMA" in n:
            colors.append("#6b7280")
        elif "EMD-TI-Macro" in n:
            colors.append("#dc2626")
        elif "EMD" in n:
            colors.append("#7c3aed")
        elif "LSTM" in n:
            colors.append("#2563eb")
        else:
            colors.append("#0d9488")

    y_pos = np.arange(len(sub))
    panels = [
        (axes[0], "RMSE", "RMSE ($) — Lower is Better", "${:.2f}"),
        (axes[1], "MAPE_Pct", "MAPE (%) — Lower is Better", "{:.2f}%"),
        (axes[2], "Dir_Acc_Pct", "Directional Accuracy (%) — Higher is Better", "{:.1f}%"),
    ]

    for ax, col, title, fmt in panels:
        vals = sub[col].to_numpy(dtype=float)
        bars = ax.barh(y_pos, vals, color=colors, height=0.62, alpha=0.9)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sub["Model"], fontsize=9.5)
        ax.set_title(title, fontsize=10.5)
        ax.grid(True, axis="x")

        if col == "Dir_Acc_Pct":
            ax.axvline(50.0, color="#111827", linestyle=":", linewidth=1.2)
            ax.set_xlim(0, max(vals.max() * 1.18, 70))
        else:
            ax.set_xlim(0, vals.max() * 1.22)

        span = max(vals.max(), 1.0)
        for bar, v in zip(bars, vals):
            ax.text(
                v + span * 0.02,
                bar.get_y() + bar.get_height() / 2,
                fmt.format(v),
                va="center",
                ha="left",
                fontsize=9,
                fontweight="bold",
            )

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def _plot_forecast_vs_dca(
    ticker: str,
    horizon: int,
    bt_results: dict[str, BacktestResult],
    metrics_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Clean 2-panel Forecast-Driven DCA vs. Vanilla DCA comparison (Wealth & Sharpe/MDD bars)."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.suptitle(
        f"{ticker} ({horizon}-Day Forecast): Forecast-Driven DCA vs. Vanilla DCA (2021–2025, $1,000/mo)",
        fontsize=12.5,
        fontweight="bold",
    )

    show = [
        ("Vanilla DCA", "#111827", "--", 2.3),
        ("LightGBM", "#0d9488", "-", 1.7),
        ("LSTM (TI Only)", "#2563eb", "-", 1.7),
        ("Causal EMD-TI-LSTM", "#7c3aed", "-", 1.9),
        ("Causal EMD-TI-Macro-LSTM", "#dc2626", "-", 2.3),
    ]

    for name, c, ls, lw in show:
        if name in bt_results:
            ec = bt_results[name].equity_curve
            axes[0].plot(ec.index, ec["nav"] / 1000.0, label=f"{name} (${ec['nav'].iloc[-1]/1000:.1f}K)", color=c, linestyle=ls, linewidth=lw)

    first_ec = bt_results["Vanilla DCA"].equity_curve
    axes[0].fill_between(
        first_ec.index, 0, first_ec["total_invested"] / 1000.0,
        color="#e5e7eb", alpha=0.5, label="Total Invested ($60K)"
    )
    axes[0].set_title("1. Portfolio Growth from Model Forecasts ($K)")
    axes[0].set_ylabel("Portfolio Value ($K)")
    axes[0].set_xlabel("Year")
    axes[0].legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.5)
    axes[0].grid(True)

    # Panel 2: Sharpe Ratio Bar Comparison (including Vanilla DCA)
    sub = metrics_df[metrics_df["Model"] != "Naive (Random Walk)"].copy().iloc[::-1]
    y_pos = np.arange(len(sub))
    bar_cols = [
        "#374151" if "Vanilla DCA" in m else ("#dc2626" if "EMD-TI-Macro" in m else ("#7c3aed" if "EMD" in m else "#0d9488"))
        for m in sub["Model"]
    ]
    bars = axes[1].barh(y_pos, sub["Sharpe"], color=bar_cols, height=0.62, alpha=0.9)
    dca_sh = float(metrics_df.loc[metrics_df["Model"] == "Vanilla DCA (Benchmark)", "Sharpe"].iloc[0])
    axes[1].axvline(dca_sh, color="#111827", linestyle=":", linewidth=1.3)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(sub["Model"], fontsize=9)
    axes[1].set_title("2. Sharpe Ratio (Forecast-Driven DCA vs. Vanilla DCA)")
    axes[1].set_xlim(0, max(sub["Sharpe"].max() * 1.25, 1.0))
    axes[1].grid(True, axis="x")

    for bar, v, mdd in zip(bars, sub["Sharpe"], sub["Max_DD_Pct"]):
        axes[1].text(
            v + 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.2f} (DD {mdd:.1f}%)",
            va="center",
            fontsize=8.5,
            fontweight="bold",
        )

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=220)
    plt.close(fig)
