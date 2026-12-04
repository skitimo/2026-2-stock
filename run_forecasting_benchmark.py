r"""Unified Stock Forecasting Benchmark (1-Day, 5-Day, and 21-Day Ahead Horizons).

Compares 7 strictly causal forecasting models on SPY and QQQ (Train <= 2020, Test 2021-2025):
  0. Naive (Random Walk)
  1. ARIMA(1,1,1)
  2. LightGBM (Technical + Macro)
  3. XGBoost (Technical + Macro)
  4. LSTM (Technical Indicators Only)
  5. Causal EMD-TI-LSTM (Zero Look-Ahead Rolling EMD + TI)
  6. Causal EMD-TI-Macro-LSTM (Causal EMD + TI + Macro VIX/US10Y/US3M/DXY)

Evaluates TWO layers for every (Asset, Horizon):
  Layer 1: Forecasting Accuracy (RMSE, MAE, MAPE, R^2, Directional Accuracy %)
  Layer 2: Forecast-Driven DCA vs. Vanilla DCA ($1,000/mo, US3M cash yield, 10 bps fee)

Organized output folder tree:
  outputs/
    summary_all_horizons.csv
    SPY/
      horizon_1d/   -> metrics.csv, predictions.csv, 01_actual_vs_predicted.png, 02_accuracy_metrics.png, 03_forecast_vs_dca.png
      horizon_5d/   -> ...
      horizon_21d/  -> ...
    QQQ/
      horizon_1d/   -> ...
      horizon_5d/   -> ...
      horizon_21d/  -> ...

Usage:
    cd 2026-2-stock
    .\.venv\Scripts\python.exe run_forecasting_benchmark.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src.features import build_features, load_daily_data
from src.forecasting.eval_and_plot import evaluate_horizon_models
from src.forecasting.models import (
    compute_causal_emd_features,
    run_all_forecasters_for_horizon,
)

ASSETS = ("SPY", "QQQ")
HORIZONS = (1, 5, 21)
TRAIN_END = "2020-12-31"
TEST_START = "2021-01-01"
OUT_ROOT = ROOT / "outputs"


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    print("=" * 115)
    print(f"STOCK FORECASTING BENCHMARK | Assets: {ASSETS} | Horizons: {HORIZONS}d | Test: {TEST_START} to 2025-12-30")
    print("=" * 115)

    all_tables: list[pd.DataFrame] = []

    for ticker in ASSETS:
        print(f"\n>>> Loading {ticker} & extracting strictly causal rolling EMD features ...")
        df = load_daily_data(ticker)
        features = build_features(df, lag=1)
        emd_features = compute_causal_emd_features(df, emd_window=126, stride=5, max_imf=4)

        for h in HORIZONS:
            print(f"    [{ticker} | Horizon = {h}d] Training & forecasting 7 models ...")
            pred_prices, pred_logrets = run_all_forecasters_for_horizon(
                df=df,
                features=features,
                emd_features=emd_features,
                horizon=h,
                train_end=TRAIN_END,
                test_start=TEST_START,
                seed=42,
            )

            h_dir = OUT_ROOT / ticker / f"horizon_{h}d"
            m_df = evaluate_horizon_models(
                ticker=ticker,
                horizon=h,
                df=df,
                pred_prices=pred_prices,
                pred_logrets=pred_logrets,
                out_dir=h_dir,
            )
            all_tables.append(m_df)

    master = pd.concat(all_tables, ignore_index=True)
    master.to_csv(OUT_ROOT / "summary_all_horizons.csv", index=False)

    show_cols = [
        "Asset",
        "Horizon_d",
        "Model",
        "RMSE",
        "MAPE_Pct",
        "R2",
        "Dir_Acc_Pct",
        "Final_Wealth",
        "XIRR_Pct",
        "Sharpe",
        "Max_DD_Pct",
    ]
    print("\n" + "=" * 125)
    print("MASTER FORECASTING + FORECAST-DRIVEN DCA LEADERBOARD (OUT-OF-SAMPLE 2021–2025)")
    print("=" * 125)
    print(master[show_cols].to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
    print(f"\nAll organized outputs saved to: {OUT_ROOT}")


if __name__ == "__main__":
    main()
