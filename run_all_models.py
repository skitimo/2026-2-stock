r"""Unified One-Command Research Runner: Compare ALL Models vs. Vanilla DCA.

Runs the full 20-year Out-of-Sample Walk-Forward benchmark (2006-01-01 to 2025-12-30)
under strict cash-flow parity ($1,000/month, US3M yield on idle cash, 10 bps fee):

Single-Asset Models (SPY & QQQ separately):
  0. Vanilla DCA (Benchmark)
  1. Vol Targeting (Tier 1 Baseline)
  2. Stage1: HMM+HARVol (Walk-Forward Causal Regime + Volatility)
  3. Stage2: Quantile LGBM (Macro + Tech Volatility & Q10 Risk)
  4. Stage1+2: Regime QLGBM (HMM + Quantile LightGBM)
  5. Causal EMD-TI-LSTM (Literature DL — Zero Look-Ahead)
  6. Causal EMD-TI-Macro-LSTM (Upgraded Macro + Kelly Utility DL)
  7. Proposed: Monotonic Kelly Hybrid (Economics-Informed PyTorch Stage 3)

Multi-Asset Hero Showdown (SPY + QQQ + US3M):
  - Vanilla DCA (SPY 100%)
  - Vanilla DCA (50/50 SPY+QQQ)
  - Vanilla DCA (QQQ 100%)
  - Proposed Hero: Multi-Asset Regime Rotator (SPY + QQQ + US3M)

Usage:
    cd 2026-2-stock
    .\.venv\Scripts\python.exe run_all_models.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.backtest import BacktestResult, run_multi_asset_dca, run_single_asset_dca
from src.evaluation import (
    block_bootstrap_sharpe_pvalue,
    evaluate_backtest,
    rolling_cohort_win_rate,
)
from src.features import build_features, build_targets, load_daily_data
from src.plotting import (
    plot_clean_drawdown_comparison,
    plot_clean_wealth_comparison,
    plot_hmm_regimes,
    plot_metrics_bar_dashboard,
    plot_multi_asset_hero,
    plot_risk_return_scatter,
    plot_shap_importance,
    plot_subperiod_heatmap,
)
from src.strategies.baselines import vanilla_dca_signal, volatility_targeting_signal
from src.strategies.emd_ti_lstm import run_walkforward_emd_ti_lstm
from src.strategies.hmm_regime import run_walkforward_stage1, stage1_regime_weight_signal
from src.strategies.hybrid_allocator import (
    run_walkforward_stage3_multi_asset,
    run_walkforward_stage3_single,
)
from src.strategies.quantile_lgbm import (
    run_walkforward_quantile_lgbm,
    stage2_quantile_weight_signal,
)

OOS_START = "2006-01-01"
OOS_END = "2025-12-30"
MONTHLY_CONTRIB = 1000.0
FEE_BPS = 10.0

FIG_DIR = ROOT / "reports" / "figures"
TABLE_DIR = ROOT / "reports" / "tables"

SUBPERIODS = [
    ("2008-2009 GFC", "2008-01-01", "2009-12-31"),
    ("2010-2019 Bull", "2010-01-01", "2019-12-31"),
    ("2020 COVID", "2020-01-01", "2020-12-31"),
    ("2022 Rate Hike", "2022-01-01", "2022-12-31"),
    ("2023-2025 AI Boom", "2023-01-01", "2025-12-30"),
]


def eval_subperiod_twr(res: BacktestResult, start: str, end: str) -> tuple[float, float, float]:
    """Compute sub-period TWR total return (%), Sharpe, and Max DD (%)."""
    ec = res.equity_curve.loc[start:end]
    if len(ec) < 20:
        return np.nan, np.nan, np.nan
    ret_tot = float((ec["twr_index"].iloc[-1] / ec["twr_index"].iloc[0] - 1.0) * 100.0)
    ex = ec["twr_ret"] - ec["rf_daily"]
    sd = float(ex.std(ddof=1))
    sharpe = float((ex.mean() / sd) * np.sqrt(252.0)) if sd > 1e-12 else 0.0
    sub_idx = ec["twr_index"] / ec["twr_index"].iloc[0]
    mdd = float((sub_idx / sub_idx.cummax() - 1.0).min() * 100.0)
    return ret_tot, sharpe, mdd


def rolling_multi_win_rate(
    prices_multi: pd.DataFrame,
    rf_multi: pd.Series,
    w_hero: pd.DataFrame,
    w_bench: pd.DataFrame,
    bench_label: str,
    horizon_years: int = 5,
    step_months: int = 3,
) -> dict:
    sub = prices_multi.loc[OOS_START:OOS_END]
    months = sub.index.to_period("M").unique()

    w_wins = s_wins = m_wins = 0
    ex_xirrs, mdd_imps = [], []

    for i in range(0, len(months), step_months):
        st = months[i].to_timestamp()
        en = st + pd.DateOffset(years=horizon_years)
        if en > sub.index[-1]:
            break

        r_b = run_multi_asset_dca(
            prices_multi, rf_multi, w_bench, bench_label,
            monthly_contribution=MONTHLY_CONTRIB, fee_bps=FEE_BPS,
            rebalance_freq="monthly", start_date=st, end_date=en,
        )
        r_h = run_multi_asset_dca(
            prices_multi, rf_multi, w_hero, "Multi-Asset Rotator",
            monthly_contribution=MONTHLY_CONTRIB, fee_bps=FEE_BPS,
            rebalance_freq="monthly", start_date=st, end_date=en,
        )
        mb, mh = evaluate_backtest(r_b), evaluate_backtest(r_h)
        w_wins += int(mh["Final_Wealth"] > mb["Final_Wealth"])
        s_wins += int(mh["Sharpe"] > mb["Sharpe"])
        m_wins += int(mh["Max_DD_Pct"] > mb["Max_DD_Pct"])
        ex_xirrs.append(float(mh["XIRR_Pct"] - mb["XIRR_Pct"]))
        mdd_imps.append(float(mh["Max_DD_Pct"] - mb["Max_DD_Pct"]))

    n = len(ex_xirrs)
    return {
        "Strategy": f"Hero Rotator vs {bench_label}",
        "Asset": "MULTI",
        "Horizon_Y": horizon_years,
        "Cohorts": n,
        "Wealth_WinRate_Pct": 100.0 * w_wins / n if n else 0.0,
        "Sharpe_WinRate_Pct": 100.0 * s_wins / n if n else 0.0,
        "MDD_WinRate_Pct": 100.0 * m_wins / n if n else 0.0,
        "Median_Excess_XIRR_Pct": float(np.median(ex_xirrs)) if n else 0.0,
        "Median_MDD_Improve_Pct": float(np.median(mdd_imps)) if n else 0.0,
    }


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    # Remove old cluttered combined plots if present
    for old_f in ("all_models_SPY.png", "all_models_QQQ.png", "all_models_MULTI.png"):
        p = FIG_DIR / old_f
        if p.exists():
            p.unlink()

    print("=" * 110)
    print("RUNNING FULL 20-YEAR WALK-FORWARD RESEARCH BENCHMARK (2006-2025 | $1,000/mo | US3M | 10 bps)")
    print("=" * 110)

    cache: dict[str, dict] = {}
    all_summary: list[dict] = []
    all_rolling: list[dict] = []
    all_subperiods: list[dict] = []

    for ticker, target_vol in [("SPY", 0.16), ("QQQ", 0.20)]:
        print(f"\n>>> Processing {ticker} ...")
        df = load_daily_data(ticker)
        features = build_features(df, lag=1)
        targets = build_targets(df, horizon=21)

        print(f"    [Stage 1] Fitting Walk-Forward HMM + HAR-RV ({ticker})...")
        stage1_df = run_walkforward_stage1(features, targets, oos_start_year=2001)
        plot_hmm_regimes(ticker, df, stage1_df, FIG_DIR / f"07_hmm_regimes_{ticker}.png")

        print(f"    [Stage 2] Fitting Walk-Forward Quantile LightGBM ({ticker})...")
        s2_base_df, _ = run_walkforward_quantile_lgbm(
            features, targets, stage1_df=None, oos_start_year=2004
        )
        s2_reg_df, explain_bundle = run_walkforward_quantile_lgbm(
            features, targets, stage1_df=stage1_df, oos_start_year=2004
        )
        plot_shap_importance(ticker, explain_bundle, FIG_DIR / f"08_shap_importance_{ticker}.png")

        print(f"    [Deep Learning] Fitting Causal EMD-TI-LSTM & EMD-TI-Macro-LSTM ({ticker})...")
        emd_weights = run_walkforward_emd_ti_lstm(
            df, features, targets, stage1_df=stage1_df, oos_start_year=2006
        )

        print(f"    [Stage 3] Fitting Proposed Monotonic Kelly Hybrid ({ticker})...")
        w_stage3 = run_walkforward_stage3_single(
            df, features, stage1_df, s2_reg_df, base_vol=target_vol, oos_start_year=2006
        )

        cache[ticker] = {
            "df": df,
            "features": features,
            "stage1": stage1_df,
            "stage2": s2_reg_df,
            "w_stage3": w_stage3,
        }

        model_specs = [
            ("0. Vanilla DCA", vanilla_dca_signal(df.index), "buy_only"),
            ("1. Vol Targeting", volatility_targeting_signal(features, target_vol=target_vol), "tactical"),
            ("2. Stage1: HMM+HARVol", stage1_regime_weight_signal(stage1_df, features, target_vol=target_vol + 0.06), "tactical"),
            ("3. Stage2: Quantile LGBM", stage2_quantile_weight_signal(s2_base_df, target_vol=target_vol + 0.04), "tactical"),
            ("4. Stage1+2: Regime QLGBM", stage2_quantile_weight_signal(s2_reg_df, target_vol=target_vol + 0.04), "tactical"),
            ("5. Causal EMD-TI-LSTM", emd_weights["emd_ti_lstm"], "tactical"),
            ("6. Causal EMD-TI-Macro-LSTM", emd_weights["emd_ti_macro_lstm"], "tactical"),
            ("7. Proposed: Monotonic Hybrid", w_stage3, "tactical"),
        ]

        results: dict[str, BacktestResult] = {}
        for name, sig, mode in model_specs:
            res = run_single_asset_dca(
                df,
                sig,
                name=name,
                asset=ticker,
                mode=mode,
                monthly_contribution=MONTHLY_CONTRIB,
                fee_bps=FEE_BPS,
                rebalance_freq="monthly",
                rebalance_threshold=0.05,
                start_date=OOS_START,
                end_date=OOS_END,
            )
            results[name] = res
            m = evaluate_backtest(res)
            if name != "0. Vanilla DCA":
                boot = block_bootstrap_sharpe_pvalue(res, results["0. Vanilla DCA"], n_boot=1000)
                m["Sharpe_Diff_vs_DCA"] = boot["obs_sharpe_diff"]
                m["Boot_p_val"] = boot["p_value_one_sided"]
            else:
                m["Sharpe_Diff_vs_DCA"] = 0.0
                m["Boot_p_val"] = 1.0
            all_summary.append(m)

            for era_name, st, en in SUBPERIODS:
                r_tot, sh, mdd = eval_subperiod_twr(res, st, en)
                all_subperiods.append(
                    {
                        "Asset": ticker,
                        "Era": era_name,
                        "Strategy": name,
                        "TWR_Return_Pct": r_tot,
                        "Sharpe": sh,
                        "Max_DD_Pct": mdd,
                    }
                )

            if name != "0. Vanilla DCA":
                for horizon_y in (5, 10):
                    rc = rolling_cohort_win_rate(
                        df,
                        sig,
                        strategy_name=name,
                        asset=ticker,
                        mode=mode,
                        horizon_years=horizon_y,
                        start_date=OOS_START,
                        end_date=OOS_END,
                        fee_bps=FEE_BPS,
                        rebalance_freq="monthly",
                        rebalance_threshold=0.05,
                        step_months=3,
                    )
                    all_rolling.append(rc)

        # Separated, ultra-clean charts for each asset
        key_4 = {
            "Vanilla DCA (Benchmark)": results["0. Vanilla DCA"],
            "Causal EMD-TI-LSTM": results["5. Causal EMD-TI-LSTM"],
            "Stage 1: HMM + HAR-RV": results["2. Stage1: HMM+HARVol"],
            "Proposed: Monotonic Hybrid": results["7. Proposed: Monotonic Hybrid"],
        }
        plot_clean_wealth_comparison(ticker, key_4, FIG_DIR / f"01_wealth_{ticker}.png")
        plot_clean_drawdown_comparison(
            ticker,
            results["0. Vanilla DCA"],
            results["2. Stage1: HMM+HARVol"],
            results["7. Proposed: Monotonic Hybrid"],
            FIG_DIR / f"02_drawdown_{ticker}.png",
        )

    # --- Multi-Asset Hero Rotation Showdown (SPY + QQQ + US3M) ---
    print("\n>>> Processing Proposed Hero Multi-Asset Regime Rotator (SPY + QQQ + US3M) ...")
    df_spy = cache["SPY"]["df"]
    df_qqq = cache["QQQ"]["df"]
    common = df_spy.index.intersection(df_qqq.index)
    prices_multi = pd.DataFrame(
        {"SPY": df_spy.loc[common, "Close"], "QQQ": df_qqq.loc[common, "Close"]}
    )
    rf_multi = df_spy.loc[common, "rf_daily"]

    w_multi_hero = run_walkforward_stage3_multi_asset(
        df_spy,
        df_qqq,
        cache["SPY"]["features"],
        cache["QQQ"]["features"],
        cache["SPY"]["stage1"],
        cache["QQQ"]["stage1"],
        cache["SPY"]["stage2"],
        cache["QQQ"]["stage2"],
        cache["SPY"]["w_stage3"],
        cache["QQQ"]["w_stage3"],
        oos_start_year=2006,
    )

    w_dca_spy = pd.DataFrame({"SPY": 1.0, "QQQ": 0.0}, index=common)
    w_dca_5050 = pd.DataFrame({"SPY": 0.5, "QQQ": 0.5}, index=common)
    w_dca_qqq = pd.DataFrame({"SPY": 0.0, "QQQ": 1.0}, index=common)

    multi_specs = [
        ("Vanilla DCA (SPY 100%)", w_dca_spy),
        ("Vanilla DCA (50/50 SPY+QQQ)", w_dca_5050),
        ("Vanilla DCA (QQQ 100%)", w_dca_qqq),
        ("Proposed Hero: Multi-Asset Regime Rotator", w_multi_hero),
    ]

    multi_results: dict[str, BacktestResult] = {}
    for name, w_df in multi_specs:
        res = run_multi_asset_dca(
            prices_multi,
            rf_multi,
            w_df,
            name=name,
            monthly_contribution=MONTHLY_CONTRIB,
            fee_bps=FEE_BPS,
            rebalance_freq="monthly",
            rebalance_threshold=0.05,
            start_date=OOS_START,
            end_date=OOS_END,
        )
        multi_results[name] = res
        m = evaluate_backtest(res)
        m["Asset"] = "MULTI"
        if "Proposed Hero" in name:
            boot = block_bootstrap_sharpe_pvalue(
                res, multi_results["Vanilla DCA (50/50 SPY+QQQ)"], n_boot=1000
            )
            m["Sharpe_Diff_vs_DCA"] = boot["obs_sharpe_diff"]
            m["Boot_p_val"] = boot["p_value_one_sided"]
        else:
            m["Sharpe_Diff_vs_DCA"] = 0.0
            m["Boot_p_val"] = 1.0
        all_summary.append(m)

    # Multi-asset rolling win-rates vs SPY DCA and 50/50 DCA
    for bench_label, wb in [("DCA SPY", w_dca_spy), ("DCA 50/50", w_dca_5050), ("DCA QQQ", w_dca_qqq)]:
        for hy in (5, 10):
            all_rolling.append(
                rolling_multi_win_rate(
                    prices_multi, rf_multi, w_multi_hero, wb, bench_label, horizon_years=hy
                )
            )

    summary_df = pd.DataFrame(all_summary)
    rolling_df = pd.DataFrame(all_rolling)
    sub_df = pd.DataFrame(all_subperiods)

    # Clean separated visual dashboards
    plot_multi_asset_hero(multi_results, w_multi_hero, FIG_DIR / "03_multi_asset_hero.png")
    for a in ("SPY", "QQQ", "MULTI"):
        plot_metrics_bar_dashboard(a, summary_df, FIG_DIR / f"04_metrics_dashboard_{a}.png")
    plot_risk_return_scatter(summary_df, FIG_DIR / "05_risk_return_scatter.png")
    for t in ("SPY", "QQQ"):
        plot_subperiod_heatmap(sub_df, t, FIG_DIR / f"06_subperiod_heatmap_{t}.png")

    summary_df.to_csv(TABLE_DIR / "all_models_summary.csv", index=False)
    rolling_df.to_csv(TABLE_DIR / "all_models_rolling_winrates.csv", index=False)
    sub_df.to_csv(TABLE_DIR / "all_models_subperiods.csv", index=False)

    cols = [
        "Asset",
        "Strategy",
        "Final_Wealth",
        "XIRR_Pct",
        "TWR_CAGR_Pct",
        "Sharpe",
        "Sortino",
        "Max_DD_Pct",
        "Calmar",
        "Avg_Equity_W_Pct",
        "Boot_p_val",
        "Total_Fees",
    ]
    print("\n" + "=" * 124)
    print(f"ALL MODELS LEADERBOARD ({OOS_START} to {OOS_END} | $1,000/mo | US3M Cash Yield | 10 bps Fee)")
    print("=" * 124)
    print(summary_df[cols].to_string(index=False, float_format=lambda x: f"{x:,.2f}"))

    print("\n" + "=" * 124)
    print("HIGHLIGHT ROLLING COHORT WIN-RATES VS. VANILLA DCA (5Y & 10Y)")
    print("=" * 124)
    hl = rolling_df[
        rolling_df["Strategy"].str.contains("Vol Targeting|HMM|Monotonic|Hero Rotator|EMD-TI-Macro")
    ]
    print(hl.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))

    print("\nSaved clean separated figures to:", FIG_DIR)
    print("Saved tables to:", TABLE_DIR)


if __name__ == "__main__":
    main()
