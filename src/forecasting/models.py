"""Strictly Causal Stock Forecasting Models for Multi-Horizon Prediction (1d, 5d, 21d).

All models predict h-day forward log-return y_t = ln(Close_{t+h} / Close_t) using ONLY
information available at or before close of day t (features lagged appropriately, zero
look-ahead bias), then reconstruct the predicted future price:
    P_hat_{t+h} = Close_t * exp(y_hat_t)

Models implemented:
  0. Naive (Random Walk): P_hat_{t+h} = Close_t
  1. ARIMA(1,1,1): Classical statistical baseline on log-returns
  2. LightGBM: Gradient boosted trees on Technical + Macro features
  3. XGBoost: Gradient boosted trees on Technical + Macro features
  4. LSTM: Standalone sequence deep learning on Technical Indicators (TI)
  5. Causal EMD-TI-LSTM: Strictly causal rolling-window EMD IMFs + TI -> LSTM
  6. Causal EMD-TI-Macro-LSTM: Causal EMD + TI + Macro (VIX, US10Y, US3M, DXY) -> LSTM
"""

from __future__ import annotations

import warnings
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from PyEMD import EMD
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from torch.utils.data import DataLoader, TensorDataset

TI_COLS = [
    "ret_5d",
    "ret_21d",
    "ret_63d",
    "ret_126d",
    "dist_sma50",
    "dist_sma200",
    "drawdown_252d",
    "rsi_14",
    "rvol_21d",
    "rvol_63d",
]

MACRO_COLS = [
    "vix",
    "vix_sma63_ratio",
    "vix_zscore_252d",
    "vrp_proxy",
    "us3m",
    "yield_spread",
    "yield_spread_chg_63d",
    "us10y_chg_63d",
    "dxy_ret_21d",
    "dxy_ret_63d",
]

ALL_TABULAR_COLS = TI_COLS + MACRO_COLS


def _set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_causal_emd_features(
    df: pd.DataFrame,
    emd_window: int = 126,
    stride: int = 5,
    max_imf: int = 4,
) -> pd.DataFrame:
    """Extract strictly causal rolling-window EMD IMF features (zero look-ahead bias).

    Evaluated on a causal grid every `stride` trading days using strictly past
    log-prices `log_close[pos - emd_window : pos]` (ending at t - 1), then
    causally forward-filled onto the daily index.
    """
    log_close = np.log(df["Close"].to_numpy(dtype=float))
    n = len(df)

    emd = EMD(MAX_ITERATION=150)
    emd.FIXE_H = 5

    rows = []
    dates = []

    for pos in range(emd_window, n, stride):
        seg = log_close[pos - emd_window : pos]
        seg_norm = seg - seg[0]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                imfs = emd.emd(seg_norm, max_imf=max_imf)
            except Exception:
                imfs = np.atleast_2d(seg_norm)

        n_imfs = imfs.shape[0]
        imf_high = imfs[0]
        imf_mid = imfs[1] if n_imfs >= 3 else np.zeros_like(seg_norm)
        residue = imfs[-1] if n_imfs >= 2 else seg_norm
        tot_e = float(np.sum(seg_norm**2)) + 1e-12

        rows.append(
            {
                "emd_imf_high": float(imf_high[-1]),
                "emd_imf_high_diff5": float(imf_high[-1] - imf_high[-6]),
                "emd_imf_mid": float(imf_mid[-1]),
                "emd_imf_mid_diff10": float(imf_mid[-1] - imf_mid[-11]),
                "emd_trend_slope21": float(residue[-1] - residue[-22]),
                "emd_high_energy": float(np.sum(imf_high**2)) / tot_e,
            }
        )
        dates.append(df.index[pos])

    emd_grid = pd.DataFrame(rows, index=pd.DatetimeIndex(dates))
    return emd_grid.reindex(df.index).ffill()


def forecast_arima_logret(
    df: pd.DataFrame,
    train_end: str,
    test_index: pd.DatetimeIndex,
    horizon: int,
) -> pd.Series:
    """Strictly causal ARMA(1,1) on daily log returns (equivalent to ARIMA(1,1,1) on log price).

    Fitted strictly on data <= train_end, then filtered forward causally on test data
    to produce analytical h-step-ahead cumulative log-return forecasts at each date t.
    """
    log_ret = df["log_ret"].fillna(0.0)
    tr_ret = log_ret.loc[:train_end]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit_res = ARIMA(tr_ret, order=(1, 0, 1)).fit()
        # Extract fitted AR(1), MA(1), and constant parameters
        mu = float(fit_res.params.get("const", 0.0))
        phi = float(fit_res.params.get("ar.L1", 0.0))
        theta = float(fit_res.params.get("ma.L1", 0.0))

        # Apply fixed parameters causally across full series to get 1-step residuals
        applied = fit_res.apply(log_ret)
        eps = pd.Series(applied.resid, index=log_ret.index)

    # Analytical h-step cumulative forecast for ARMA(1,1):
    # E[r_{t+1} | F_t] = mu + phi * (r_t - mu) + theta * eps_t
    # E[r_{t+k} | F_t] = mu + phi^(k-1) * (E[r_{t+1}|F_t] - mu)  for k >= 2
    r_lag = log_ret.shift(1).fillna(mu)
    e_lag = eps.shift(1).fillna(0.0)
    one_step_dev = phi * (r_lag - mu) + theta * e_lag

    # Sum_{k=1..h} phi^(k-1)
    if abs(1.0 - phi) > 1e-6:
        geom_sum = (1.0 - phi**horizon) / (1.0 - phi)
    else:
        geom_sum = float(horizon)

    cum_pred = horizon * mu + geom_sum * one_step_dev
    return cum_pred.reindex(test_index).fillna(0.0)


def forecast_tree_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    seed: int = 42,
) -> dict[str, pd.Series]:
    """Train LightGBM and XGBoost regressors on h-day log returns."""
    preds: dict[str, pd.Series] = {}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lgbm = lgb.LGBMRegressor(
            n_estimators=150,
            learning_rate=0.03,
            max_depth=4,
            num_leaves=15,
            min_child_samples=30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=3.0,
            random_state=seed,
            verbosity=-1,
            n_jobs=4,
        )
        lgbm.fit(X_train, y_train)
        preds["LightGBM"] = pd.Series(lgbm.predict(X_test), index=X_test.index)

        xgbm = xgb.XGBRegressor(
            n_estimators=150,
            learning_rate=0.03,
            max_depth=3,
            min_child_weight=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=3.0,
            random_state=seed,
            n_jobs=4,
            verbosity=0,
        )
        xgbm.fit(X_train, y_train)
        preds["XGBoost"] = pd.Series(xgbm.predict(X_test), index=X_test.index)

    return preds


class _ReturnLSTM(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 32, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers=2, batch_first=True, dropout=dropout
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def _train_and_predict_lstm(
    X_all: pd.DataFrame,
    y_all: pd.Series,
    train_end: str,
    test_index: pd.DatetimeIndex,
    horizon: int,
    seq_len: int = 20,
    epochs: int = 25,
    batch_size: int = 128,
    seed: int = 42,
) -> pd.Series:
    """Train a PyTorch LSTM strictly on data <= train_end (purged by `horizon` days)."""
    _set_seed(seed)

    df_clean = X_all.dropna()
    idx = df_clean.index

    # Fit scaler strictly on training portion
    tr_raw = df_clean.loc[:train_end]
    scaler = StandardScaler()
    scaler.fit(tr_raw.to_numpy())
    X_scaled = scaler.transform(df_clean.to_numpy()).astype(np.float32)

    # Build sliding sequences
    n = len(df_clean)
    seqs = np.lib.stride_tricks.sliding_window_view(X_scaled, (seq_len, X_scaled.shape[1]))[:, 0]
    seq_dates = idx[seq_len - 1 :]

    # Purge last `horizon` training dates so forward target never touches test period
    tr_dates_all = seq_dates[seq_dates <= pd.Timestamp(train_end)]
    if len(tr_dates_all) <= horizon + 50:
        return pd.Series(0.0, index=test_index)

    tr_cutoff = tr_dates_all[-horizon - 1]
    tr_mask = seq_dates <= tr_cutoff
    te_mask = seq_dates.isin(test_index)

    y_tr_np = y_all.reindex(seq_dates[tr_mask]).to_numpy(dtype=np.float32)
    valid_tr = ~np.isnan(y_tr_np)

    # Standardize target for stable LSTM gradients
    y_mean = float(np.mean(y_tr_np[valid_tr]))
    y_std = float(np.std(y_tr_np[valid_tr]) + 1e-6)
    y_tr_norm = (y_tr_np[valid_tr] - y_mean) / y_std

    X_tr_t = torch.tensor(np.ascontiguousarray(seqs[tr_mask][valid_tr]), dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr_norm, dtype=torch.float32)

    loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=batch_size, shuffle=True)

    model = _ReturnLSTM(input_dim=X_all.shape[1], hidden_dim=32, dropout=0.2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    loss_fn = nn.HuberLoss(delta=1.5)

    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            opt.zero_grad()
            pred = model(bx)
            loss = loss_fn(pred, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    model.eval()
    with torch.no_grad():
        X_te_t = torch.tensor(np.ascontiguousarray(seqs[te_mask]), dtype=torch.float32)
        pred_norm = model(X_te_t).numpy()

    pred_ret = pred_norm * y_std + y_mean
    return pd.Series(pred_ret, index=seq_dates[te_mask]).reindex(test_index).fillna(0.0)


def run_all_forecasters_for_horizon(
    df: pd.DataFrame,
    features: pd.DataFrame,
    emd_features: pd.DataFrame,
    horizon: int,
    train_end: str = "2020-12-31",
    test_start: str = "2021-01-01",
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all 7 forecasting models for a given asset & horizon (1d, 5d, or 21d).

    Returns
    -------
    pred_prices : pd.DataFrame
        Columns = ['Actual_Future_Close', 'Current_Close', <7 model predicted prices>]
        indexed by forecast origin date `t` (predicting price at `t + horizon`).
    pred_logrets : pd.DataFrame
        Columns = ['Actual_LogRet', <7 model predicted log-returns>]
    """
    close = df["Close"]
    actual_future_close = close.shift(-horizon)
    actual_logret = np.log(actual_future_close / close)

    # Evaluation test dates where future actual price exists
    test_mask = (df.index >= pd.Timestamp(test_start)) & actual_future_close.notna()
    test_idx = df.index[test_mask]

    # Tabular feature matrix (strictly lagged by 1 day in `features`)
    X_tab = features[ALL_TABULAR_COLS].dropna()
    tr_tab_idx = X_tab.index[X_tab.index <= pd.Timestamp(train_end)]
    # Purge last `horizon` training dates so training target never overlaps test
    tr_tab_purged = tr_tab_idx[:-horizon]
    valid_tr = tr_tab_purged.intersection(actual_logret.dropna().index)

    X_tr = X_tab.loc[valid_tr]
    y_tr = actual_logret.loc[valid_tr]
    X_te = X_tab.reindex(test_idx).ffill()

    # 0. Naive (Random Walk: predicted log-return = 0)
    pred_rets: dict[str, pd.Series] = {
        "Naive (Random Walk)": pd.Series(0.0, index=test_idx),
    }

    # 1. ARIMA(1,1,1)
    pred_rets["ARIMA"] = forecast_arima_logret(df, train_end, test_idx, horizon)

    # 2 & 3. LightGBM & XGBoost
    tree_preds = forecast_tree_models(X_tr, y_tr, X_te, seed=seed + horizon)
    pred_rets.update(tree_preds)

    # 4. Standalone LSTM (TI only, no EMD)
    X_ti_only = features[TI_COLS]
    pred_rets["LSTM (TI Only)"] = _train_and_predict_lstm(
        X_ti_only, actual_logret, train_end, test_idx, horizon, seed=seed + 10 + horizon
    )

    # 5. Causal EMD-TI-LSTM (Literature DL — Zero Look-Ahead)
    X_emd_ti = pd.concat([emd_features, features[TI_COLS]], axis=1)
    pred_rets["Causal EMD-TI-LSTM"] = _train_and_predict_lstm(
        X_emd_ti, actual_logret, train_end, test_idx, horizon, seed=seed + 20 + horizon
    )

    # 6. Causal EMD-TI-Macro-LSTM (Upgraded DL with VIX, US10Y, US3M, DXY)
    X_emd_macro = pd.concat([emd_features, features[ALL_TABULAR_COLS]], axis=1)
    pred_rets["Causal EMD-TI-Macro-LSTM"] = _train_and_predict_lstm(
        X_emd_macro, actual_logret, train_end, test_idx, horizon, seed=seed + 30 + horizon
    )

    # Assemble DataFrames cleanly
    pred_logrets = pd.DataFrame({"Actual_LogRet": actual_logret.loc[test_idx]}, index=test_idx)
    pred_prices = pd.DataFrame(
        {
            "Current_Close": close.loc[test_idx],
            "Actual_Future_Close": actual_future_close.loc[test_idx],
        },
        index=test_idx,
    )

    cur_p = close.loc[test_idx]
    for name, r_hat in pred_rets.items():
        # Clip extreme outlier return predictions safely
        r_clean = r_hat.reindex(test_idx).fillna(0.0).clip(-0.35, 0.35)
        pred_logrets[name] = r_clean
        pred_prices[name] = cur_p * np.exp(r_clean)

    return pred_prices, pred_logrets
