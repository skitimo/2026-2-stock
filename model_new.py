# %% 0. ภาพรวม + ตั้งค่า
"""
ทดสอบโมเดล regression หลายตระกูลใน walk-forward เดียวกัน เทียบกับเส้นฐานราคาปิดล่าสุด
(ค่าเริ่มต้นของไฟล์นี้ = โหมด ret อย่างเดียว: ไม่ใช้ vol / VIX / พันธบัตร / ดอลลาร์ / volume / days_left)
------------------------------------------------------------
ตระกูลโมเดล (ตัวที่ไลบรารีไม่ครบจะถูกข้ามพร้อมข้อความบอก ไม่ทำให้ทั้งสคริปต์ล้ม):
  เส้นฐาน        ราคาปิดล่าสุด ณ วันตัดสินใจ
  เชิงเส้น       linear_mid10, linear_all21
  ต้นไม้/ensemble random_forest, extra_trees, hist_gb (sklearn), xgboost
  โครงข่ายตื้น    mlp (sklearn)
  ไฮบริด         garch_linear, garch_hist_gb (ใส่ความผันผวนจาก GJR-GARCH เป็นตัวแปร),
                 hmm_hist_gb (ใส่ความน่าจะเป็นของ regime จาก HMM เป็นตัวแปร)
  deep learning  rnn, lstm, gru, cnn1d, transformer (PyTorch, อ่านข้อมูลย้อนหลัง 60 วันเป็นลำดับ)
  ensemble       ensemble_mean (เฉลี่ยราคาปิดที่ทำนายจากทุกโมเดล)
  วิธี A ทำนายราคาปิดอีก 21 วันทำการ; วิธี B ทำนายราคาปิดวันทำการสุดท้ายของเดือน
  แบบเรียบง่าย    linear_ret, hist_gb_ret, และ *_ret (deep ที่ใช้ ret_1 ตัวเดียว ลำดับ 60 วัน)
  ตรวจความถูกต้อง SANITY_leak (ใส่ราคาเป้าหมายเป็นตัวแปรโดยตั้งใจ)

กฎกันโกง: ตัวแปรใช้ข้อมูลถึงวัน t เท่านั้น / แบ่งตามเวลา / purge h แถวท้ายชุดเทรน /
scaler, GARCH, HMM, โมเดล เรียนจากชุดเทรนเท่านั้น / เลือกพารามิเตอร์ด้วย validation
ตามเวลาในชุด train แล้ว refit ก่อนทดสอบ / early stopping ใช้ validation ภายในชุด train

หมายเหตุสำคัญเรื่อง "ทดสอบหลายโมเดล": ยิ่งลองเยอะ ยิ่งมีโอกาสที่บางตัวดูดีเพราะโชค
จึงรายงาน p-value ที่ปรับด้วย Bonferroni (คอลัมน์ p_bonf) ใช้ตัวนี้ตัดสิน ไม่ใช่ p ดิบ
"""
import os
# กัน OpenMP หลายตัวชนกัน (torch / sklearn / xgboost ต่างมี OpenMP ของตัวเอง ทำให้ Python ล่มแบบ segmentation fault บน Mac)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import time
import traceback
import warnings
from pathlib import Path

import matplotlib

SAVE_FIGS = True  # True: บันทึกกราฟเป็นไฟล์ PNG / False: เปิดหน้าต่างกราฟ
if SAVE_FIGS:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import logsumexp
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ไลบรารีเสริม (ไม่มีก็ข้ามโมเดลที่เกี่ยวข้อง)
# ---- สวิตช์ (ตั้งผ่าน environment variable ได้ ไม่ต้องแก้ไฟล์) ----
#   USE_XGB=1        เปิด xgboost (ค่าเริ่มต้นปิด เพราะบนเครื่องนี้ทำให้ Python ล่มเมื่อรวมกับ torch)
#   USE_TORCH=0      ไม่โหลด torch (ใช้ตอนรัน xgboost แยก กัน OpenMP ชนกัน)
#   ONLY_MODELS=a,b  รันเฉพาะโมเดลที่ระบุ (เส้นฐานและ SANITY รันเสมอ)
#   OUT_DIR=ชื่อโฟลเดอร์   โฟลเดอร์ผลลัพธ์ (กันเขียนทับผลรอบอื่น)
#   N_OTHER_MODELS=n จำนวนโมเดลที่ทดสอบไปแล้วในการรันอื่น เพื่อให้ Bonferroni นับรวมทุกโมเดล
USE_XGB = os.environ.get("USE_XGB", "0") == "1"
USE_TORCH = os.environ.get("USE_TORCH", "1") == "1"
ONLY_MODELS = [m for m in os.environ.get("ONLY_MODELS", "").split(",") if m] or None
OUT_DIR = os.environ.get("OUT_DIR", "figures_zoo_ret" if os.environ.get("FEATURE_SET", "ret") == "ret" else "figures_zoo")
N_OTHER_MODELS = int(os.environ.get("N_OTHER_MODELS", "0"))
#   FEATURE_SET=ret  ใช้ผลตอบแทนย้อนหลัง (ret_1,5,21,63,126) อย่างเดียว ไม่ใช้ vol/VIX/พันธบัตร/ดอลลาร์/volume
#                    (ปิดโมเดลที่ต้องใช้ตัวแปรอื่นโดยอัตโนมัติ: linear_all21, garch_*, hmm_*)
#   NO_CAL=1         ไม่ใส่ตัวแปร days_left (ปฏิทิน) ให้วิธี B  ใช้คู่กับ FEATURE_SET=ret เพื่อให้เป็น ret ล้วนจริงๆ
FEATURE_SET = os.environ.get("FEATURE_SET", "ret")      # "ret" = ผลตอบแทนอย่างเดียว (ค่าเริ่มต้น) | "mid10" = ชุดตัวแปรเต็ม
NO_CAL = os.environ.get("NO_CAL", "1") == "1"            # 1 = ไม่ใส่ days_left (ret ล้วน)
HAS_XGB = False
if USE_XGB:      # นำเข้า xgboost ก่อน torch เพื่อลดโอกาส OpenMP ชนกัน
    try:
        from xgboost import XGBRegressor
        HAS_XGB = True
    except Exception:
        HAS_XGB = False
HAS_TORCH = False
if USE_TORCH:
    try:
        import torch
        import torch.nn as nn
        HAS_TORCH = True
    except Exception:
        HAS_TORCH = False
try:
    from arch import arch_model
    HAS_ARCH = True
except Exception:
    HAS_ARCH = False

warnings.filterwarnings("ignore")
pd.set_option("display.width", 230)
pd.set_option("display.max_columns", None)

# ---- ค่าที่ปรับได้ ----
TICKER = "SPY"
START = "1996-01-01"
END = "2026-11-30"   # yfinance ไม่รวมวันที่ end -> ได้ข้อมูลถึง 2026-11-30
H_A = 21
# วิธี B ใช้ราคาปิดวันทำการสุดท้ายของเดือนเป็นเป้าหมาย
H_B = 23     # จำนวนวันทำการสูงสุดที่เหลือในเดือน ใช้เป็นช่วง purge
MIN_TRAIN_YEARS = 8
TEST_FROM_YEAR = None      # เช่น 2012 เพื่อรันเร็วขึ้น (ทดสอบแค่ 2012-2026) None = ใช้ทุกปีตั้งแต่ 2004
VAL_YEARS = 3              # ปีสุดท้ายของชุดเทรนที่ใช้เป็น validation (เลือก alpha / early stopping)
ALPHA_GRID = [0.001, 0.01, 0.1, 1.0]
RF_PARAM_GRID = [
    {"n_estimators": 200, "max_depth": 3, "min_samples_leaf": 100, "max_features": 0.5},
    {"n_estimators": 300, "max_depth": 5, "min_samples_leaf": 50, "max_features": 0.7},
]
ET_PARAM_GRID = [
    {"n_estimators": 200, "max_depth": 3, "min_samples_leaf": 100, "max_features": 0.5},
    {"n_estimators": 300, "max_depth": 5, "min_samples_leaf": 50, "max_features": 0.7},
]
HGB_PARAM_GRID = [
    {"max_depth": 2, "learning_rate": 0.03, "max_iter": 100, "l2_regularization": 10.0,
     "min_samples_leaf": 100},
    {"max_depth": 3, "learning_rate": 0.05, "max_iter": 150, "l2_regularization": 5.0,
     "min_samples_leaf": 50},
]
XGB_PARAM_GRID = [
    {"n_estimators": 150, "learning_rate": 0.03, "max_depth": 2, "subsample": 0.7,
     "colsample_bytree": 0.7, "min_child_weight": 50, "reg_lambda": 10.0},
    {"n_estimators": 250, "learning_rate": 0.05, "max_depth": 3, "subsample": 0.8,
     "colsample_bytree": 0.8, "min_child_weight": 20, "reg_lambda": 10.0},
]
MLP_PARAM_GRID = [
    {"hidden_layer_sizes": (16,), "alpha": 1.0, "max_iter": 300},
    {"hidden_layer_sizes": (32,), "alpha": 0.1, "max_iter": 400},
]
SEED = 42
N_BOOT = 1000

# deep learning
SEQ_LEN = 60               # ให้โมเดลมองย้อนหลัง 60 วันทำการ
HIDDEN = 16
DROPOUT = 0.3
DEEP_EPOCHS = 25
PATIENCE = 5
BATCH = 128
LR = 1e-3
DEEP_REFIT_EVERY = 2       # deep เทรนใหม่ทุก 2 ปี (ประหยัดเวลา) ส่วนโมเดลอื่นเทรนใหม่ทุกปี
SEQ_PARAM_GRID = [
    {"hidden": HIDDEN, "dropout": DROPOUT, "lr": LR},
    {"hidden": HIDDEN * 2, "dropout": DROPOUT, "lr": LR / 2},
]

MID10 = ["sma200_gap", "ret_21", "ret_5", "vol_21", "vol_ratio", "vix_z", "vix_chg_5",
         "y10_chg_21", "slope_10y_3m", "dxy_ret_63"]

OUT = Path(OUT_DIR)
OUT.mkdir(exist_ok=True)
_n = 0


def show():
    global _n
    if SAVE_FIGS:
        _n += 1
        f = OUT / f"zoo_{_n:02d}.png"
        plt.savefig(f, dpi=130, bbox_inches="tight")
        plt.close("all")
        print(f"[saved] {f.resolve()}", flush=True)
    else:
        plt.show()


# %% 1. ข้อมูล + ตัวแปร X + คำตอบ y (เหมือนสคริปต์ก่อนหน้า)
def flat(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


spy = flat(yf.download(TICKER, start=START, end=END, auto_adjust=True, progress=False))[["Open", "Close", "Volume"]].dropna()
idx = spy.index
c = spy["Close"]


def aligned(ticker):
    d = flat(yf.download(ticker, start=START, end=END, progress=False, auto_adjust=False))
    if d.empty or "Close" not in d.columns:
        print(f"WARNING: โหลด {ticker} ไม่ได้ ข้ามตัวแปรกลุ่มนี้")
        return None
    return d["Close"].reindex(idx).ffill(limit=5)


vix, y10, y3m, dxy = aligned("^VIX"), aligned("^TNX"), aligned("^IRX"), aligned("DX-Y.NYB")
y10 = None if y10 is None else y10.where(y10 <= 20, y10 / 10)
y3m = None if y3m is None else y3m.where(y3m <= 20, y3m / 10)

lr = np.log(c).diff()
F = pd.DataFrame(index=idx)
for k in (1, 5, 21, 63, 126):
    F[f"ret_{k}"] = np.log(c).diff(k)
F["vol_21"] = lr.rolling(21).std() * np.sqrt(252)
F["vol_63"] = lr.rolling(63).std() * np.sqrt(252)
F["vol_ratio"] = F["vol_21"] / (lr.rolling(126).std() * np.sqrt(252))
F["dd_252"] = c / c.rolling(252).max() - 1
F["sma50_gap"] = np.log(c / c.rolling(50).mean())
F["sma200_gap"] = np.log(c / c.rolling(200).mean())
d_ = c.diff()
up = d_.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
dn = (-d_.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
F["rsi_14"] = 100 - 100 / (1 + up / dn)
lv = np.log(spy["Volume"].replace(0, np.nan))
F["volume_z"] = (lv - lv.rolling(63).mean()) / lv.rolling(63).std()
if vix is not None:
    lvix = np.log(vix)
    F["vix_log"], F["vix_chg_5"] = lvix, lvix.diff(5)
    F["vix_z"] = (lvix - lvix.rolling(252).mean()) / lvix.rolling(252).std()
if y10 is not None:
    F["y10"], F["y10_chg_21"] = y10, y10.diff(21)
    if y3m is not None:
        F["slope_10y_3m"] = y10 - y3m
if dxy is not None:
    F["dxy_ret_21"], F["dxy_ret_63"] = np.log(dxy).diff(21), np.log(dxy).diff(63)
ALL21 = list(F.columns)
MID10 = [x for x in MID10 if x in F.columns]
if FEATURE_SET == "ret":
    MID10 = [x for x in ["ret_1", "ret_5", "ret_21", "ret_63", "ret_126"] if x in F.columns]
def month_end_close_targets(close_s):
    """ราคาปิดวันสุดท้ายของเดือนจากแต่ละวันตัดสินใจ; ไม่ใช้เดือนล่าสุดที่ยังไม่จบ"""
    n = len(close_s)
    months = close_s.index.to_period("M")
    last_pos = pd.Series(np.arange(n), index=close_s.index).groupby(months).transform("max").to_numpy()
    incomplete_last = close_s.index[-1] < close_s.index[-1] + pd.offsets.BMonthEnd(0)
    targets = np.full(n, np.nan)
    days_left = np.full(n, np.nan)
    values = close_s.to_numpy(float)
    for i, last in enumerate(last_pos):
        days_left[i] = last - i
        if last > i and not (incomplete_last and months[i] == months[-1]):
            targets[i] = values[last]
    return pd.Series(targets, index=close_s.index), pd.Series(days_left, index=close_s.index)


y_A = c.shift(-H_A)
y_B, dleft = month_end_close_targets(c)
D = F.copy()
D["y_A"], D["y_B"] = y_A, y_B
D["days_left"] = dleft              # จำนวนวันทำการถึงวันสุดท้ายของเดือน
D["lr100"] = 100 * lr
D = D.dropna(subset=ALL21 + ["lr100"])
test_years = [y for y in sorted(set(D.index.year)) if (D.index.year < y).sum() >= MIN_TRAIN_YEARS * 252]
if TEST_FROM_YEAR:
    test_years = [y for y in test_years if y >= TEST_FROM_YEAR]

N = len(D)
X_mid = D[MID10].to_numpy(float)
RET4 = [x for x in ["ret_1", "ret_5", "ret_21", "ret_63"] if x in D.columns]
X_ret4 = D[RET4].to_numpy(float)              # ผลตอบแทนย้อนหลังหลายช่วง (ตัวแปรกลุ่ม ret อย่างเดียว)
X_ret1 = D[["ret_1"]].to_numpy(float)         # ผลตอบแทนรายวันตัวเดียว (ให้ลำดับ 60 วันอ่านเอง)
X_all = D[ALL21].to_numpy(float)
YV = {"y_A": D["y_A"].to_numpy(), "y_B": D["y_B"].to_numpy()}
DL = D["days_left"].to_numpy(float)


def cal(X, ycol):
    """วิธี B เพิ่มตัวแปรจำนวนวันทำการที่เหลือในเดือน"""
    if ycol == "y_B" and not NO_CAL:
        return np.column_stack([X, DL])
    return X
last_day = D.index.to_series().groupby(D.index.to_period("M")).transform("max")
is_month_end = (last_day == D.index.to_series()).to_numpy()
print(f"{TICKER}: {D.index[0]:%Y-%m-%d} -> {D.index[-1]:%Y-%m-%d}, {N} rows, test years {test_years[0]}-{test_years[-1]}")
print(f"ไลบรารี: torch={HAS_TORCH}  xgboost={HAS_XGB}  arch={HAS_ARCH}  | FEATURE_SET={FEATURE_SET} NO_CAL={NO_CAL} ONLY_MODELS={ONLY_MODELS} OUT_DIR={OUT_DIR}")


# %% 2. ตัวแปรเสริมแบบไม่รั่วอนาคต: GARCH และ HMM (เรียนพารามิเตอร์จากข้อมูลก่อนวันเริ่มทดสอบเท่านั้น)
_cache = {}


def garch_feats(ts):
    """ts = ตำแหน่งแถวแรกของช่วงทดสอบ ฟิต GJR-GARCH(1,1) ด้วยผลตอบแทนก่อน ts แล้ว 'ตรึงพารามิเตอร์'
    ไล่คำนวณความผันผวนที่คาดล่วงหน้า 1 วันต่อไปทั้งชุด (คำนวณย้อนไปข้างหน้าแบบ causal)"""
    key = ("garch", ts)
    if key in _cache:
        return _cache[key]
    r = D["lr100"].to_numpy()
    res = arch_model(r[:ts], mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="t", rescale=False).fit(
        disp="off", show_warning=False)
    full = arch_model(r, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="t", rescale=False).fix(res.params)
    try:                                           # ความแปรปรวนที่คาดสำหรับวันถัดไป โดยรู้ข้อมูลถึงวัน t
        v = np.asarray(full.forecast(horizon=1, start=0, reindex=False).variance["h.1"], float)
        if len(v) != N:
            raise ValueError("length mismatch")
    except Exception:                              # สำรอง: ความผันผวนตามเงื่อนไขของวัน t (ใช้ข้อมูลถึง t-1, ล้าหลังหนึ่งวัน)
        v = np.asarray(full.conditional_volatility, float) ** 2
    g1 = np.log(np.sqrt(v) * np.sqrt(252) / 100)
    g2 = g1 - np.log(D["vol_21"].to_numpy())
    out = np.nan_to_num(np.column_stack([g1, g2]))
    _cache[key] = out
    return out


def filtered_probs(obs, means, variances, startprob, transmat):
    """ความน่าจะเป็นของแต่ละ regime ณ วัน t โดยใช้ข้อมูล 'ถึงวัน t เท่านั้น' (forward algorithm)
    (ไม่ใช้ posterior แบบ smoothed ซึ่งแอบเห็นอนาคต)  obs: (T,F), means/variances: (K,F)"""
    T, K = len(obs), len(means)
    logB = np.empty((T, K))
    for k in range(K):
        logB[:, k] = -0.5 * (np.log(2 * np.pi * variances[k]) + (obs - means[k]) ** 2 / variances[k]).sum(axis=1)
    logA = np.log(transmat + 1e-300)
    alpha = np.empty((T, K))
    a = np.log(startprob + 1e-300) + logB[0]
    alpha[0] = a - logsumexp(a)
    for t in range(1, T):
        a = logsumexp(alpha[t - 1][:, None] + logA, axis=0) + logB[t]
        alpha[t] = a - logsumexp(a)
    return np.exp(alpha)


def hmm_feats(ts):
    """HMM 2 regime บน (ผลตอบแทนรายวัน, log ความผันผวน 21 วัน) ฟิตด้วยข้อมูลก่อน ts เท่านั้น
    ส่งคืนความน่าจะเป็นที่อยู่ใน regime 'ผันผวนสูง' (ใช้ข้อมูลถึงวัน t เท่านั้น)"""
    key = ("hmm", ts)
    if key in _cache:
        return _cache[key]
    from hmmlearn.hmm import GaussianHMM
    obs = np.column_stack([D["lr100"].to_numpy(), np.log(D["vol_21"].to_numpy())])
    mu, sd = obs[:ts].mean(axis=0), obs[:ts].std(axis=0)
    obs = (obs - mu) / sd
    m = GaussianHMM(n_components=2, covariance_type="diag", n_iter=200, random_state=SEED).fit(obs[:ts])
    cov = np.asarray(m.covars_)
    var = np.array([np.diag(x) if x.ndim == 2 else x for x in cov])      # (K,F) ไม่ว่าเวอร์ชันไหน
    pr = filtered_probs(obs, m.means_, var, m.startprob_, m.transmat_)
    hi_state = int(np.argmax(var[:, 0]))                                  # regime ที่ผลตอบแทนแกว่งกว่า
    out = pr[:, [hi_state]]
    _cache[key] = out
    return out


try:
    import hmmlearn  # noqa: F401
    HAS_HMM = True
except Exception:
    HAS_HMM = False
print(f"hmmlearn={HAS_HMM}")


# %% 3. ฟังก์ชันฝึกโมเดล regression แต่ละตระกูล
def scale_target(model):
    return TransformedTargetRegressor(regressor=model, transformer=StandardScaler())


def make_linear(alpha):
    return make_pipeline(StandardScaler(), scale_target(Ridge(alpha=alpha)))


TUNING_LOG = []


def select_params(make, param_grid, Xtr, ytr, h):
    """เลือกพารามิเตอร์จาก MSE ของ validation ตามเวลา โดยเว้นช่วง purge h."""
    nval = VAL_YEARS * 252
    train_end = len(ytr) - nval - h
    if train_end <= 0:
        raise ValueError(f"Training set too short for {VAL_YEARS}-year validation and purge of {h} rows")
    Xi, yi = Xtr[:train_end], ytr[:train_end]
    Xv, yv = Xtr[-nval:], ytr[-nval:]
    best_params, best_mse = None, np.inf
    for params in param_grid:
        model = make(params).fit(Xi, yi)
        mse = mean_squared_error(yv, model.predict(Xv))
        if mse < best_mse:
            best_params, best_mse = params, mse
    return best_params, best_mse


def record_tuning(model, target, test_start, params, validation_mse):
    TUNING_LOG.append({
        "model": model,
        "target": target,
        "test_start": D.index[test_start].date().isoformat(),
        "validation_mse": float(validation_mse),
        "parameters": repr(params),
    })


def select_alpha(Xtr, ytr, h):
    """เลือก alpha ด้วย validation ตามเวลาและ MSE."""
    params, mse = select_params(
        lambda candidate: make_linear(candidate["alpha"]),
        [{"alpha": alpha} for alpha in ALPHA_GRID],
        Xtr,
        ytr,
        h,
    )
    return params["alpha"], mse


def linear_fn(X, model_name):
    def fn(tr, te, ycol, h, ts):
        y = YV[ycol]
        Xc = cal(X, ycol)
        alpha, validation_mse = select_alpha(Xc[tr], y[tr], h)
        record_tuning(model_name, ycol, ts, {"alpha": alpha}, validation_mse)
        return make_linear(alpha).fit(Xc[tr], y[tr]).predict(Xc[te])
    return fn


def sk_fn(make, extras=(), X0=None, param_grid=None, model_name=None):
    """Tune model ด้วย validation ภายใน train แล้ว refit ด้วย train ทั้งชุด."""
    base_X = X_mid if X0 is None else X0

    def fn(tr, te, ycol, h, ts):
        bx = cal(base_X, ycol)
        X = np.column_stack([bx] + [e(ts) for e in extras]) if extras else bx
        y = YV[ycol]
        if param_grid:
            params, validation_mse = select_params(make, param_grid, X[tr], y[tr], h)
            record_tuning(model_name or make.__name__, ycol, ts, params, validation_mse)
        else:
            params = {}
        return make(params).fit(X[tr], y[tr]).predict(X[te])
    return fn


def make_rf(params=None):
    config = {"n_estimators": 300, "max_depth": 3, "min_samples_leaf": 100, "max_features": 0.5,
              "n_jobs": -1, "random_state": SEED}
    config.update(params or {})
    return scale_target(RandomForestRegressor(**config))


def make_et(params=None):
    config = {"n_estimators": 300, "max_depth": 3, "min_samples_leaf": 100, "max_features": 0.5,
              "n_jobs": -1, "random_state": SEED}
    config.update(params or {})
    return scale_target(ExtraTreesRegressor(**config))


def make_hgb(params=None):
    config = {"max_depth": 3, "learning_rate": 0.03, "max_iter": 150, "l2_regularization": 10.0,
              "min_samples_leaf": 100, "random_state": SEED}
    config.update(params or {})
    return scale_target(HistGradientBoostingRegressor(**config))


def make_xgb(params=None):
    config = {"n_estimators": 200, "learning_rate": 0.03, "max_depth": 2, "subsample": 0.7,
              "colsample_bytree": 0.7, "min_child_weight": 50, "reg_lambda": 10.0, "n_jobs": 1,
              "objective": "reg:squarederror", "random_state": SEED}
    config.update(params or {})
    return scale_target(XGBRegressor(**config))


def make_mlp(params=None):
    config = {"hidden_layer_sizes": (16,), "alpha": 1.0, "max_iter": 300, "random_state": SEED}
    config.update(params or {})
    return scale_target(make_pipeline(StandardScaler(), MLPRegressor(**config)))


def leak_fn(tr, te, ycol, h, ts):
    """ตรวจ pipeline โดยจงใจใส่ราคาเป้าหมายจริงเป็นตัวแปรรั่ว"""
    y = YV[ycol]
    X = np.column_stack([cal(X_mid, ycol), y])
    return make_linear(1.0).fit(X[tr], y[tr]).predict(X[te])


# ---- deep learning (PyTorch) ----
if HAS_TORCH:
    class SeqNet(nn.Module):
        """อ่านลำดับย้อนหลังแล้วทำนายราคาปิด"""

        def __init__(self, kind, n_feat, hidden, dropout):
            super().__init__()
            self.kind = kind
            if kind in ("lstm", "gru", "rnn"):
                self.rnn = {"lstm": nn.LSTM, "gru": nn.GRU, "rnn": nn.RNN}[kind](
                    n_feat, hidden, batch_first=True)
            elif kind == "cnn1d":
                self.conv = nn.Sequential(nn.Conv1d(n_feat, hidden, 5, padding=2), nn.ReLU(),
                                          nn.Conv1d(hidden, hidden, 5, padding=4, dilation=2), nn.ReLU(),
                                          nn.AdaptiveAvgPool1d(1))
            else:  # transformer
                self.embed = nn.Linear(n_feat, hidden)
                self.pos = nn.Parameter(torch.zeros(1, SEQ_LEN, hidden))
                layer = nn.TransformerEncoderLayer(hidden, nhead=2, dim_feedforward=hidden * 2, dropout=dropout,
                                                   batch_first=True)
                self.enc = nn.TransformerEncoder(layer, num_layers=1)
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))
            nn.init.zeros_(self.head[-1].weight)

        def forward(self, x):
            if self.kind in ("lstm", "gru", "rnn"):
                z = self.rnn(x)[0][:, -1]
            elif self.kind == "cnn1d":
                z = self.conv(x.transpose(1, 2)).squeeze(-1)
            else:
                z = self.enc(self.embed(x) + self.pos).mean(dim=1)
            return self.head(z).squeeze(-1)

    def train_seq(kind, Xtr, ytr, Xva, yva, Xte, params):
        """ฝึกด้วยชุดฝึกย่อย หยุดเมื่อ validation loss ไม่ดีขึ้น แล้วใช้น้ำหนักที่ดีที่สุด."""
        torch.manual_seed(SEED)
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        net = SeqNet(kind, Xtr.shape[2], params["hidden"], params["dropout"])
        y_mean, y_sd = float(ytr.mean()), float(ytr.std() or 1.0)
        ytr_scaled, yva_scaled = (ytr - y_mean) / y_sd, (yva - y_mean) / y_sd
        with torch.no_grad():
            net.head[-1].bias.zero_()
        Xt, yt = torch.tensor(Xtr), torch.tensor(ytr_scaled, dtype=torch.float32)
        Xv, yv = torch.tensor(Xva), torch.tensor(yva_scaled, dtype=torch.float32)
        loss_fn = nn.MSELoss()
        opt = torch.optim.AdamW(net.parameters(), lr=params["lr"], weight_decay=1e-2)

        def vloss():
            net.eval()
            with torch.no_grad():
                return loss_fn(net(Xv), yv).item()

        best, best_state, bad = vloss(), {k: v.clone() for k, v in net.state_dict().items()}, 0
        for _ in range(DEEP_EPOCHS):
            net.train()
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), BATCH):
                b = perm[i:i + BATCH]
                opt.zero_grad()
                loss_fn(net(Xt[b]), yt[b]).backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            v = vloss()
            if v < best - 1e-5:
                best, best_state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
        net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            return net(torch.tensor(Xte)).numpy() * y_sd + y_mean


def seq_fn(kind, X=None, model_name=None):
    M = X_mid if X is None else X                                  # ค่าเริ่มต้น MID10, หรือส่ง X_ret1 เพื่อใช้ ret อย่างเดียว

    def fn(tr, te, ycol, h, ts):
        y = YV[ycol]
        tr = tr[tr >= SEQ_LEN - 1]                                 # ต้องมีข้อมูลย้อนหลังครบ 60 วัน
        Mc = cal(M, ycol)                                          # วิธี B: เพิ่มช่อง days_left
        mu, sd = Mc[tr].mean(axis=0), Mc[tr].std(axis=0) + 1e-8    # scaler เรียนจากชุดเทรนเท่านั้น
        Ms = np.clip((Mc - mu) / sd, -5, 5).astype(np.float32)
        Wv = sliding_window_view(Ms, SEQ_LEN, axis=0).transpose(0, 2, 1)   # (N-L+1, L, F)

        def W(pos):
            return Wv[pos - SEQ_LEN + 1]

        nval = VAL_YEARS * 252
        tr_in, tr_val = tr[:-nval - h], tr[-nval:]                 # ชุดฝึกย่อย / validation (เว้น h แถว)
        best_params, best_mse = None, np.inf
        for params in SEQ_PARAM_GRID:
            val_pred = train_seq(kind, W(tr_in), y[tr_in], W(tr_val), y[tr_val], W(tr_val), params)
            mse = mean_squared_error(y[tr_val], val_pred)
            if mse < best_mse:
                best_params, best_mse = params, mse
        record_tuning(model_name or kind, ycol, ts, best_params, best_mse)
        return train_seq(kind, W(tr_in), y[tr_in], W(tr_val), y[tr_val], W(te), best_params)
    return fn


# ---- รายชื่อโมเดล regression ทั้งหมด ----
SPECS = {
    "linear_mid10": dict(fn=linear_fn(X_mid, "linear_mid10"), refit=1, ok=True),
    "linear_all21": dict(fn=linear_fn(X_all, "linear_all21"), refit=1, ok=True),
    "random_forest": dict(fn=sk_fn(make_rf, param_grid=RF_PARAM_GRID, model_name="random_forest"),
                          refit=1, ok=True),
    "extra_trees": dict(fn=sk_fn(make_et, param_grid=ET_PARAM_GRID, model_name="extra_trees"),
                        refit=1, ok=True),
    "hist_gb": dict(fn=sk_fn(make_hgb, param_grid=HGB_PARAM_GRID, model_name="hist_gb"),
                    refit=1, ok=True),
    "xgboost": dict(fn=sk_fn(make_xgb, param_grid=XGB_PARAM_GRID, model_name="xgboost")
                    if HAS_XGB else None, refit=1, ok=HAS_XGB, need="xgboost"),
    "mlp": dict(fn=sk_fn(make_mlp, param_grid=MLP_PARAM_GRID, model_name="mlp"), refit=1, ok=True),
    "garch_linear": dict(fn=None, refit=1, ok=HAS_ARCH, need="arch"),
    "garch_hist_gb": dict(fn=sk_fn(make_hgb, (garch_feats,), param_grid=HGB_PARAM_GRID,
                                   model_name="garch_hist_gb") if HAS_ARCH else None,
                          refit=1, ok=HAS_ARCH, need="arch"),
    "hmm_hist_gb": dict(fn=sk_fn(make_hgb, (hmm_feats,), param_grid=HGB_PARAM_GRID,
                                 model_name="hmm_hist_gb") if HAS_HMM else None,
                        refit=1, ok=HAS_HMM, need="hmmlearn"),
    "rnn": dict(fn=seq_fn("rnn", model_name="rnn") if HAS_TORCH else None,
                refit=DEEP_REFIT_EVERY, ok=HAS_TORCH, need="torch"),
    "lstm": dict(fn=seq_fn("lstm", model_name="lstm") if HAS_TORCH else None,
                 refit=DEEP_REFIT_EVERY, ok=HAS_TORCH, need="torch"),
    "gru": dict(fn=seq_fn("gru", model_name="gru") if HAS_TORCH else None,
                refit=DEEP_REFIT_EVERY, ok=HAS_TORCH, need="torch"),
    "cnn1d": dict(fn=seq_fn("cnn1d", model_name="cnn1d") if HAS_TORCH else None,
                  refit=DEEP_REFIT_EVERY, ok=HAS_TORCH, need="torch"),
    "transformer": dict(fn=seq_fn("transformer", model_name="transformer") if HAS_TORCH else None,
                        refit=DEEP_REFIT_EVERY, ok=HAS_TORCH,
                        need="torch"),
    # --- ทดลอง "แบบเรียบง่าย": ใช้ผลตอบแทน (ret) อย่างเดียว ---
    "linear_ret": dict(fn=linear_fn(X_ret4, "linear_ret"), refit=1, ok=True),
    "hist_gb_ret": dict(fn=sk_fn(make_hgb, X0=X_ret4, param_grid=HGB_PARAM_GRID,
                                 model_name="hist_gb_ret"), refit=1, ok=True),
    "rnn_ret": dict(fn=seq_fn("rnn", X_ret1, "rnn_ret") if HAS_TORCH else None,
                    refit=DEEP_REFIT_EVERY, ok=HAS_TORCH, need="torch"),
    "lstm_ret": dict(fn=seq_fn("lstm", X_ret1, "lstm_ret") if HAS_TORCH else None,
                     refit=DEEP_REFIT_EVERY, ok=HAS_TORCH, need="torch"),
    "gru_ret": dict(fn=seq_fn("gru", X_ret1, "gru_ret") if HAS_TORCH else None,
                    refit=DEEP_REFIT_EVERY, ok=HAS_TORCH, need="torch"),
    "cnn1d_ret": dict(fn=seq_fn("cnn1d", X_ret1, "cnn1d_ret") if HAS_TORCH else None,
                      refit=DEEP_REFIT_EVERY, ok=HAS_TORCH,
                      need="torch"),
    "transformer_ret": dict(fn=seq_fn("transformer", X_ret1, "transformer_ret") if HAS_TORCH else None,
                            refit=DEEP_REFIT_EVERY, ok=HAS_TORCH, need="torch"),
    "SANITY_leak": dict(fn=leak_fn, refit=1, ok=True),
}
if FEATURE_SET == "ret":   # โหมด ret-only: ปิดโมเดลที่ต้องใช้ตัวแปรอื่นนอกจากผลตอบแทน
    for k_ in ["linear_all21", "garch_linear", "garch_hist_gb", "hmm_hist_gb"]:
        SPECS[k_]["ok"] = False
        SPECS[k_]["off_reason"] = "ปิดในโหมด FEATURE_SET=ret (ต้องใช้ความผันผวน/ตัวแปรอื่น)"
if HAS_ARCH:   # linear + GARCH: ต้องสร้างแยกเพราะใช้ตัวแปรเสริม
    def garch_linear_fn(tr, te, ycol, h, ts):
        X = np.column_stack([cal(X_mid, ycol), garch_feats(ts)])
        y = YV[ycol]
        alpha, validation_mse = select_alpha(X[tr], y[tr], h)
        record_tuning("garch_linear", ycol, ts, {"alpha": alpha}, validation_mse)
        return make_linear(alpha).fit(X[tr], y[tr]).predict(X[te])
    SPECS["garch_linear"]["fn"] = garch_linear_fn


if FEATURE_SET == "ret":
    # ตั้งชื่อให้บอกชุดตัวแปรชัดเจน: _r5 = ret 5 ช่วง (1,5,21,63,126) | _r4 = ret 4 ช่วง (1,5,21,63) | _r1 = ret_1 ตัวเดียวย้อนหลัง 60 วัน
    RENAME = {"linear_mid10": "linear_r5", "random_forest": "random_forest_r5", "extra_trees": "extra_trees_r5",
              "hist_gb": "hist_gb_r5", "xgboost": "xgboost_r5", "mlp": "mlp_r5", "rnn": "rnn_r5", "lstm": "lstm_r5",
              "gru": "gru_r5", "cnn1d": "cnn1d_r5", "transformer": "transformer_r5",
              "linear_ret": "linear_r4", "hist_gb_ret": "hist_gb_r4", "rnn_ret": "rnn_r1", "lstm_ret": "lstm_r1",
              "gru_ret": "gru_r1", "cnn1d_ret": "cnn1d_r1", "transformer_ret": "transformer_r1"}
    SPECS = {RENAME.get(k_, k_): v_ for k_, v_ in SPECS.items()}


# %% 4. Walk-forward: แบ่งเทรน/เทส -> ฝึก -> ทำนาย (ทำทีละช่วงปี)
def walk_forward(name, ycol, h, row_mask):
    spec = SPECS[name]
    r = spec["refit"]
    chunks = [test_years[i:i + r] for i in range(0, len(test_years), r)]
    has_y = ~np.isnan(YV[ycol])
    year = D.index.year.to_numpy()
    out = []
    for ch in chunks:
        in_ch = np.isin(year, ch)
        te = np.where(in_ch & has_y & row_mask)[0]                      # [เทส] แถวของช่วงปีนี้ที่มีคำตอบ
        if len(te) == 0:
            continue
        ts = int(np.where(in_ch)[0][0])                                  # แถวแรกของช่วงเทส
        tr = np.arange(ts - h)                                           # [เทรน] ก่อนช่วงเทส ตัดท้าย h แถว (purge)
        tr = tr[has_y[tr]]
        pred = spec["fn"](tr, te, ycol, h, ts)
        out.append(pd.DataFrame({"pred": pred, "y": YV[ycol][te], "base": c.iloc[te].to_numpy(float)},
                                index=D.index[te]))
    return pd.concat(out)


# %% 5. วัดผล: เทียบกับราคาปิดล่าสุด (paired block bootstrap) + ปรับสำหรับการทดสอบหลายโมเดล
def price_direction_metrics(actual, predicted, current):
    """วัดทิศทางขึ้น/ลง โดยถือว่าราคาปิดสูงกว่าราคาวันตัดสินใจคือขึ้น (positive class)."""
    actual_up = actual > current
    predicted_up = predicted > current
    return {
        "Acc": accuracy_score(actual_up, predicted_up),
        "F1": f1_score(actual_up, predicted_up, zero_division=0),
        "Recall": recall_score(actual_up, predicted_up, zero_division=0),
        "Precision": precision_score(actual_up, predicted_up, zero_division=0),
    }


def paired_boot(diff, block, rng):
    """คืน (ช่วงความเชื่อมั่น 95% ของค่าเฉลี่ยความต่าง, p ด้านเดียวว่าโมเดล 'ไม่ได้ดีกว่า' เส้นฐาน)"""
    n = len(diff)
    nb = int(np.ceil(n / block))
    m = np.empty(N_BOOT)
    for i in range(N_BOOT):
        st = rng.integers(0, n - block + 1, nb)
        m[i] = diff[(st[:, None] + np.arange(block)).ravel()[:n]].mean()
    return np.percentile(m, 2.5), np.percentile(m, 97.5), (np.sum(m >= 0) + 1) / (N_BOOT + 1)


rng = np.random.default_rng(SEED)
HORIZONS = {
    "A": dict(h=H_A, ycol="y_A", mask=is_month_end, block=6, label="Method A: 21d, monthly decision"),
    "B": dict(h=H_B, ycol="y_B", mask=np.ones(N, bool), block=20, label="Method B: month-end close"),
}
t0 = time.time()
preds, failed = {}, []
for key, cfg in HORIZONS.items():
    preds[key] = {}
    # เส้นฐาน: ใช้ราคาปิดวันตัดสินใจเป็นราคาที่ทำนาย
    SPECS["naive_last_close"] = dict(fn=lambda tr, te, ycol, h, ts: c.iloc[te].to_numpy(float),
                                   refit=1, ok=True)
    for name in ["naive_last_close"] + [k for k in SPECS if k != "naive_last_close"]:
        spec = SPECS[name]
        if ONLY_MODELS and name not in ONLY_MODELS and name not in ("naive_last_close", "SANITY_leak"):
            continue
        if not spec["ok"]:
            if key == "A":
                why = spec.get("off_reason") or ("ปิดไว้ด้วย USE_XGB = False" if name == "xgboost" and not USE_XGB
                                                 else f"ไม่ได้ติดตั้ง {spec.get('need')}  (pip install {spec.get('need')})")
                print(f"  ข้าม {name}: {why}")
            continue
        s = time.time()
        try:
            preds[key][name] = walk_forward(name, cfg["ycol"], cfg["h"], cfg["mask"])
            print(f"  [{key}] {name:15s} เสร็จ ({time.time() - s:.0f}s, รวม {time.time() - t0:.0f}s)", flush=True)
        except Exception as e:                                    # โมเดลเดียวพังไม่ให้ทั้งสคริปต์ล้ม
            failed.append((key, name, f"{type(e).__name__}: {e}"))
            print(f"  [{key}] {name:15s} !! ล้มเหลว: {type(e).__name__}: {e}", flush=True)
            traceback.print_exc(limit=2)

    # ensemble: เฉลี่ยราคาที่ทำนายจากทุกโมเดล (ไม่รวมเส้นฐานและตัวโกง)
    cand = [n_ for n_ in preds[key] if n_ not in ("naive_last_close", "SANITY_leak")]
    if len(cand) >= 2:
        ens = preds[key][cand[0]].copy()
        ens["pred"] = np.mean([preds[key][n_]["pred"].to_numpy() for n_ in cand], axis=0)
        preds[key]["ensemble_mean"] = ens

    base = preds[key]["naive_last_close"]
    y = base["y"].to_numpy()
    current = base["base"].to_numpy()
    se_base = (base["pred"].to_numpy() - y) ** 2
    names = [n_ for n_ in preds[key] if n_ not in ("naive_last_close", "SANITY_leak")]
    M = len(names) + N_OTHER_MODELS                               # จำนวนโมเดลที่ทดสอบทั้งหมด (สำหรับ Bonferroni)
    rows = []
    for name in ["naive_last_close"] + names + ["SANITY_leak"]:
        if name not in preds[key]:
            continue
        pr = preds[key][name].reindex(base.index)
        pred = pr["pred"].to_numpy()
        se = (pred - y) ** 2
        row = dict(model=name, RMSE=np.sqrt(se.mean()), MAE=mean_absolute_error(y, pred),
                   R2=r2_score(y, pred))
        row.update(price_direction_metrics(y, pred, current))
        if name != "naive_last_close":
            lo, hi, pv = paired_boot(se - se_base, cfg["block"], rng)
            row.update(dMSE_x1e3=(se - se_base).mean() * 1e3, CI_lo=lo * 1e3, CI_hi=hi * 1e3, p_one_sided=pv,
                       p_bonf=min(1.0, pv * M) if name != "SANITY_leak" else np.nan)
        rows.append(row)
    cfg["table"] = pd.DataFrame(rows).set_index("model")
    print(f"\n=== {cfg['label']} ===  (walk-forward {test_years[0]}-{test_years[-1]}, n={len(y)}, "
          f"actual close mean={y.mean():.2f}, ทดสอบ {M} โมเดล)")
    tab = cfg["table"]
    candidates = tab.drop(index=["naive_last_close", "SANITY_leak"], errors="ignore")
    cand_sorted = list(candidates.sort_values("dMSE_x1e3").index) if "dMSE_x1e3" in candidates else []
    order = ["naive_last_close"] + cand_sorted + (["SANITY_leak"] if "SANITY_leak" in tab.index else [])
    print(tab.loc[order].round(4).to_string())

print("\nวิธีอ่าน:")
print("  RMSE/MAE = ความคลาดเคลื่อนของราคาที่ทำนาย (หน่วยเดียวกับราคา)")
print("  Acc/F1/Recall/Precision = วัดทิศทางขึ้น/ลง; positive class คือราคาปิดสูงกว่าราคาวันตัดสินใจ")
print("  dMSE_x1e3 = (MSE โมเดล - MSE ราคาปิดล่าสุด) x 1000; ค่าลบ = ดีกว่าเส้นฐาน")
print("  CI_lo/CI_hi = ช่วงความเชื่อมั่น 95% ของ dMSE | p_bonf < 0.05 บ่งชี้ว่าดีกว่าเส้นฐาน")
print("  SANITY_leak ใส่ราคาเป้าหมายจริงเป็นตัวแปร ต้องทำนายได้ใกล้เคียงจริง")
if failed:
    print("\nโมเดลที่ล้มเหลว:", *[f"\n   {k} {n_}: {m}" for k, n_, m in failed])


# %% 6. กราฟ: ราคาปิดจริงเทียบ forecast และ baseline
fig, ax = plt.subplots(2, 1, figsize=(12, 9))
for a_, (key, cfg) in zip(ax, HORIZONS.items()):
    base = preds[key]["naive_last_close"]
    tab = cfg["table"].drop(index=["naive_last_close", "SANITY_leak"], errors="ignore")
    if "dMSE_x1e3" in tab:
        tab = tab.sort_values("dMSE_x1e3")
    a_.plot(base.index, base["y"], color="black", lw=1.6, label="Actual close")
    a_.plot(base.index, base["base"], color="gray", ls=":", lw=1.0, label="Current close baseline")
    for name in tab.index[:5]:
        pr = preds[key][name].reindex(base.index)
        a_.plot(pr.index, pr["pred"], lw=1.0, alpha=0.8, label=f"Forecast: {name}")
    a_.set_title(f"Actual close vs forecast, method {key} (top 5 models)")
    a_.set_ylabel("Adjusted close price")
    a_.legend(fontsize=8)
    a_.grid(True)
plt.tight_layout()
show()


# %% 7. กราฟ: ผลต่างกำลังสองสะสมเทียบราคาปิดล่าสุด
fig, ax = plt.subplots(2, 1, figsize=(12, 9))
for a_, (key, cfg) in zip(ax, HORIZONS.items()):
    base = preds[key]["naive_last_close"]
    se_base = (base["pred"] - base["y"]) ** 2
    tab = cfg["table"].drop(index=["naive_last_close", "SANITY_leak"], errors="ignore")
    if "dMSE_x1e3" in tab:
        tab = tab.sort_values("dMSE_x1e3")
    for name in tab.index[:5]:
        pr = preds[key][name].reindex(base.index)
        a_.plot(pr.index, (se_base - (pr["pred"] - pr["y"]) ** 2).cumsum(), label=name)
    a_.axhline(0, color="k", lw=0.8)
    a_.set_title(f"Cumulative squared-error advantage over last close, method {key} (top 5; up = better)")
    a_.legend(fontsize=8)
    a_.grid(True)
plt.tight_layout()
show()


# %% 8. บันทึกราคาปิดที่ทำนายนอกตัวอย่างของทุกโมเดล
for key in HORIZONS:
    base = preds[key]["naive_last_close"]
    out = pd.DataFrame({f"pred_{n_}": preds[key][n_]["pred"].reindex(base.index) for n_ in preds[key]})
    out["actual_close"] = base["y"]
    out["actual_up"] = base["y"] > base["base"]
    out["current_close"] = base["base"]
    out["last_close_baseline"] = base["pred"]
    for name in preds[key]:
        out[f"pred_up_{name}"] = preds[key][name]["pred"].reindex(base.index) > base["base"]
    out.index.name = "date"
    out.to_csv(OUT / f"predictions_{key}.csv")
    print(f"[saved] {(OUT / f'predictions_{key}.csv').resolve()}")

if TUNING_LOG:
    tuning_path = OUT / "tuning_parameters.csv"
    pd.DataFrame(TUNING_LOG).to_csv(tuning_path, index=False)
    print(f"[saved] {tuning_path.resolve()}")