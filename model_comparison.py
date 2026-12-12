# 0. ภาพรวม + ตั้งค่า
"""
เทียบโมเดลหลายระดับ ภายใต้ walk-forward เดียวกับสคริปต์ก่อนหน้า
------------------------------------------------------------
  intercept-only  : ไม่ใช้ตัวแปรเลย ทายด้วย "สัดส่วนวันที่ขึ้นในชุดเทรน" (เส้นฐานที่ต้องชนะ)
  small5          : 5 ตัวแปร  (แต่ละตัวแทนแนวคิดต่างกัน)
  mid10           : 10 ตัวแปร (ตัดตัวที่ซ้ำซ้อนออกจาก 21 ตัว)
  all21           : ครบ 21 ตัว (ไว้อ้างอิง)

ชุดตัวแปรถูกกำหนดล่วงหน้า "จากเหตุผลเรื่องความซ้ำซ้อนและเศรษฐศาสตร์" ไม่ได้เลือกจากผล AUC

ความแรงของ regularization (C) เลือกใหม่ทุกปีทดสอบ โดยใช้ validation ที่อยู่ "ภายในชุดเทรนเท่านั้น"
(3 ปีสุดท้ายของชุดเทรน) ไม่แตะข้อมูลปีทดสอบ

คำถามหลักที่ตารางตอบ: โมเดลไหนทำนายได้ "ดีกว่า intercept-only" อย่างมีนัยสำคัญไหม
  -> ดูคอลัมน์ dBrier (ลบ = ดีกว่าเส้นฐาน) และช่วงความเชื่อมั่น 95% ของมัน
"""
import time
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", None)

TICKER = "SPY"
START = "1995-01-01"
H_A, H_B = 21, 5
MIN_TRAIN_YEARS = 8
VAL_YEARS = 3                          # ปีสุดท้ายของชุดเทรนที่ใช้เป็น validation เลือก C
C_GRID = [0.001, 0.01, 0.1, 1.0]       # ตั้งล่วงหน้า (ตัวเล็ก = regularization แรง = ใกล้ intercept-only)
N_BOOT = 1000
SEED = 42

SETS = {
    "intercept-only": [],
    "small5": ["sma200_gap", "ret_21", "vol_21", "vix_z", "y10_chg_21"],
    "mid10": ["sma200_gap", "ret_21", "ret_5", "vol_21", "vol_ratio", "vix_z", "vix_chg_5",
              "y10_chg_21", "slope_10y_3m", "dxy_ret_63"],
    "all21": None,                     # เติมด้านล่างเป็นตัวแปรทั้งหมด
}

OUT = Path("figures_compare")
OUT.mkdir(exist_ok=True)
_n = 0


def show():
    global _n
    if SAVE_FIGS:
        _n += 1
        f = OUT / f"compare_{_n:02d}.png"
        plt.savefig(f, dpi=130, bbox_inches="tight")
        plt.close("all")
        print(f"[saved] {f.resolve()}", flush=True)
    else:
        plt.show()



#------------------------------------------------------------
# 1. ข้อมูล + ตัวแปร X + คำตอบ y (เหมือนสคริปต์ก่อนหน้า)
def flat(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


spy = flat(yf.download(TICKER, start=START, auto_adjust=True, progress=False))[["Open", "Close", "Volume"]].dropna()
idx = spy.index
c, o = spy["Close"], spy["Open"]


def aligned(ticker):
    d = flat(yf.download(ticker, start=START, progress=False, auto_adjust=False))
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

SETS["all21"] = list(F.columns)
for name_, cols_ in SETS.items():
    missing = [x for x in cols_ if x not in F.columns]
    if missing:                          # กรณีดาวน์โหลดตัวแปรบางกลุ่มไม่ได้
        print(f"WARNING: {name_} ขาดตัวแปร {missing} -> ตัดออกจากชุดนี้")
        SETS[name_] = [x for x in cols_ if x in F.columns]


def forward(h):
    """ซื้อที่ Open วัน t+1 ถือถึง Close วัน t+h แล้วกำไรไหม (1=ขึ้น, 0=ลง)"""
    fwd = c.shift(-h) / o.shift(-1) - 1
    return fwd, (fwd > 0).astype(float).where(fwd.notna())


fwd_A, y_A = forward(H_A)
fwd_B, y_B = forward(H_B)
D = F.copy()
D["fwd_A"], D["y_A"], D["fwd_B"], D["y_B"] = fwd_A, y_A, fwd_B, y_B
D = D.dropna(subset=SETS["all21"])
test_years = [y for y in sorted(set(D.index.year)) if (D.index.year < y).sum() >= MIN_TRAIN_YEARS * 252]
last_day = D.index.to_series().groupby(D.index.to_period("M")).transform("max")
is_month_end = (last_day == D.index.to_series()).to_numpy()

print(f"{TICKER}: {D.index[0]:%Y-%m-%d} -> {D.index[-1]:%Y-%m-%d}, {len(D)} rows, test years {test_years[0]}-{test_years[-1]}")
print({k: len(v) for k, v in SETS.items()})



#------------------------------------------------------------
# 2. แบ่งเทรน/เทส + เลือก C ภายในชุดเทรน + ฝึกโมเดล (walk-forward)
def make_model(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))


def select_C(train, feats, ycol, h):
    """เลือก C ด้วย validation ภายในชุดเทรน: ฝึกด้วยส่วนต้น (ตัดท้าย h แถวกันซ้อนทับ) แล้วทายส่วนท้าย 3 ปี"""
    nval = VAL_YEARS * 252
    inner = train.iloc[: len(train) - nval - h]
    val = train.iloc[len(train) - nval:]
    best_C, best_ll = None, np.inf
    for C in C_GRID:
        m = make_model(C).fit(inner[feats], inner[ycol])
        ll = log_loss(val[ycol], m.predict_proba(val[feats])[:, 1], labels=[0, 1])
        if ll < best_ll:
            best_C, best_ll = C, ll
    return best_C


def walk_forward(feats, ycol, h):
    out = []
    for yr in test_years:
        # [เทส] ข้อมูลของปี yr ที่มีคำตอบแล้ว
        test = D[(D.index.year == yr) & D[ycol].notna()]
        if test.empty:
            continue
        # [เทรน] ข้อมูลก่อนปีทดสอบ ตัดท้าย h แถว (purge) กัน label ซ้อนเข้าปีทดสอบ
        k = D.index.get_loc(test.index[0]) - h
        train = D.iloc[:k]
        train = train[train[ycol].notna()]
        base = train[ycol].mean()                       # สัดส่วนที่ "ขึ้น" ในชุดเทรน
        if not feats:                                   # intercept-only: ทายด้วยสัดส่วนขึ้นในอดีตคงที่
            p, C = np.full(len(test), base), np.nan
        else:
            C = select_C(train, feats, ycol, h)         # [เลือก C] ใช้ข้อมูลเทรนเท่านั้น
            model = make_model(C).fit(train[feats], train[ycol])   # [ฝึก] ใช้ชุดเทรนทั้งหมด
            p = model.predict_proba(test[feats])[:, 1]  # [ทาย] ชุดเทสที่ไม่เคยเห็น
        out.append(pd.DataFrame({"p": p, "y": test[ycol].to_numpy(), "base": base, "C": C,
                                 "fwd": test["fwd_" + ycol[-1]].to_numpy()}, index=test.index))
    return pd.concat(out)



#------------------------------------------------------------
# 3. วัดผล: โมเดลชนะ intercept-only ไหม (paired block bootstrap)
def paired_boot(diff, block, rng):
    """ช่วงความเชื่อมั่น 95% ของค่าเฉลี่ย 'ความต่างของ squared error' (โมเดล - เส้นฐาน)
    สุ่มเป็นก้อนวันติดกัน เพราะ label ของวันใกล้กันซ้อนทับกัน คืน (lo, hi, สัดส่วนรอบที่โมเดลดีกว่า)"""
    n = len(diff)
    nb = int(np.ceil(n / block))
    means = np.empty(N_BOOT)
    for i in range(N_BOOT):
        st = rng.integers(0, n - block + 1, nb)
        means[i] = diff[(st[:, None] + np.arange(block)).ravel()[:n]].mean()
    return np.percentile(means, 2.5), np.percentile(means, 97.5), (means < 0).mean()


def auc_boot(y, p, block, rng):
    n = len(y)
    nb = int(np.ceil(n / block))
    a = []
    for _ in range(N_BOOT // 2):
        st = rng.integers(0, n - block + 1, nb)
        ix = (st[:, None] + np.arange(block)).ravel()[:n]
        if y[ix].min() != y[ix].max():
            a.append(roc_auc_score(y[ix], p[ix]))
    return np.percentile(a, 2.5), np.percentile(a, 97.5)


rng = np.random.default_rng(SEED)
HORIZONS = {
    "A": dict(h=H_A, ycol="y_A", mask=is_month_end, block=6, label="Method A: 21d, monthly decision"),
    "B": dict(h=H_B, ycol="y_B", mask=np.ones(len(D), bool), block=20, label="Method B: 5d, daily decision"),
}
preds = {}
t0 = time.time()
for key, cfg in HORIZONS.items():
    mask = pd.Series(cfg["mask"], index=D.index)
    preds[key] = {}
    for name, feats in SETS.items():
        pr = walk_forward(feats, cfg["ycol"], cfg["h"])
        preds[key][name] = pr[mask.reindex(pr.index).to_numpy()]
        print(f"  [{key}] {name:15s} done ({time.time() - t0:.0f}s)", flush=True)

    base_pr = preds[key]["intercept-only"]
    y = base_pr["y"].to_numpy()
    se_base = (base_pr["p"].to_numpy() - y) ** 2
    rows = []
    for name in SETS:
        pr = preds[key][name]
        p = pr["p"].to_numpy()
        se = (p - y) ** 2
        row = dict(model=name, n=len(y), Brier=se.mean(), BSS=1 - se.mean() / se_base.mean(),
                   Acc=accuracy_score(y, p >= 0.5), median_C=np.nanmedian(pr["C"]))
        if name == "intercept-only":
            row.update(AUC=0.5, dBrier_x1e3=0.0)
        else:
            lo, hi, pb = paired_boot(se - se_base, cfg["block"], rng)
            alo, ahi = auc_boot(y, p, cfg["block"], rng)
            row.update(AUC=roc_auc_score(y, p), AUC_lo=alo, AUC_hi=ahi, dBrier_x1e3=(se - se_base).mean() * 1e3,
                       dBrier_lo=lo * 1e3, dBrier_hi=hi * 1e3, P_better_than_base=pb)
        rows.append(row)
    cfg["table"] = pd.DataFrame(rows).set_index("model")
    print(f"\n=== {cfg['label']} ===  (walk-forward {test_years[0]}-{test_years[-1]}, n={len(y)}, "
          f"ขึ้นจริง {y.mean():.1%})")
    print(cfg["table"].round(4).to_string())
print("\nวิธีอ่าน:")
print("  dBrier_x1e3  = ค่าเฉลี่ย (Brier โมเดล - Brier intercept-only) x 1000   ลบ = ดีกว่าเส้นฐาน, บวก = แย่กว่า")
print("  dBrier_lo/hi = ช่วงความเชื่อมั่น 95% ถ้าช่วงทั้งช่วงอยู่ต่ำกว่า 0 = ชนะเส้นฐานอย่างมีนัยสำคัญ")
print("  P_better_than_base = สัดส่วนรอบ bootstrap ที่โมเดลดีกว่า (ต้องใกล้ 1 ถึงน่าเชื่อ ไม่ใช่แค่เกิน 0.5)")
print("  AUC 0.5 = เดา | median_C เล็ก = โมเดลถูกบีบให้ใกล้ intercept-only (ข้อมูลไม่ให้เหตุผลใช้ตัวแปร)")
print("  Acc ต้องเทียบกับ intercept-only (ซึ่งทายขึ้นตลอด)")



#------------------------------------------------------------
# 4. กราฟ: ผลต่างสะสมเทียบเส้นฐาน (เส้นขึ้น = โมเดลดีกว่า intercept-only ตลอดช่วงนั้น)
fig, ax = plt.subplots(2, 1, figsize=(12, 9))
for a_, (key, cfg) in zip(ax, HORIZONS.items()):
    base_pr = preds[key]["intercept-only"]
    se_base = (base_pr["p"] - base_pr["y"]) ** 2
    for name in ["small5", "mid10", "all21"]:
        pr = preds[key][name]
        a_.plot(pr.index, ((se_base - (pr["p"] - pr["y"]) ** 2)).cumsum(), label=name)
    a_.axhline(0, color="k", lw=0.8)
    a_.set_title(f"Cumulative Brier advantage over intercept-only, method {key}  (up = better than baseline)")
    a_.legend()
    a_.grid(True)
plt.tight_layout()
show()



#------------------------------------------------------------
# 5. บันทึกความน่าจะเป็นนอกตัวอย่างของทุกชุด (ไว้ใช้ backtest วิธี A และ B)
for key in HORIZONS:
    out = pd.DataFrame({f"p_{n_}": preds[key][n_]["p"] for n_ in SETS})
    ref = preds[key]["intercept-only"]
    out["y"], out["fwd"] = ref["y"], ref["fwd"]
    out.index.name = "date"
    out.to_csv(OUT / f"predictions_{key}.csv")
    print(f"[saved] {(OUT / f'predictions_{key}.csv').resolve()}")