# %% 0. ภาพรวม + ตั้งค่า
"""
------------------------------------------------------------
ดูข้อมูลถึงสิ้นวันนี้ แล้ว "ทายว่าราคา SPY จะขึ้นหรือลง" ในอนาคต
  วิธี A: ทายว่า ~21 วันทำการข้างหน้า (ราว 1 เดือน) จะขึ้นไหม   (ตัดสินใจเดือนละครั้ง)
  วิธี B: ทายว่า ~5  วันทำการข้างหน้า (ราว 1 สัปดาห์) จะขึ้นไหม (ตัดสินใจทุกวัน)

โครงของไฟล์:
  ส่วน 1  โหลดข้อมูล
  ส่วน 2  สร้างตัวแปรต้น  X  (features)      <- ข้อมูลที่ใช้ "ทาย"
  ส่วน 3  สร้างคำตอบ     y  (label)          <- สิ่งที่ "ต้องทาย" (ขึ้น=1, ลง=0)
  ส่วน 4  แบ่งเทรน/เทส + ฝึกโมเดล            <- ฟังก์ชัน walk_forward
  ส่วน 5  วัดผล                              <- ฟังก์ชัน evaluate / boot_auc
  ส่วน 6  รันทุกโมเดล แล้วพิมพ์ตารางผล
  ส่วน 7  ดูผลแยกตามช่วงตลาด + กราฟ
  ส่วน 8  บันทึกค่าความน่าจะเป็นไว้ใช้ backtest ต่อ

กฎกันโกง (look-ahead): ตัวแปร X ของวัน t ใช้ข้อมูลถึงราคาปิดวัน t เท่านั้น,
แบ่งเทรน/เทสตามลำดับเวลา (ไม่สุ่ม), และ scaler/โมเดลเรียนรู้จากชุดเทรนเท่านั้น
"""
import time
import warnings
from pathlib import Path

import matplotlib

SAVE_FIGS = True  # True: บันทึกกราฟเป็นไฟล์ PNG (ไม่เปิดหน้าต่าง) / False: เปิดหน้าต่างกราฟ
if SAVE_FIGS:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ---- ค่าที่ปรับได้ ----
TICKER = "SPY"
START = "1995-01-01"
USE_GOLD = False        # ทองคำ (GC=F) มีข้อมูลตั้งแต่ปี 2000 เท่านั้น ถ้าใช้จะเสียข้อมูลปี 1995-2000
H_A, H_B = 21, 5        # horizon ของ label: วิธี A = 21 วันทำการ, วิธี B = 5 วันทำการ
MIN_TRAIN_YEARS = 8     # ต้องมีข้อมูลเทรนอย่างน้อย 8 ปีก่อนเริ่มทดสอบ (ปีแรกที่ทดสอบ = 2004)
LOGIT_C = 0.1           # ความแรงของ regularization (ยิ่งเล็กยิ่งแรง) ตั้งล่วงหน้า ไม่จูนจากผลทดสอบ
N_BOOT = 500            # จำนวนรอบ bootstrap สำหรับช่วงความเชื่อมั่นของ AUC
SEED = 42

OUT = Path("figures_model")
OUT.mkdir(exist_ok=True)
_n = 0


def show():
    """บันทึกกราฟเป็นไฟล์ (หรือเปิดหน้าต่าง ถ้า SAVE_FIGS = False)"""
    global _n
    if SAVE_FIGS:
        _n += 1
        f = OUT / f"model_{_n:02d}.png"
        plt.savefig(f, dpi=130, bbox_inches="tight")
        plt.close("all")
        print(f"[saved] {f.resolve()}", flush=True)
    else:
        plt.show()



# ------------------------------------------------------------
# 1. โหลดข้อมูล
def flat(df):
    """yfinance บางเวอร์ชันให้หัวคอลัมน์ 2 ชั้น -> ทำให้เหลือชั้นเดียว"""
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


# ข้อมูลหลัก: SPY รายวัน (ราคาปรับปันผลแล้ว) เอาแค่ราคาเปิด/ปิด/ปริมาณซื้อขาย
spy = flat(yf.download(TICKER, start=START, auto_adjust=True, progress=False))[["Open", "Close", "Volume"]].dropna()
idx = spy.index                      # รายการวันทำการของ SPY ใช้เป็นแกนเวลาของทุกอย่าง
c, o = spy["Close"], spy["Open"]     # c = ราคาปิด, o = ราคาเปิด


def aligned(ticker):
    """โหลดตัวแปรตลาดอื่น (VIX, พันธบัตร ฯลฯ) แล้วจัดให้ตรงกับวันทำการของ SPY"""
    d = flat(yf.download(ticker, start=START, progress=False, auto_adjust=False))
    if d.empty or "Close" not in d.columns:
        print(f"WARNING: โหลด {ticker} ไม่ได้ ข้ามตัวแปรกลุ่มนี้")
        return None
    return d["Close"].reindex(idx).ffill(limit=5)   # วันที่ไม่มีข้อมูล ใช้ค่าเมื่อวาน (ไม่เกิน 5 วัน)


vix = aligned("^VIX")          # ดัชนีความกลัว (ความผันผวนที่ตลาดคาด)
y10 = aligned("^TNX")          # ผลตอบแทนพันธบัตรสหรัฐ 10 ปี
y3m = aligned("^IRX")          # ผลตอบแทนตั๋วเงินคลัง 3 เดือน
dxy = aligned("DX-Y.NYB")      # ดัชนีดอลลาร์
gold = aligned("GC=F") if USE_GOLD else None
# Yahoo เคยให้ค่า ^TNX/^IRX คูณ 10 ผลตอบแทนจริงไม่เคยเกิน 20% หลังปี 1995 จึงหาร 10 เฉพาะค่าที่เกิน 20
y10 = None if y10 is None else y10.where(y10 <= 20, y10 / 10)
y3m = None if y3m is None else y3m.where(y3m <= 20, y3m / 10)



# ------------------------------------------------------------
# 2. สร้างตัวแปรต้น X (features)
# หลักการ: ใช้เฉพาะค่าที่ "นิ่ง" (return, สัดส่วน, z-score) ไม่ใส่ราคาดิบ
# เพราะ EDA บอกแล้วว่าราคา non-stationary ส่วน return stationary
lr = np.log(c).diff()                # log return รายวัน
F = pd.DataFrame(index=idx)          # ตารางเก็บตัวแปร X ทีละวัน

# --- กลุ่ม "price": สร้างจากราคา/ปริมาณของ SPY เอง (13 ตัว) ---
for k in (1, 5, 21, 63, 126):
    F[f"ret_{k}"] = np.log(c).diff(k)                       # ผลตอบแทนย้อนหลัง k วัน (5 ตัว)
F["vol_21"] = lr.rolling(21).std() * np.sqrt(252)           # ความผันผวน 21 วันล่าสุด (ต่อปี)
F["vol_63"] = lr.rolling(63).std() * np.sqrt(252)           # ความผันผวน 63 วัน
F["vol_ratio"] = F["vol_21"] / (lr.rolling(126).std() * np.sqrt(252))   # ผันผวนล่าสุด / ผันผวนระยะยาว
F["dd_252"] = c / c.rolling(252).max() - 1                  # drawdown: ต่ำกว่าจุดสูงสุด 1 ปีกี่ %
F["sma50_gap"] = np.log(c / c.rolling(50).mean())           # ราคาห่างจากค่าเฉลี่ย 50 วันแค่ไหน
F["sma200_gap"] = np.log(c / c.rolling(200).mean())         # ราคาห่างจากค่าเฉลี่ย 200 วันแค่ไหน
d_ = c.diff()
up = d_.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
dn = (-d_.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
F["rsi_14"] = 100 - 100 / (1 + up / dn)                     # RSI 14 วัน (แรงซื้อเทียบแรงขาย)
lv = np.log(spy["Volume"].replace(0, np.nan))
F["volume_z"] = (lv - lv.rolling(63).mean()) / lv.rolling(63).std()   # ปริมาณซื้อขายผิดปกติแค่ไหน
price_f = list(F.columns)            # รายชื่อตัวแปรกลุ่ม price

groups = {"price": price_f}

# --- กลุ่ม "vix": ความกลัวของตลาด (3 ตัว) ---
if vix is not None:
    lvix = np.log(vix)
    F["vix_log"] = lvix                                                    # ระดับ VIX (log)
    F["vix_chg_5"] = lvix.diff(5)                                          # VIX เปลี่ยนใน 5 วัน
    F["vix_z"] = (lvix - lvix.rolling(252).mean()) / lvix.rolling(252).std()   # VIX สูง/ต่ำกว่าปกติของปีนี้
    groups["vix"] = ["vix_log", "vix_chg_5", "vix_z"]

# --- กลุ่ม "rates": อัตราดอกเบี้ย/พันธบัตร (3 ตัว) ---
if y10 is not None:
    F["y10"] = y10                                  # ผลตอบแทนพันธบัตร 10 ปี
    F["y10_chg_21"] = y10.diff(21)                  # เปลี่ยนไปเท่าไรใน 21 วัน
    groups["rates"] = ["y10", "y10_chg_21"]
    if y3m is not None:
        F["slope_10y_3m"] = y10 - y3m               # ส่วนต่าง 10 ปี - 3 เดือน (yield curve)
        groups["rates"].append("slope_10y_3m")

# --- กลุ่ม "dollar": ค่าเงินดอลลาร์ (2 ตัว) ---
if dxy is not None:
    F["dxy_ret_21"] = np.log(dxy).diff(21)
    F["dxy_ret_63"] = np.log(dxy).diff(63)
    groups["dollar"] = ["dxy_ret_21", "dxy_ret_63"]

# --- กลุ่ม "gold": เปิดเมื่อ USE_GOLD = True ---
if gold is not None:
    F["gold_ret_21"] = np.log(gold).diff(21)
    F["gold_ret_63"] = np.log(gold).diff(63)
    groups["gold"] = ["gold_ret_21", "gold_ret_63"]

# ทำชุดตัวแปรแบบ "สะสม" เพื่อดูว่าแต่ละกลุ่มที่เพิ่มเข้ามาช่วยจริงไหม (ablation)
#   price -> price+vix -> price+vix+rates -> price+vix+rates+dollar
feature_sets, acc_cols, name = {}, [], ""
for g, cols in groups.items():
    acc_cols = acc_cols + cols
    name = g if not name else f"{name}+{g}"
    feature_sets[name] = list(acc_cols)
all_feats = feature_sets[list(feature_sets)[-1]]     # ชุดที่ครบที่สุด

# "ตัวโกง" จงใจใส่ผลตอบแทนอนาคตลงไป ใช้ตรวจความถูกต้องเท่านั้น ไม่ใช้ในผลจริง
# ถ้า pipeline ถูกต้อง ตัวโกงนี้ต้องได้ AUC สูงมาก (ใกล้ 1) ถ้าไม่ แปลว่า label เรียงผิดแถว
F["LEAK_A"] = np.log(c.shift(-H_A) / c)
F["LEAK_B"] = np.log(c.shift(-H_B) / c)



# ------------------------------------------------------------
# 3. สร้างคำตอบ y (label)
def forward(h):
    """ผลตอบแทนถ้า 'ซื้อที่ราคาเปิดวันถัดไป (t+1)' แล้วถือไปถึง 'ราคาปิดวัน t+h'
    y = 1 ถ้าผลตอบแทนเป็นบวก (ขึ้น), y = 0 ถ้าไม่ (ลง)  -- วัน t คือวันที่ตัดสินใจ"""
    fwd = c.shift(-h) / o.shift(-1) - 1
    return fwd, (fwd > 0).astype(float).where(fwd.notna())


fwd_A, y_A = forward(H_A)      # วิธี A (21 วัน)
fwd_B, y_B = forward(H_B)      # วิธี B (5 วัน)

# รวม X และ y ไว้ในตารางเดียว (หนึ่งแถว = หนึ่งวัน)
D = F.copy()
D["fwd_A"], D["y_A"], D["fwd_B"], D["y_B"] = fwd_A, y_A, fwd_B, y_B
D = D.dropna(subset=all_feats)      # ตัดแถวช่วงแรกที่ตัวแปรยังคำนวณไม่ได้ (ต้องใช้ข้อมูลย้อนหลัง ~1 ปี)

# ปีที่ใช้ "ทดสอบ": ต้องมีข้อมูลก่อนหน้า (ไว้เทรน) อย่างน้อย MIN_TRAIN_YEARS ปี
test_years = [y for y in sorted(set(D.index.year)) if (D.index.year < y).sum() >= MIN_TRAIN_YEARS * 252]

# วิธี A ตัดสินใจเฉพาะ "วันทำการสุดท้ายของเดือน" (แล้วซื้อวันแรกของเดือนถัดไปเหมือน DCA)
last_day_of_month = D.index.to_series().groupby(D.index.to_period("M")).transform("max")
is_month_end = (last_day_of_month == D.index.to_series()).to_numpy()

print(f"{TICKER}: features {D.index[0]:%Y-%m-%d} -> {D.index[-1]:%Y-%m-%d}, {len(D)} rows, "
      f"test years {test_years[0]}-{test_years[-1]}")
print("Feature sets:", {k: len(v) for k, v in feature_sets.items()})
print(f"Share of up-moves   A (21d): {y_A.dropna().mean():.1%}   B (5d): {y_B.dropna().mean():.1%}")



# ------------------------------------------------------------
# 4. แบ่งเทรน/เทส + ฝึกโมเดล  (walk-forward)
def walk_forward(feats, ycol, h):
    """
    ทำทีละปีทดสอบ (เช่น 2004, 2005, ..., 2026):
      - เทรน  = ข้อมูลทั้งหมด "ก่อน" ปีนั้น (ยาวขึ้นเรื่อยๆ เรียก expanding window)
      - เทส   = ข้อมูลของปีนั้น (โมเดลไม่เคยเห็น)
    แล้วเอาผลทำนายของทุกปีมาต่อกัน = ผลทำนาย "นอกตัวอย่าง" ตลอด 2004-2026
    """
    out = []
    for yr in test_years:
        # ---------- [แบ่งเทส] แถวของปี yr ที่มีคำตอบ y แล้ว ----------
        test = D[(D.index.year == yr) & D[ycol].notna()]
        if test.empty:
            continue

        # ---------- [แบ่งเทรน] ข้อมูลก่อนปีทดสอบ + ตัดช่วงท้ายออก h แถว (purge) ----------
        # เหตุผลที่ตัด: label ของวัน t ใช้ราคาถึง t+h ถ้าไม่ตัด label ของวันท้ายๆ ในชุดเทรน
        # จะ "ล้ำเข้าไปในปีทดสอบ" แปลว่าโมเดลแอบเห็นอนาคต
        k = D.index.get_loc(test.index[0]) - h
        train = D.iloc[:k]
        train = train[train[ycol].notna()]

        # ---------- [โมเดล] Logistic regression ----------
        # StandardScaler: ปรับตัวแปรทุกตัวให้สเกลเท่ากัน (เรียนค่าเฉลี่ย/ส่วนเบี่ยงเบนจากชุดเทรนเท่านั้น)
        # LogisticRegression: คำนวณ "ความน่าจะเป็นที่จะขึ้น" จากตัวแปร X
        model = make_pipeline(StandardScaler(), LogisticRegression(C=LOGIT_C, max_iter=1000))
        model.fit(train[feats], train[ycol])                 # <- ฝึกโมเดล (ใช้ชุดเทรนเท่านั้น)

        # ---------- [ทำนาย] ใช้โมเดลทายชุดเทสที่ไม่เคยเห็น ----------
        p = model.predict_proba(test[feats])[:, 1]           # p = ความน่าจะเป็นที่จะขึ้น (0-1)
        out.append(pd.DataFrame({
            "p": p,                                          # ที่โมเดลทาย
            "y": test[ycol].to_numpy(),                      # คำตอบจริง (ขึ้น=1/ลง=0)
            "base": train[ycol].mean(),                      # สัดส่วนขึ้นในอดีต (ไว้เทียบเป็นเส้นฐาน)
            "fwd": test["fwd_" + ycol[-1]].to_numpy(),       # ผลตอบแทนจริง
        }, index=test.index))
    return pd.concat(out)



# ------------------------------------------------------------
#  5. วัดผล
def evaluate(df):
    """เทียบ p (ที่ทาย) กับ y (คำตอบจริง) ของช่วงทดสอบทั้งหมด
    AUC   : แยกวัน 'ขึ้น' ออกจากวัน 'ลง' ได้ดีแค่ไหน (0.5 = เดา, 1 = สมบูรณ์แบบ, <0.5 = แย่กว่าเดา)
    Brier : ความคลาดเคลื่อนของความน่าจะเป็น (ยิ่งต่ำยิ่งดี)
    BSS   : Brier skill score = 1 - Brier/Brier ของเส้นฐาน (>0 ดีกว่าใช้สัดส่วนขึ้นในอดีตคงที่)
    Acc   : ทายถูกกี่ % (ทาย 'ขึ้น' ถ้า p >= 0.5) ต้องเทียบกับ 'ทายขึ้นตลอด'
    F1    : สมดุลของ precision/recall ของการทายว่า 'ขึ้น'"""
    y, p = df["y"].to_numpy(), df["p"].to_numpy()
    brier, brier_base = brier_score_loss(y, p), brier_score_loss(y, df["base"].to_numpy())
    return dict(n=len(y), up_rate=y.mean(), AUC=roc_auc_score(y, p), Brier=brier,
                BSS=1 - brier / brier_base, Acc=accuracy_score(y, p >= 0.5), F1=f1_score(y, p >= 0.5))


def boot_auc(y, p, block, rng):
    """ช่วงความเชื่อมั่น 95% ของ AUC ด้วย block bootstrap
    (สุ่มเลือก 'ก้อนวันที่ติดกัน' แทนสุ่มทีละวัน เพราะ label ของวันใกล้กันซ้อนทับกัน)
    ส่งคืน: (ขอบล่าง, ขอบบน, สัดส่วนรอบที่ AUC <= 0.5)"""
    n = len(y)
    nb = int(np.ceil(n / block))
    aucs = []
    for _ in range(N_BOOT):
        st = rng.integers(0, n - block + 1, nb)
        ix = (st[:, None] + np.arange(block)).ravel()[:n]
        if y[ix].min() == y[ix].max():
            continue
        aucs.append(roc_auc_score(y[ix], p[ix]))
    aucs = np.array(aucs)
    return np.percentile(aucs, 2.5), np.percentile(aucs, 97.5), (aucs <= 0.5).mean()



# ------------------------------------------------------------
# 6. รันทุกโมเดลทั้งวิธี A และ B แล้วพิมพ์ตารางผล
rng = np.random.default_rng(SEED)
HORIZONS = {
    "A": dict(h=H_A, ycol="y_A", mask=is_month_end, block=6, label="Method A: 21d, monthly decision"),
    "B": dict(h=H_B, ycol="y_B", mask=np.ones(len(D), bool), block=20, label="Method B: 5d, daily decision"),
}
preds = {}
t0 = time.time()
for key, cfg in HORIZONS.items():
    rows, preds[key] = [], {}
    mask = pd.Series(cfg["mask"], index=D.index)     # A: เก็บเฉพาะวันสิ้นเดือน, B: เก็บทุกวัน
    for sname, feats in feature_sets.items():
        pr = walk_forward(feats, cfg["ycol"], cfg["h"])          # <- แบ่งเทรน/เทส + ฝึก + ทำนาย (ส่วน 4)
        pr = pr[mask.reindex(pr.index).to_numpy()]
        preds[key][sname] = pr
        m = evaluate(pr)                                         # <- วัดผล (ส่วน 5)
        lo, hi, p_le = boot_auc(pr["y"].to_numpy(), pr["p"].to_numpy(), cfg["block"], rng)
        rows.append(dict(model=f"Logit[{sname}]", **m, AUC_lo=lo, AUC_hi=hi, P_auc_le_half=p_le))

    # เส้นฐานเทียบ (ใช้แถวเดียวกับโมเดล)
    ref = preds[key][list(feature_sets)[0]]
    mom = D.loc[ref.index, "sma200_gap"].to_numpy()
    rows.append(dict(model="Momentum rule (SMA200 gap)", n=len(ref), up_rate=ref["y"].mean(),
                     AUC=roc_auc_score(ref["y"], mom), Acc=accuracy_score(ref["y"], mom > 0)))   # กฎ: เหนือ SMA200 = ทายขึ้น
    rows.append(dict(model="Always 'up'", n=len(ref), up_rate=ref["y"].mean(), AUC=0.5, BSS=0.0,
                     Acc=ref["y"].mean()))                                                       # ทายขึ้นตลอด

    # ตรวจความถูกต้อง: ใส่ตัวโกงเข้าไป ต้องได้ AUC สูงมาก
    leak = walk_forward(price_f + [f"LEAK_{key}"], cfg["ycol"], cfg["h"])
    leak = leak[mask.reindex(leak.index).to_numpy()]
    rows.append(dict(model="SANITY: intentional leak", n=len(leak), up_rate=leak["y"].mean(),
                     AUC=roc_auc_score(leak["y"], leak["p"])))
    cfg["table"] = pd.DataFrame(rows).set_index("model")
    print(f"\n=== {cfg['label']} ===  (walk-forward, test {test_years[0]}-{test_years[-1]}, "
          f"{time.time() - t0:.0f}s)")
    print(cfg["table"].round(4).to_string())
print("\nAUC 0.5 = no skill. Acc must be compared with the 'Always up' row. "
      "BSS>0 means better calibrated than the training base rate.")
print("AUC_lo/hi = 95% block-bootstrap CI; P_auc_le_half = share of bootstrap AUCs <= 0.5.")



# ------------------------------------------------------------
# 7. ผลแยกตามช่วงตลาด + กราฟ
REGIMES = [("2004-07", "2004-01-01", "2007-12-31"), ("2008-09 GFC", "2008-01-01", "2009-12-31"),
           ("2010-19", "2010-01-01", "2019-12-31"), ("2020-21 COVID", "2020-01-01", "2021-12-31"),
           ("2022-23", "2022-01-01", "2023-12-31"), ("2024-26", "2024-01-01", "2026-12-31")]
full = list(feature_sets)[-1]        # ใช้โมเดลที่มีตัวแปรครบ
reg_rows = []
for key in HORIZONS:
    pr = preds[key][full]
    for rname, a, b in REGIMES:
        s = pr.loc[a:b]
        if len(s) > 10 and s["y"].nunique() == 2:
            reg_rows.append(dict(method=key, regime=rname, n=len(s), up_rate=s["y"].mean(),
                                 AUC=roc_auc_score(s["y"], s["p"]), Acc=accuracy_score(s["y"], s["p"] >= 0.5)))
reg = pd.DataFrame(reg_rows)
print(f"\n=== By market regime, model Logit[{full}] ===")
print(reg.round(3).to_string(index=False))

# กราฟบน: calibration (ที่โมเดลบอกว่าขึ้น x% ตรงกับความจริงไหม, เส้นประ = สมบูรณ์แบบ)
# กราฟล่าง: AUC แยกตามช่วงตลาด (เส้นดำ = 0.5 = เดา)
fig, ax = plt.subplots(2, 2, figsize=(12, 9))
for j, key in enumerate(HORIZONS):
    pr = preds[key][full]
    fr, mp = calibration_curve(pr["y"], pr["p"], n_bins=5 if key == "A" else 8, strategy="quantile")
    ax[0, j].plot([0, 1], [0, 1], "k--", label="perfect")
    ax[0, j].plot(mp, fr, "o-", label="model")
    ax[0, j].set_title(f"Calibration, method {key}")
    ax[0, j].set_xlabel("predicted P(up)")
    ax[0, j].set_ylabel("actual share up")
    ax[0, j].legend()
    ax[0, j].grid(True)
    r = reg[reg.method == key]
    ax[1, j].bar(r["regime"], r["AUC"])
    ax[1, j].axhline(0.5, color="k", lw=0.8)
    ax[1, j].set_ylim(0.3, 0.8)
    ax[1, j].set_title(f"AUC by regime, method {key}")
    ax[1, j].tick_params(axis="x", rotation=30)
    ax[1, j].grid(True, axis="y")
plt.tight_layout()
show()



# ------------------------------------------------------------
# 8. บันทึกความน่าจะเป็นที่ทำนายนอกตัวอย่าง (ไว้ใช้ backtest วิธี A และ B ในขั้นถัดไป)
for key in HORIZONS:
    out = pd.DataFrame({f"p_{s}": preds[key][s]["p"] for s in feature_sets})
    ref = preds[key][list(feature_sets)[0]]
    out["y"], out["fwd"], out["base"] = ref["y"], ref["fwd"], ref["base"]
    out.index.name = "date"
    out.to_csv(OUT / f"predictions_{key}.csv")
    print(f"[saved] {(OUT / f'predictions_{key}.csv').resolve()}")