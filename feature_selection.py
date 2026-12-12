# 0. ภาพรวม + ตั้งค่า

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
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)

TICKER = "SPY"
START = "1995-01-01"
USE_GOLD = False
H_A, H_B = 21, 5
MIN_TRAIN_YEARS = 8
LOGIT_C = 0.1

OUT = Path("figures_diag")
OUT.mkdir(exist_ok=True)
_n = 0


def show():
    global _n
    if SAVE_FIGS:
        _n += 1
        f = OUT / f"diag_{_n:02d}.png"
        plt.savefig(f, dpi=130, bbox_inches="tight")
        plt.close("all")
        print(f"[saved] {f.resolve()}", flush=True)
    else:
        plt.show()



#------------------------------------------------------------
# 1. โหลดข้อมูล (เหมือนสคริปต์โมเดล)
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
gold = aligned("GC=F") if USE_GOLD else None
y10 = None if y10 is None else y10.where(y10 <= 20, y10 / 10)
y3m = None if y3m is None else y3m.where(y3m <= 20, y3m / 10)



#------------------------------------------------------------
# 2. ตัวแปร X (เหมือนสคริปต์โมเดลทุกประการ) และกลุ่มของตัวแปร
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
groups = {"price": list(F.columns)}
if vix is not None:
    lvix = np.log(vix)
    F["vix_log"], F["vix_chg_5"] = lvix, lvix.diff(5)
    F["vix_z"] = (lvix - lvix.rolling(252).mean()) / lvix.rolling(252).std()
    groups["vix"] = ["vix_log", "vix_chg_5", "vix_z"]
if y10 is not None:
    F["y10"], F["y10_chg_21"] = y10, y10.diff(21)
    groups["rates"] = ["y10", "y10_chg_21"]
    if y3m is not None:
        F["slope_10y_3m"] = y10 - y3m
        groups["rates"].append("slope_10y_3m")
if dxy is not None:
    F["dxy_ret_21"], F["dxy_ret_63"] = np.log(dxy).diff(21), np.log(dxy).diff(63)
    groups["dollar"] = ["dxy_ret_21", "dxy_ret_63"]
if gold is not None:
    F["gold_ret_21"], F["gold_ret_63"] = np.log(gold).diff(21), np.log(gold).diff(63)
    groups["gold"] = ["gold_ret_21", "gold_ret_63"]
all_feats = [f for cols in groups.values() for f in cols]
group_of = {f: g for g, cols in groups.items() for f in cols}



#------------------------------------------------------------
# 3. คำตอบ y (ซื้อที่ Open วัน t+1 ถือถึง Close วัน t+h แล้วกำไรไหม)
def forward(h):
    fwd = c.shift(-h) / o.shift(-1) - 1
    return fwd, (fwd > 0).astype(float).where(fwd.notna())


fwd_A, y_A = forward(H_A)
fwd_B, y_B = forward(H_B)
D = F.copy()
D["fwd_A"], D["y_A"], D["fwd_B"], D["y_B"] = fwd_A, y_A, fwd_B, y_B
D = D.dropna(subset=all_feats)
test_years = [y for y in sorted(set(D.index.year)) if (D.index.year < y).sum() >= MIN_TRAIN_YEARS * 252]



#------------------------------------------------------------
# 4. ดูหน้าตาตาราง (df.head)
print("=" * 100)
print("4.1 ข้อมูลดิบ SPY (ราคาปรับปันผลแล้ว) 5 วันแรก")
print(spy.head().round(3))

print("\n4.2 ตารางที่ใช้ทำโมเดล D: 1 แถว = 1 วัน (แสดงสลับแถว/คอลัมน์ให้อ่านง่าย: แถว=ตัวแปร, คอลัมน์=วันที่)")
print(D.head().T.round(4))

print(f"\n4.3 ขนาดตาราง: {D.shape[0]} แถว x {D.shape[1]} คอลัมน์ "
      f"(ตัวแปร X {len(all_feats)} ตัว + fwd_A, y_A, fwd_B, y_B)")
print(f"    วันที่ {D.index[0]:%Y-%m-%d} -> {D.index[-1]:%Y-%m-%d}")
print("    แถวสุดท้ายของ y_A / y_B เป็น NaN เพราะอนาคตยังมาไม่ถึง:")
print(D[["fwd_A", "y_A", "fwd_B", "y_B"]].tail(3).round(4))

print("\n4.4 ค่าสถิติของตัวแปรแต่ละตัว")
print(D[all_feats].describe().T[["mean", "std", "min", "max"]].round(4))
D.head(20).to_csv(OUT / "D_head20.csv")
print(f"\n[saved] {(OUT / 'D_head20.csv').resolve()}  (20 แถวแรก เปิดดูใน Excel ได้)")



#------------------------------------------------------------
# 5. ตัวแปรคู่ไหนซ้ำซ้อนกัน (correlation ทั้งช่วงข้อมูล: ใช้ดูความซ้ำซ้อนเท่านั้น)
corr = D[all_feats].corr()
pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(all_feats) for b in all_feats[i + 1:]
         if abs(corr.loc[a, b]) >= 0.8]
pairs.sort(key=lambda t: -abs(t[2]))
print("\n" + "=" * 100)
print(f"5. ตัวแปรคู่ที่ |correlation| >= 0.8 (ซ้ำซ้อนมาก, {len(pairs)} คู่)")
for a, b, r in pairs:
    print(f"   {a:14s} {b:14s} {r:+.2f}")

fig, ax = plt.subplots(figsize=(10, 8.5))
im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(all_feats)))
ax.set_xticklabels(all_feats, rotation=90)
ax.set_yticks(range(len(all_feats)))
ax.set_yticklabels(all_feats)
ax.set_title("Correlation between features")
plt.colorbar(im)
plt.tight_layout()
show()



#------------------------------------------------------------
# 6. ตัวแปรเดี่ยวๆ ทายขึ้น/ลงได้ไหม: AUC รวมทั้งช่วงทดสอบ + เทียบกับ "ค่าที่เกิดจากโชค"
# AUC > 0.5 = ตัวแปรสูง -> มักขึ้น | AUC < 0.5 = ตัวแปรสูง -> มักลง | 0.5 = ไม่เกี่ยว (ยังไม่มีการเทรนโมเดล)
#
# ข้อควรระวัง (สำคัญ): ตัวแปรเกือบทุกตัว "ขยับช้า" และ label ซ้อนทับกัน ถ้าคำนวณ AUC แยกทีละปี
# จะเอนเอียงลงต่ำกว่า 0.5 เองแม้ข้อมูลเป็น random walk ล้วน (ผมทดลองแล้วได้ราว 0.37)
# จึง "ไม่ใช้ AUC รายปี" แต่ใช้ AUC รวมทั้งช่วงทดสอบ แล้วเทียบกับ null ที่สร้างจากการเลื่อน label
# (ขยับ label ไปจากวันจริงอย่างน้อย 1 ปีแบบวนรอบ: คงความซ้อนทับและแนวโน้มไว้ แต่ทำลายความสัมพันธ์จริง)
from scipy.stats import rankdata

N_SHIFTS = 1000
SPLIT = pd.Timestamp("2015-01-01")


def pooled_auc_with_null(ycol, seed=0):
    rows = D[D.index.year.isin(test_years) & D[ycol].notna()]
    y = rows[ycol].to_numpy().astype(int)
    n = len(y)
    rng = np.random.default_rng(seed)
    shifts = rng.integers(252, n - 252, N_SHIFTS)
    Y = np.stack([np.roll(y, sh) for sh in shifts])            # label ที่ถูกเลื่อน (N_SHIFTS x n)
    n1 = Y.sum(axis=1)
    n0 = n - n1
    first = rows.index < SPLIT
    res = []
    for f in all_feats:
        x = rows[f].to_numpy()
        r = rankdata(x)
        obs = roc_auc_score(y, x)
        null = (Y @ r - n1 * (n1 + 1) / 2) / (n1 * n0)         # AUC เมื่อ label ไม่เกี่ยวกับตัวแปรเลย
        center = null.mean()
        p = (1 + (np.abs(null - center) >= abs(obs - center)).sum()) / (N_SHIFTS + 1)
        res.append(dict(feature=f, group=group_of[f], AUC_all=obs,
                        AUC_2004_14=roc_auc_score(y[first], x[first]),
                        AUC_2015_26=roc_auc_score(y[~first], x[~first]),
                        null_lo=np.percentile(null, 2.5), null_hi=np.percentile(null, 97.5),
                        p_value=p, p_bonferroni=min(1.0, p * len(all_feats))))
    out = pd.DataFrame(res).set_index("feature")
    out["same_side_both_halves"] = ((out["AUC_2004_14"] - 0.5) * (out["AUC_2015_26"] - 0.5)) > 0
    return out.sort_values("p_value")


UNI = {"A": pooled_auc_with_null("y_A"), "B": pooled_auc_with_null("y_B")}
print("\n" + "=" * 100)
print("6. AUC รายตัวแปร รวมทั้งช่วงทดสอบ (เรียงตาม p-value น้อย -> มาก)")
for key, T in UNI.items():
    T.to_csv(OUT / f"feature_auc_{key}.csv")
    print(f"\n--- วิธี {key} ({'21 วัน' if key == 'A' else '5 วัน'}) ---")
    print(T.round(3).to_string())
print("\nวิธีอ่าน: null_lo/null_hi = ช่วง 95% ของ AUC ที่เกิดจากโชค ถ้า AUC_all อยู่ในช่วงนี้ = แยกจากโชคไม่ได้")
print("          p_bonferroni = p x 21 (ทดสอบ 21 ตัวพร้อมกัน บางตัวจะผ่านเองโดยบังเอิญ ควรดูคอลัมน์นี้)")
print("          same_side_both_halves = ครึ่งแรก/ครึ่งหลังของช่วงทดสอบอยู่ฝั่งเดียวกันของ 0.5 ไหม (ความเสถียร)")

fig, ax = plt.subplots(1, 2, figsize=(14, 8))
for a_, (key, T) in zip(ax, UNI.items()):
    T = T.iloc[::-1]
    ypos = np.arange(len(T))
    a_.hlines(ypos, T["null_lo"], T["null_hi"], color="gray", lw=6, alpha=0.4, label="95% จากโชค")
    a_.plot(T["AUC_all"], ypos, "o", color="C3", label="AUC จริง")
    a_.axvline(0.5, color="k", lw=0.8)
    a_.set_yticks(ypos)
    a_.set_yticklabels(T.index)
    a_.set_title(f"Univariate AUC (pooled), method {key}")
    a_.legend()
    a_.grid(True, axis="x")
plt.tight_layout()
show()



#------------------------------------------------------------
# 7. น้ำหนัก (coefficient) ของ Logistic แต่ละปี: เปลี่ยนเครื่องหมายไหม
# เทรนด้วยข้อมูลก่อนปีทดสอบ (ตัดท้าย h แถว เหมือนสคริปต์โมเดล) ตัวแปรถูก standardize แล้ว
# จึงเทียบขนาดระหว่างตัวแปรได้: coef บวก = ตัวแปรสูงดัน P(ขึ้น) ให้สูง, ลบ = ดันให้ต่ำ
def coef_table(ycol, h):
    out = {}
    for yr in test_years:
        test = D[(D.index.year == yr) & D[ycol].notna()]
        k = D.index.get_loc(test.index[0]) - h
        train = D.iloc[:k]
        train = train[train[ycol].notna()]
        model = make_pipeline(StandardScaler(), LogisticRegression(C=LOGIT_C, max_iter=1000))
        model.fit(train[all_feats], train[ycol])
        out[yr] = model[-1].coef_[0]
    return pd.DataFrame(out, index=all_feats)


COEF_T = {"A": coef_table("y_A", H_A), "B": coef_table("y_B", H_B)}
print("\n" + "=" * 100)
print("7. สัมประสิทธิ์ Logistic ข้ามปีทดสอบ (ตัวแปรที่แปลงสเกลแล้ว)")
for key, T in COEF_T.items():
    med_sign = np.sign(T.median(axis=1))
    flip = (np.sign(T).mul(med_sign, axis=0) < 0).mean(axis=1)
    summ = pd.DataFrame({"group": [group_of[f] for f in T.index], "mean_coef": T.mean(axis=1),
                         "std_coef": T.std(axis=1), "sign_flip_rate": flip}, index=T.index)
    summ = summ.reindex(summ["mean_coef"].abs().sort_values(ascending=False).index)
    summ.to_csv(OUT / f"coef_summary_{key}.csv")
    print(f"\n--- วิธี {key} ---")
    print(summ.round(3).to_string())
print("\nวิธีอ่าน: sign_flip_rate = สัดส่วนปีที่เครื่องหมายสวนกับเครื่องหมายส่วนใหญ่ (0 = นิ่ง, ~0.5 = สลับมั่ว)")
print("          ถ้า std_coef ใหญ่กว่า |mean_coef| มาก แปลว่าโมเดลเรียนความสัมพันธ์ที่ไม่คงที่")

fig, ax = plt.subplots(1, 2, figsize=(15, 8))
for a, (key, T) in zip(ax, COEF_T.items()):
    lim = np.nanpercentile(np.abs(T.values), 98)
    im = a.imshow(T.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    a.set_yticks(range(len(T.index)))
    a.set_yticklabels(T.index)
    a.set_xticks(range(0, T.shape[1], 2))
    a.set_xticklabels(T.columns[::2], rotation=90)
    a.set_title(f"Logistic coefficient by test year, method {key}")
    plt.colorbar(im, ax=a)
plt.tight_layout()
show()