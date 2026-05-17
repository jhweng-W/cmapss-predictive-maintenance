"""
CMAPSS 特征对比：v1(60: mean/std/slope) vs v3(140: +diff/+crest/+skew/+kurt)
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error, mean_absolute_error

# ── 1. 加载数据 ──────────────────────────────────────────────────────
df_v1 = pd.read_csv(r"C:\Users\86166\Downloads\cmapss_features.csv")
df_v3 = pd.read_csv(r"C:\Users\86166\Downloads\cmapss_features_v3.csv")

def get_feature_cols(df):
    return [c for c in df.columns if c not in ("unit_nr", "window_end_cycle", "RUL")]

cols_v1, cols_v3 = get_feature_cols(df_v1), get_feature_cols(df_v3)

# 拆出新增的4类特征
for tag, label in [("_crest", "峰值因子"), ("_skew", "偏度"), ("_kurt", "峰度"), ("_diff", "半窗差值")]:
    cnt = sum(1 for c in cols_v3 if c.endswith(tag))
    print(f"  {label}: {cnt} 个")

print(f"\n  v1 总特征: {len(cols_v1)}")
print(f"  v3 总特征: {len(cols_v3)}")

# ── 2. 训练/测试划分 ─────────────────────────────────────────────────
train_eng = range(1, 201)
test_eng  = range(201, 250)

mask_tr = df_v3["unit_nr"].isin(train_eng).values
mask_te = df_v3["unit_nr"].isin(test_eng).values

X_tr_v1, y_tr = df_v1.loc[mask_tr, cols_v1].values, df_v1.loc[mask_tr, "RUL"].values
X_te_v1, y_te = df_v1.loc[mask_te, cols_v1].values, df_v1.loc[mask_te, "RUL"].values

X_tr_v3 = df_v3.loc[mask_tr, cols_v3].values
X_te_v3 = df_v3.loc[mask_te, cols_v3].values

print(f"\n训练: {X_tr_v1.shape[0]} 窗口, 测试: {X_te_v1.shape[0]} 窗口")

# ── 3. 训练两个模型 ──────────────────────────────────────────────────
rf_v1 = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_v1.fit(X_tr_v1, y_tr)
pred_v1 = rf_v1.predict(X_te_v1)
rmse_v1 = root_mean_squared_error(y_te, pred_v1)

rf_v3 = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_v3.fit(X_tr_v3, y_tr)
pred_v3 = rf_v3.predict(X_te_v3)
rmse_v3 = root_mean_squared_error(y_te, pred_v3)

# ── 4. 总体对比 ──────────────────────────────────────────────────────
imp_delta = rmse_v1 - rmse_v3
print(f"\n{'='*55}")
print(f"{'':<20} {'v1 (60列)':<14} {'v3 (140列)':<14} {'变化'}")
print(f"{'='*55}")
print(f"{'RMSE':<20} {rmse_v1:<14.2f} {rmse_v3:<14.2f} {'-' if imp_delta>0 else '+'}{abs(imp_delta):.2f}  ({imp_delta/rmse_v1*100:+.2f}%)")

# 分段
for lo, hi in [(0, 30), (30, 120), (120, 250), (250, 600)]:
    m = (y_te >= lo) & (y_te < hi)
    r1 = root_mean_squared_error(y_te[m], pred_v1[m])
    r3 = root_mean_squared_error(y_te[m], pred_v3[m])
    d  = r1 - r3
    print(f"{f'RUL [{lo:3d},{hi:3d})':<20} {r1:<14.2f} {r3:<14.2f} {'-' if d>0 else '+'}{abs(d):.2f}")

# ── 5. 新特征类别的总重要性 ──────────────────────────────────────────
imp = rf_v3.feature_importances_
tag_imp = {}
for i, c in enumerate(cols_v3):
    for tag in ["_crest", "_skew", "_kurt", "_diff", "_mean", "_std", "_slope"]:
        if c.endswith(tag):
            tag_imp[tag] = tag_imp.get(tag, 0) + imp[i]
            break

print(f"\n按特征类别聚合的重要性:")
for tag, val in sorted(tag_imp.items(), key=lambda x: x[1], reverse=True):
    pct = val * 100
    label = {"_mean":"均值","_std":"标准差","_slope":"斜率","_diff":"半窗差值",
             "_crest":"峰值因子","_skew":"偏度","_kurt":"峰度"}[tag]
    print(f"  {label:<8}  {pct:5.1f}%")

# ── 6. 新特征类别中 Top5 单特征 ──────────────────────────────────────
for tag, label in [("_crest","峰值因子"), ("_skew","偏度"), ("_kurt","峰度")]:
    top5 = sorted([(imp[i], c) for i, c in enumerate(cols_v3) if c.endswith(tag)], reverse=True)[:5]
    print(f"\n{label} Top5:")
    for rank, (v, name) in enumerate(top5, 1):
        print(f"  {rank}. {v:.4f}  {name}")

print("\n[DONE]")
