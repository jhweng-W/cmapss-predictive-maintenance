"""
CMAPSS 测试集验证 — XGBoost 178特征
"""
import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score

# ── 加载 ─────────────────────────────────────────────────────────────
df = pd.read_csv(r"output/cmapss_features_v4.csv")
feature_cols = [c for c in df.columns
                if c not in ("unit_nr", "window_end_cycle", "RUL")]

train_eng, test_eng = range(1, 201), range(201, 250)
mask_tr = df["unit_nr"].isin(train_eng).values
mask_te = df["unit_nr"].isin(test_eng).values

X_tr, y_tr = df.loc[mask_tr, feature_cols].values, df.loc[mask_tr, "RUL"].values
X_te, y_te = df.loc[mask_te, feature_cols].values, df.loc[mask_te, "RUL"].values
groups_tr = df.loc[mask_tr, "unit_nr"].values
print(f"训练集: {X_tr.shape[0]} 窗口, {len(set(groups_tr))} 台发动机")
print(f"测试集: {X_te.shape[0]} 窗口, {len(set(df.loc[mask_te, 'unit_nr']))} 台发动机")
print(f"特征数: {len(feature_cols)}")
print(f"测试RUL范围: [{y_te.min()}, {y_te.max()}]")

# ── 训练 ─────────────────────────────────────────────────────────────
model = XGBRegressor(
    n_estimators=100, max_depth=6, learning_rate=0.1,
    random_state=42, n_jobs=-1, verbosity=0
)
model.fit(X_tr, y_tr)
pred = model.predict(X_te)

# ── 评估 ─────────────────────────────────────────────────────────────
rmse = root_mean_squared_error(y_te, pred)
mae  = mean_absolute_error(y_te, pred)
r2   = r2_score(y_te, pred)
residuals = y_te - pred

print(f"\n{'='*50}")
print(f"测试集评估结果")
print(f"{'='*50}")
print(f"  RMSE:     {rmse:.2f} cycles")
print(f"  MAE:      {mae:.2f} cycles")
print(f"  R²:       {r2:.4f}")
print(f"  残差均值: {residuals.mean():.2f}")
print(f"  残差标准差: {residuals.std():.2f}")

# ── 分段 ─────────────────────────────────────────────────────────────
print(f"\n{'='*50}")
print(f"分段 RMSE")
print(f"{'='*50}")
for lo, hi in [(0, 30), (30, 60), (60, 120), (120, 250), (250, 600)]:
    m = (y_te >= lo) & (y_te < hi)
    r = root_mean_squared_error(y_te[m], pred[m])
    mean_err = (y_te[m] - pred[m]).mean()
    print(f"  RUL [{lo:3d},{hi:3d})  n={m.sum():5d}  RMSE={r:7.2f}  偏倚={mean_err:+6.2f}")

# ── 发动机级别 RMSE ──────────────────────────────────────────────────
test_units = sorted(set(df.loc[mask_te, "unit_nr"]))
unit_rmse = []
for u in test_units:
    m_u = (df.loc[mask_te, "unit_nr"] == u).values
    if m_u.sum() > 0:
        unit_rmse.append(root_mean_squared_error(y_te[m_u], pred[m_u]))

print(f"\n{'='*50}")
print(f"49台发动机级别 RMSE")
print(f"{'='*50}")
print(f"  均值: {np.mean(unit_rmse):.2f}")
print(f"  中位数: {np.median(unit_rmse):.2f}")
print(f"  最小: {np.min(unit_rmse):.2f}")
print(f"  最大: {np.max(unit_rmse):.2f}")
print(f"  标准差: {np.std(unit_rmse, ddof=1):.2f}")

# 找出最差/最好的发动机
worst_idx = np.argmax(unit_rmse)
best_idx = np.argmin(unit_rmse)
print(f"\n  最差发动机 #{test_units[worst_idx]}: RMSE={unit_rmse[worst_idx]:.2f}")
print(f"  最好发动机 #{test_units[best_idx]}: RMSE={unit_rmse[best_idx]:.2f}")

# ── 模型对比快照 ─────────────────────────────────────────────────────
print(f"\n{'='*50}")
print(f"模型演进")
print(f"{'='*50}")
print(f"  RF  60特征:     59.36")
print(f"  RF  178特征:    55.72")
print(f"  XGB 178特征:    {rmse:.2f}  ← 当前")
print(f"  累计改善:       {(59.36-rmse):.2f} cycles ({(59.36-rmse)/59.36*100:.1f}%)")

print("\n[DONE]")
