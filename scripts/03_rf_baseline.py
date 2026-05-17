"""
CMAPSS FD001 建模
- 按发动机编号划分训练/测试集（避免数据泄露）
- 随机森林基线模型
- RMSE评估 + 低寿命区间分析
- 特征重要性 Top15
- 残差分析散点图
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error, r2_score, mean_absolute_error

# ── 1. 加载特征 ──────────────────────────────────────────────────────
feature_df = pd.read_csv(r"output/cmapss_features_v4.csv")
print(f"数据: {feature_df.shape[0]} 行 × {feature_df.shape[1]} 列")

# ── 2. 按发动机编号划分 ──────────────────────────────────────────────
train_engines = range(1, 201)   # 1~200
test_engines = range(201, 250)  # 201~249

train_df = feature_df[feature_df["unit_nr"].isin(train_engines)].copy()
test_df  = feature_df[feature_df["unit_nr"].isin(test_engines)].copy()

feature_cols = [c for c in feature_df.columns
                if c not in ("unit_nr", "window_end_cycle", "RUL")]

X_train, y_train = train_df[feature_cols].values, train_df["RUL"].values
X_test,  y_test  = test_df[feature_cols].values,  test_df["RUL"].values

print(f"训练集: {X_train.shape[0]} 窗口, {X_train.shape[1]} 特征, "
      f"{train_df['unit_nr'].nunique()} 台发动机")
print(f"测试集: {X_test.shape[0]} 窗口, {X_test.shape[1]} 特征, "
      f"{test_df['unit_nr'].nunique()} 台发动机")
print(f"RUL范围 — 训练: [{y_train.min()}, {y_train.max()}], "
      f"测试: [{y_test.min()}, {y_test.max()}]")

# ── 3. 随机森林训练 ──────────────────────────────────────────────────
rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
    max_features="sqrt"
)
rf.fit(X_train, y_train)
print("\n训练完成")

# ── 4. 预测与评估 ────────────────────────────────────────────────────
y_pred = rf.predict(X_test)

rmse_all = root_mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print(f"\n{'='*50}")
print(f"测试集整体评估")
print(f"{'='*50}")
print(f"RMSE: {rmse_all:.2f}  cycles")
print(f"MAE:  {mae:.2f}  cycles")
print(f"R²:   {r2:.4f}")

# RUL < 30 低寿命区间分析
mask_low = y_test < 30
n_low = mask_low.sum()
rmse_low = root_mean_squared_error(y_test[mask_low], y_pred[mask_low])
mae_low = mean_absolute_error(y_test[mask_low], y_pred[mask_low])

print(f"\n{'='*50}")
print(f"低寿命区间 (RUL < 30) 评估  —  {n_low} 个样本")
print(f"{'='*50}")
print(f"RMSE: {rmse_low:.2f}  cycles")
print(f"MAE:  {mae_low:.2f}  cycles")

# 分段RMSE
bins = [(0, 30), (30, 60), (60, 120), (120, 250), (250, 600)]
print(f"\n分段RMSE:")
for lo, hi in bins:
    mask = (y_test >= lo) & (y_test < hi)
    n = mask.sum()
    if n > 0:
        seg_rmse = root_mean_squared_error(y_test[mask], y_pred[mask])
        print(f"  RUL [{lo:3d}, {hi:3d}): n={n:5d}, RMSE={seg_rmse:.2f}")

# ── 5. 特征重要性 Top 15 ─────────────────────────────────────────────
importances = rf.feature_importances_
indices = np.argsort(importances)[::-1]

print(f"\n{'='*50}")
print(f"特征重要性 Top 15")
print(f"{'='*50}")
for rank, idx in enumerate(indices[:15], 1):
    name = feature_cols[idx]
    imp = importances[idx]
    # 解析传感器和统计量
    if name.endswith("_mean"):
        sensor, stat = name[:-5], "均值"
    elif name.endswith("_std"):
        sensor, stat = name[:-4], "标准差"
    elif name.endswith("_slope"):
        sensor, stat = name[:-6], "趋势斜率"
    else:
        sensor, stat = name, "?"
    print(f"  {rank:2d}. {imp:.4f}  {name}")

# 按传感器聚合重要性
sensor_imp = {}
for i, col in enumerate(feature_cols):
    for suffix, tag in [("_mean", ""), ("_std", ""), ("_slope", "")]:
        if col.endswith(suffix):
            sensor = col[:-len(suffix)]
            break
    sensor_imp[sensor] = sensor_imp.get(sensor, 0) + importances[i]

sensor_imp_sorted = sorted(sensor_imp.items(), key=lambda x: x[1], reverse=True)
print(f"\n按传感器聚合的重要性 Top 10:")
for rank, (sensor, imp_sum) in enumerate(sensor_imp_sorted[:10], 1):
    print(f"  {rank:2d}. {imp_sum:.4f}  {sensor}")

# 按统计量聚合
stat_imp = {"mean": 0, "std": 0, "slope": 0}
for i, col in enumerate(feature_cols):
    if col.endswith("_mean"):
        stat_imp["mean"] += importances[i]
    elif col.endswith("_std"):
        stat_imp["std"] += importances[i]
    elif col.endswith("_slope"):
        stat_imp["slope"] += importances[i]
print(f"\n按统计量类型聚合:")
for stat, imp_sum in sorted(stat_imp.items(), key=lambda x: x[1], reverse=True):
    print(f"  {stat}: {imp_sum:.4f}")

# ── 6. 残差分析图 ─────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

# (a) 预测值 vs 真实值
ax = axes[0]
ax.scatter(y_test, y_pred, alpha=0.3, s=6, color="steelblue")
ax.plot([0, y_test.max()], [0, y_test.max()], "r--", linewidth=1)
ax.set_xlabel("True RUL")
ax.set_ylabel("Predicted RUL")
ax.set_title("Predicted vs True RUL")
ax.text(0.95, 0.08, f"RMSE={rmse_all:.1f}\nR²={r2:.3f}",
        transform=ax.transAxes, ha="right", fontsize=9,
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

# (b) 残差 vs 真实值
ax = axes[1]
residuals = y_test - y_pred
ax.scatter(y_test, residuals, alpha=0.3, s=6, color="coral")
ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
ax.set_xlabel("True RUL")
ax.set_ylabel("Residual (True - Pred)")
ax.set_title("Residuals vs True RUL")

# 残差分区间统计
for lo, hi in [(0, 30), (30, 120), (120, 250), (250, 600)]:
    mask = (y_test >= lo) & (y_test < hi)
    if mask.sum() > 10:
        mean_res = residuals[mask].mean()
        ax.axvline(lo, color="gray", linewidth=0.3, alpha=0.5)
        ax.axhline(mean_res, xmin=(lo)/(y_test.max())*0.95, xmax=(hi)/(y_test.max())*1.01,
                   color="red", linewidth=1.2, linestyle="-",
                   label=f"mean res RUL{lo}-{hi}: {mean_res:.2f}" if lo == 0 else None)

ax.legend(fontsize=7)

# (c) 残差分布直方图
ax = axes[2]
ax.hist(residuals, bins=60, color="steelblue", edgecolor="white", alpha=0.8)
ax.axvline(0, color="red", linewidth=1, linestyle="--")
ax.set_xlabel("Residual (True - Pred)")
ax.set_ylabel("Frequency")
ax.set_title(f"Residual Distribution (mean={residuals.mean():.2f}, std={residuals.std():.2f})")

plt.tight_layout()
fig.savefig(r"output/cmapss_rf_analysis.png", dpi=150, bbox_inches="tight")
print(f"\n图片已保存: output/cmapss_rf_analysis.png")
print("[DONE]")
