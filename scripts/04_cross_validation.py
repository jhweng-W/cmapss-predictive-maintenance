"""
CMAPSS FD001 GroupKFold 交叉验证
- 按 unit_nr 分组，5折
- 随机森林 n_estimators=100
- 对比 hold-out RMSE=57.90
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import root_mean_squared_error

# ── 1. 加载数据 ──────────────────────────────────────────────────────
feature_df = pd.read_csv(r"output/cmapss_features_v4.csv")

feature_cols = [c for c in feature_df.columns
                if c not in ("unit_nr", "window_end_cycle", "RUL")]

X = feature_df[feature_cols].values
y = feature_df["RUL"].values
groups = feature_df["unit_nr"].values

print(f"数据集: {X.shape[0]} 窗口 × {X.shape[1]} 特征")
print(f"发动机: {feature_df['unit_nr'].nunique()} 台")

# ── 2. GroupKFold ────────────────────────────────────────────────────
gkf = GroupKFold(n_splits=5)
holdout_rmse = 57.90

rmse_list = []
fold_info = []

for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups), 1):
    X_tr, X_te = X[train_idx], X[test_idx]
    y_tr, y_te = y[train_idx], y[test_idx]
    grp_tr = set(groups[train_idx])
    grp_te = set(groups[test_idx])

    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    y_pred = rf.predict(X_te)
    rmse = root_mean_squared_error(y_te, y_pred)

    rmse_list.append(rmse)
    fold_info.append({
        "fold": fold,
        "train_engines": len(grp_tr),
        "test_engines": len(grp_te),
        "train_windows": len(train_idx),
        "test_windows": len(test_idx),
        "rmse": rmse,
        "test_engine_range": f"{min(grp_te)}-{max(grp_te)}"
    })

# ── 3. 汇总 ──────────────────────────────────────────────────────────
rmse_mean = np.mean(rmse_list)
rmse_std  = np.std(rmse_list, ddof=1)  # 样本标准差

print(f"\n{'='*60}")
print(f"GroupKFold 交叉验证结果 (n_splits=5)")
print(f"{'='*60}")
for fi in fold_info:
    delta = fi["rmse"] - holdout_rmse
    sign = "+" if delta > 0 else ""
    print(f"  Fold {fi['fold']}:  RMSE = {fi['rmse']:.2f}  ({sign}{delta:.2f} vs hold-out)")
    print(f"           训练发动机 {fi['train_engines']} 台 ({fi['train_windows']} 窗口) → "
          f"验证发动机 {fi['test_engines']} 台 ({fi['test_windows']} 窗口, #{fi['test_engine_range']})")

print(f"\n{'='*60}")
print(f"  5折RMSE均值:   {rmse_mean:.2f} ± {rmse_std:.2f}")
print(f"  Hold-out RMSE: {holdout_rmse:.2f}")
print(f"  差值:          {rmse_mean - holdout_rmse:+.2f}")
print(f"{'='*60}")

# ── 4. 解读 ──────────────────────────────────────────────────────────
print(f"\n稳定性评估:")
if rmse_std < 5:
    print(f"  ✓ 标准差 {rmse_std:.2f} < 5: 模型对数据划分不敏感，结果稳定")
elif rmse_std < 10:
    print(f"  △ 标准差 {rmse_std:.2f} 在 5-10 之间: 有一定波动，建议检查高/低折的发动机分布")
else:
    print(f"  ✗ 标准差 {rmse_std:.2f} > 10: 模型对数据划分敏感，hold-out评估可能不够可靠")

diff = abs(rmse_mean - holdout_rmse)
if diff < 3:
    print(f"  ✓ hold-out RMSE 与 CV 均值差值仅 {diff:.2f}: hold-out 划分合理，结果可信")
elif diff < 6:
    print(f"  △ hold-out RMSE 与 CV 均值差值 {diff:.2f}: 略有偏差，考虑多次随机划分取均值")
else:
    print(f"  ✗ hold-out RMSE 与 CV 均值差值 {diff:.2f}: hold-out 结果可能偏高或偏低，建议依赖CV")
