"""
CMAPSS XGBoost: 默认参数 + GroupKFold网格搜索
"""
import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import GroupKFold, ParameterGrid
from sklearn.metrics import root_mean_squared_error

# ── 1. 加载数据 ──────────────────────────────────────────────────────
df = pd.read_csv(r"output/cmapss_features_v4.csv")
feature_cols = [c for c in df.columns
                if c not in ("unit_nr", "window_end_cycle", "RUL")]
groups = df["unit_nr"].values
print(f"特征数: {len(feature_cols)}, 窗口数: {len(df)}")

# ── 2. 训练/测试划分 ─────────────────────────────────────────────────
train_eng, test_eng = range(1, 201), range(201, 250)
mask_tr = df["unit_nr"].isin(train_eng).values
mask_te = df["unit_nr"].isin(test_eng).values

X_tr, y_tr = df.loc[mask_tr, feature_cols].values, df.loc[mask_tr, "RUL"].values
X_te, y_te = df.loc[mask_te, feature_cols].values, df.loc[mask_te, "RUL"].values
groups_tr = groups[mask_tr]

print(f"训练: {X_tr.shape[0]} 窗口, 测试: {X_te.shape[0]} 窗口")

# ── 3. 默认参数 ──────────────────────────────────────────────────────
default_params = dict(
    n_estimators=100, max_depth=6, learning_rate=0.1,
    random_state=42, n_jobs=-1, verbosity=0
)
xgb_default = XGBRegressor(**default_params)
xgb_default.fit(X_tr, y_tr)
pred_default = xgb_default.predict(X_te)
rmse_default = root_mean_squared_error(y_te, pred_default)

print(f"\n{'='*55}")
print(f"默认参数 XGBoost")
print(f"  n_estimators=100, max_depth=6, lr=0.1")
print(f"  测试RMSE: {rmse_default:.2f}")

# ── 4. GroupKFold 网格搜索 ───────────────────────────────────────────
param_grid = ParameterGrid({
    "n_estimators": [100, 200],
    "max_depth": [4, 6, 8],
})
gkf = GroupKFold(n_splits=3)

best_rmse = float("inf")
best_params = None
results = []

print(f"\n{'='*55}")
print(f"GroupKFold 网格搜索 (3折 × 6组合 = 18次训练)")
print(f"{'='*55}")

for params in param_grid:
    fold_rmses = []
    for fold, (tr_idx, val_idx) in enumerate(gkf.split(X_tr, y_tr, groups_tr), 1):
        X_fold_tr, X_fold_val = X_tr[tr_idx], X_tr[val_idx]
        y_fold_tr, y_fold_val = y_tr[tr_idx], y_tr[val_idx]

        xgb = XGBRegressor(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            learning_rate=0.1,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )
        xgb.fit(X_fold_tr, y_fold_tr)
        pred = xgb.predict(X_fold_val)
        rmse = root_mean_squared_error(y_fold_val, pred)
        fold_rmses.append(rmse)

    mean_rmse = np.mean(fold_rmses)
    std_rmse = np.std(fold_rmses, ddof=1)
    results.append((params, mean_rmse, std_rmse, fold_rmses))

    marker = " ← best" if mean_rmse < best_rmse else ""
    print(f"  n_est={params['n_estimators']:3d}  depth={params['max_depth']}"
          f"  →  CV={mean_rmse:.2f} ± {std_rmse:.2f}{marker}")

    if mean_rmse < best_rmse:
        best_rmse = mean_rmse
        best_params = params

# ── 5. 最优参数重训练 ─────────────────────────────────────────────────
print(f"\n{'='*55}")
print(f"最优参数: n_estimators={best_params['n_estimators']}, "
      f"max_depth={best_params['max_depth']}, learning_rate=0.1")
print(f"最优CV RMSE: {best_rmse:.2f}")

xgb_best = XGBRegressor(
    n_estimators=best_params["n_estimators"],
    max_depth=best_params["max_depth"],
    learning_rate=0.1,
    random_state=42,
    n_jobs=-1,
    verbosity=0,
)
xgb_best.fit(X_tr, y_tr)
pred_best = xgb_best.predict(X_te)
rmse_best = root_mean_squared_error(y_te, pred_best)

print(f"最优参数测试RMSE: {rmse_best:.2f}")

# ── 6. 与RF对比 ──────────────────────────────────────────────────────
# RF v4 reference: 55.72
rf_rmse = 55.72
delta_default = rf_rmse - rmse_default
delta_best = rf_rmse - rmse_best
print(f"\n{'='*55}")
print(f"模型对比 (178特征)")
print(f"{'='*55}")
print(f"  RF (100树):           {rf_rmse:.2f}")
print(f"  XGBoost 默认:         {rmse_default:.2f}  ({delta_default:+.2f} vs RF)")
print(f"  XGBoost 最优:         {rmse_best:.2f}  ({delta_best:+.2f} vs RF)")

# 分段评估
print(f"\n分段RMSE (最优XGBoost):")
for lo, hi in [(0, 30), (30, 120), (120, 250), (250, 600)]:
    mask = (y_te >= lo) & (y_te < hi)
    seg_rmse = root_mean_squared_error(y_te[mask], pred_best[mask])
    pred_b = pred_best[mask]
    y_b = y_te[mask]
    print(f"  RUL [{lo:3d},{hi:3d}): n={mask.sum():5d}, RMSE={seg_rmse:.2f}")

# 全部搜索结果
print(f"\n全部搜索记录 (按CV排序):")
for params, mean_r, std_r, fold_r in sorted(results, key=lambda x: x[1]):
    folds_str = "  ".join(f"{v:.2f}" for v in fold_r)
    print(f"  n_est={params['n_estimators']:3d}  depth={params['max_depth']}  "
          f"CV={mean_r:.2f}±{std_r:.2f}  [{folds_str}]")

print("[DONE]")
