"""
CMAPSS 特征对比：旧特征(60) vs 新特征(60+20diff)
对比半窗差值特征加入前后测试集RMSE变化
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error, mean_absolute_error

# ── 1. 加载新旧两套特征 ──────────────────────────────────────────────
df_old = pd.read_csv(r"C:\Users\86166\Downloads\cmapss_features.csv")
df_new = pd.read_csv(r"C:\Users\86166\Downloads\cmapss_features_v2.csv")

# 新特征中独有的_diff列
old_cols = [c for c in df_old.columns if c not in ("unit_nr", "window_end_cycle", "RUL")]
new_cols = [c for c in df_new.columns if c not in ("unit_nr", "window_end_cycle", "RUL")]
diff_cols = [c for c in new_cols if c.endswith("_diff")]
print(f"旧特征: {len(old_cols)} 列 (mean + std + slope)")
print(f"新特征: {len(new_cols)} 列 (mean + std + slope + diff)")
print(f"  └ 其中 _diff 列: {len(diff_cols)} 个")

# ── 2. 按发动机划分 ──────────────────────────────────────────────────
train_engines = range(1, 201)
test_engines = range(201, 250)

def split_data(df, feature_list):
    train = df[df["unit_nr"].isin(train_engines)]
    test  = df[df["unit_nr"].isin(test_engines)]
    X_tr = train[feature_list].values
    y_tr = train["RUL"].values
    X_te = test[feature_list].values
    y_te = test["RUL"].values
    return X_tr, y_tr, X_te, y_te

X_tr_old, y_tr, X_te_old, y_te = split_data(df_old, old_cols)
X_tr_new, _,    X_te_new, _    = split_data(df_new, new_cols)

windows_tr = X_tr_old.shape[0]
windows_te = X_te_old.shape[0]
print(f"\n训练窗口: {windows_tr}, 测试窗口: {windows_te}")

# ── 3. 训练旧特征模型 ─────────────────────────────────────────────────
rf_old = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_old.fit(X_tr_old, y_tr)
pred_old = rf_old.predict(X_te_old)
rmse_old = root_mean_squared_error(y_te, pred_old)
mae_old = mean_absolute_error(y_te, pred_old)

# ── 4. 训练新特征模型 ─────────────────────────────────────────────────
rf_new = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_new.fit(X_tr_new, y_tr)
pred_new = rf_new.predict(X_te_new)
rmse_new = root_mean_squared_error(y_te, pred_new)
mae_new = mean_absolute_error(y_te, pred_new)

# ── 5. 对比 ──────────────────────────────────────────────────────────
improvement = rmse_old - rmse_new
pct = (improvement / rmse_old) * 100

print(f"\n{'='*55}")
print(f"{'指标':<15} {'旧特征(60列)':<18} {'新特征(80列)':<18} {'变化'}")
print(f"{'='*55}")
print(f"{'RMSE':<15} {rmse_old:<18.2f} {rmse_new:<18.2f} {'-' if improvement > 0 else '+'}{abs(improvement):.2f}")
print(f"{'MAE':<15} {mae_old:<18.2f} {mae_new:<18.2f}")
print(f"{'RMSE改善':<15} {pct:+.2f}%")
print(f"{'='*55}")

# ── 6. 检查_diff特征的重要性 ─────────────────────────────────────────
top_n = 10
imp_new = rf_new.feature_importances_
idx_new = np.argsort(imp_new)[::-1]

diff_importance = 0
diff_in_top = 0
print(f"\n新特征重要性 Top {top_n}:")
for rank, idx in enumerate(idx_new[:top_n], 1):
    name = new_cols[idx]
    imp = imp_new[idx]
    marker = " ★" if name.endswith("_diff") else ""
    print(f"  {rank:2d}. {imp:.4f}  {name}{marker}")

print(f"\n_diff特征汇总:")
for i, col in enumerate(new_cols):
    if col.endswith("_diff"):
        imp = imp_new[i]
        diff_importance += imp
        if imp >= sorted(imp_new, reverse=True)[20]:
            diff_in_top += 1
print(f"  _diff特征总重要性: {diff_importance:.4f} ({diff_importance:.2%} of total)")
print(f"  _diff特征进入Top20的个数: {diff_in_top}")

# ── 7. 低寿命区间对比 ─────────────────────────────────────────────────
for label, pred in [("旧特征", pred_old), ("新特征", pred_new)]:
    mask = y_te < 30
    rmse_low = root_mean_squared_error(y_te[mask], pred[mask])
    mae_low  = mean_absolute_error(y_te[mask], pred[mask])
    print(f"\n{label} RUL<30: RMSE={rmse_low:.2f}, MAE={mae_low:.2f}  (n={mask.sum()})")
