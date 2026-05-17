"""
CMAPSS 特征对比：v3(140列) vs v4(178列=140+38交叉特征)
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error

df_v3 = pd.read_csv(r"C:\Users\86166\Downloads\cmapss_features_v3.csv")
df_v4 = pd.read_csv(r"C:\Users\86166\Downloads\cmapss_features_v4.csv")

def fc(df):
    return [c for c in df.columns if c not in ("unit_nr", "window_end_cycle", "RUL")]

cols_v3, cols_v4 = fc(df_v3), fc(df_v4)
cross_cols = [c for c in cols_v4 if c.startswith("cross_")]
print(f"v3: {len(cols_v3)} 特征")
print(f"v4: {len(cols_v4)} 特征 (+{len(cols_v4)-len(cols_v3)} 交叉特征)")
print(f"  其中 cratio: {sum(1 for c in cross_cols if c.endswith('_ratio'))} 个")
print(f"        cdiff:  {sum(1 for c in cross_cols if c.endswith('_diff'))} 个")

# Split
train_eng, test_eng = range(1, 201), range(201, 250)
m_tr = df_v4["unit_nr"].isin(train_eng).values
m_te = df_v4["unit_nr"].isin(test_eng).values

X_tr_v3, y_tr = df_v3.loc[m_tr, cols_v3].values, df_v3.loc[m_tr, "RUL"].values
X_te_v3, y_te = df_v3.loc[m_te, cols_v3].values, df_v3.loc[m_te, "RUL"].values
X_tr_v4 = df_v4.loc[m_tr, cols_v4].values
X_te_v4 = df_v4.loc[m_te, cols_v4].values

# Train
rf3 = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf3.fit(X_tr_v3, y_tr)
p3 = rf3.predict(X_te_v3)

rf4 = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf4.fit(X_tr_v4, y_tr)
p4 = rf4.predict(X_te_v4)

r3 = root_mean_squared_error(y_te, p3)
r4 = root_mean_squared_error(y_te, p4)

print(f"\n{'='*55}")
print(f"{'':<20} {'v3 (140列)':<14} {'v4 (178列)':<14} {'变化'}")
print(f"{'='*55}")
d = r3 - r4
print(f"{'RMSE':<20} {r3:<14.2f} {r4:<14.2f} {'-' if d>0 else '+'}{abs(d):.2f}  ({d/r3*100:+.2f}%)")

for lo, hi in [(0, 30), (30, 120), (120, 250), (250, 600)]:
    mask = (y_te >= lo) & (y_te < hi)
    s3 = root_mean_squared_error(y_te[mask], p3[mask])
    s4 = root_mean_squared_error(y_te[mask], p4[mask])
    dd = s3 - s4
    print(f"{f'RUL [{lo:3d},{hi:3d})':<20} {s3:<14.2f} {s4:<14.2f} {'-' if dd>0 else '+'}{abs(dd):.2f}")

# Feature importance analysis
imp = rf4.feature_importances_
cross_imp = sum(imp[i] for i, c in enumerate(cols_v4) if c.startswith("cross_"))
print(f"\n交叉特征总重要性: {cross_imp:.4f} ({cross_imp*100:.1f}%)")

# Top cross features
cross_ranked = sorted([(imp[i], c) for i, c in enumerate(cols_v4) if c.startswith("cross_")], reverse=True)
print(f"\n交叉特征 Top 10:")
for rank, (val, name) in enumerate(cross_ranked[:10], 1):
    tag = name.replace("cross_", "")
    print(f"  {rank:2d}. {val:.4f}  {tag}")

# Overall Top 15 including cross features
all_ranked = sorted(zip(imp, cols_v4), reverse=True)
cross_in_top = sum(1 for _, c in all_ranked[:15] if c.startswith("cross_"))
print(f"\n交叉特征进入全局Top15: {cross_in_top} 个")
print(f"全局Top 15:")
for rank, (val, name) in enumerate(all_ranked[:15], 1):
    mark = " ★" if name.startswith("cross_") else ""
    print(f"  {rank:2d}. {val:.4f}  {name}{mark}")
print("[DONE]")
