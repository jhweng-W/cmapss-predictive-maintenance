import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # non-GUI backend for script execution

# ── 1. Load data ──────────────────────────────────────────────────
columns = [
    "unit_nr", "time_cycles",
    "setting_1", "setting_2", "setting_3",
    "s1_fan_inlet_temp", "s2_lpc_outlet_temp", "s3_hpc_outlet_temp",
    "s4_lpt_outlet_temp", "s5_fan_inlet_pressure", "s6_bypass_duct_pressure",
    "s7_hpc_outlet_pressure", "s8_physical_fan_speed", "s9_physical_core_speed",
    "s10_engine_pressure_ratio", "s11_hpc_outlet_static_pressure",
    "s12_ratio_fuel_flow_ps30", "s13_corrected_fan_speed",
    "s14_corrected_core_speed", "s15_bypass_ratio",
    "s16_burner_fuel_air_ratio", "s17_bleed_enthalpy",
    "s18_required_fan_speed", "s19_required_fan_conversion_speed",
    "s20_hpt_cool_air_flow", "s21_lpt_cool_air_flow",
    "RUL"
]

df = pd.read_csv(r"data/train_set.csv", names=columns, skiprows=1)
print("=" * 65)
print("CMAPSS FD001 训练集 – 数据探索")
print("=" * 65)

# ── 2. Shape & basic info ─────────────────────────────────────────
print(f"\n数据形状 (行, 列): {df.shape}")
print(f"发动机数量:        {df['unit_nr'].nunique()}")
print(f"总运行周期:        {df['time_cycles'].max()}")
print(f"\n各发动机周期数 (前10台):")
print(df.groupby("unit_nr").size().head(10).to_string())

print(f"\n数据类型分布:")
print(df.dtypes.value_counts().to_string())

# ── 3. Missing values ────────────────────────────────────────────
missing = df.isnull().sum()
missing = missing[missing > 0]
if len(missing) == 0:
    print("\n缺失值检测: [OK] 无缺失值")
else:
    print(f"\n缺失值检测 (共 {len(missing)} 列有缺失):")
    print(missing.to_string())

# ── 4. Basic statistics ───────────────────────────────────────────
print("\n" + "=" * 65)
print("各列基本统计量")
print("=" * 65)
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 180)
pd.set_option("display.float_format", "{:.4f}".format)
print(df.describe().to_string())

# ── 5. First engine sensor visualization ──────────────────────────
engine1 = df[df["unit_nr"] == 1].copy()

sensor_cols = [c for c in columns if c.startswith("s")]
n_sensors = len(sensor_cols)
n_cols = 3
n_rows = int(np.ceil(n_sensors / n_cols))

fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 4 * n_rows))
axes = axes.flatten()

for i, sensor in enumerate(sensor_cols):
    ax = axes[i]
    ax.plot(engine1["time_cycles"], engine1[sensor], linewidth=0.8, color="steelblue")
    ax.set_title(sensor, fontsize=9)
    ax.set_xlabel("Cycle")
    ax.tick_params(labelsize=7)

# Hide unused subplots
for j in range(n_sensors, len(axes)):
    axes[j].set_visible(False)

fig.suptitle("Engine #1 – 21 Sensor Readings Over Time", fontsize=14, y=1.01)
plt.tight_layout()
fig.savefig(r"output/engine1_sensors.png", dpi=150, bbox_inches="tight")
print("\n图片已保存: output/engine1_sensors.png")

# ── 6. RUL distribution ───────────────────────────────────────────
last_cycles = df.groupby("unit_nr").last()[["RUL", "time_cycles"]]

fig2, axes2 = plt.subplots(1, 2, figsize=(12, 4))
axes2[0].hist(last_cycles["time_cycles"], bins=30, color="steelblue", edgecolor="white")
axes2[0].set_title("Engine Total Cycle Counts")
axes2[0].set_xlabel("Total Cycles")
axes2[0].set_ylabel("Count")

axes2[1].scatter(last_cycles["time_cycles"], last_cycles["RUL"], alpha=0.6, s=15, color="steelblue")
axes2[1].set_title("Total Cycles vs Final RUL")
axes2[1].set_xlabel("Total Cycles")
axes2[1].set_ylabel("RUL at Last Cycle")

plt.tight_layout()
fig2.savefig(r"output/rul_distribution.png", dpi=150, bbox_inches="tight")
print("图片已保存: output/rul_distribution.png")

# ── 7. Constant / near-constant sensor columns ────────────────────
print("\n" + "=" * 65)
print("传感器方差分析 (检测常数列)")
print("=" * 65)
variances = df[sensor_cols].var().sort_values()
for col in variances.index:
    v = variances[col]
    flag = " [WARN] 常量/近常量" if v < 0.01 else ""
    print(f"  {col:35s} variance = {v:10.4f}{flag}")

# ── 8. Key sensor trends for engine #1 (selected) ─────────────────
key_sensors = ["s2_lpc_outlet_temp", "s3_hpc_outlet_temp", "s4_lpt_outlet_temp",
               "s7_hpc_outlet_pressure", "s8_physical_fan_speed", "s9_physical_core_speed",
               "s12_ratio_fuel_flow_ps30", "s13_corrected_fan_speed", "s20_hpt_cool_air_flow"]

fig3, axes3 = plt.subplots(3, 3, figsize=(15, 10))
axes3 = axes3.flatten()

for i, sensor in enumerate(key_sensors):
    ax = axes3[i]
    for eng_id in range(1, 6):
        eng = df[df["unit_nr"] == eng_id]
        ax.plot(eng["time_cycles"], eng[sensor], linewidth=0.6, alpha=0.7, label=f"Eng {eng_id}")
    ax.set_title(sensor, fontsize=9)
    ax.set_xlabel("Cycle")
    if i == 0:
        ax.legend(fontsize=6, loc="best")

fig3.suptitle("Key Sensor Trends – Engines 1–5", fontsize=14)
plt.tight_layout()
fig3.savefig(r"output/key_sensors_eng1_5.png", dpi=150, bbox_inches="tight")
print("图片已保存: output/key_sensors_eng1_5.png")

print("\n[DONE] 探索完成!")
