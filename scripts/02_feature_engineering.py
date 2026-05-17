"""
CMAPSS FD001 特征工程
- 创建RUL标签
- 滑动窗口(30,1)提取传感器统计特征
- 输出结构化特征DataFrame
"""
import pandas as pd
import numpy as np

# ── 1. 加载数据 ──────────────────────────────────────────────────────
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

df = pd.read_csv(
    r"data/train_set.csv",
    names=columns,
    skiprows=1
)
print(f"原始数据: {df.shape[0]} 行 × {df.shape[1]} 列")
print(f"发动机数量: {df['unit_nr'].nunique()}")

# ── 2. 删除常数列 ────────────────────────────────────────────────────
df = df.drop(columns=["setting_3", "s16_burner_fuel_air_ratio"])
print(f"删除 setting_3, s16 后: {df.shape[1]} 列")

# ── 3. 创建RUL标签 ───────────────────────────────────────────────────
df["RUL"] = df.groupby("unit_nr")["time_cycles"].transform("max") - df["time_cycles"]

# 验证：每台发动机最后一行RUL应为0
last_rul = df.groupby("unit_nr").last()["RUL"]
assert (last_rul == 0).all(), "RUL标签计算错误：末行不全为0"
print(f"RUL标签验证通过: {len(last_rul)}台发动机末行RUL均为0")
print(f"RUL范围: [{df['RUL'].min()}, {df['RUL'].max()}]")

# ── 4. 传感器列名 ────────────────────────────────────────────────────
# 仅匹配 s数字_ 开头的真实传感器列，排除 setting_1, setting_2
import re
sensor_cols = [c for c in df.columns if re.match(r"^s\d+_", c)]
sensor_map = {c: i for i, c in enumerate(sensor_cols)}  # col_name → index
print(f"传感器数量: {len(sensor_cols)} 个")

# ── 传感器交叉配对 ──────────────────────────────────────────────────
# (传感器A, 传感器B, 标签): ratio=B/A, diff=B-A
CROSS_PAIRS = [
    # 温度级间比 — 各级压缩/膨胀效率
    ("s2_lpc_outlet_temp", "s1_fan_inlet_temp", "Tratio_LPCinlet"),
    ("s3_hpc_outlet_temp", "s2_lpc_outlet_temp", "Tratio_HPCLPC"),
    ("s4_lpt_outlet_temp", "s3_hpc_outlet_temp", "Tratio_LPTHPC"),
    ("s4_lpt_outlet_temp", "s1_fan_inlet_temp", "Tratio_LPTinlet"),
    # 压比 — 压缩系统性能
    ("s7_hpc_outlet_pressure", "s5_fan_inlet_pressure", "Pratio_HPCinlet"),
    ("s7_hpc_outlet_pressure", "s6_bypass_duct_pressure", "Pratio_HPCbypass"),
    ("s11_hpc_outlet_static_pressure", "s7_hpc_outlet_pressure", "Pratio_statictotal"),
    # 转速比 — 高低压转子耦合
    ("s9_physical_core_speed", "s8_physical_fan_speed", "Nratio_corefan"),
    ("s14_corrected_core_speed", "s13_corrected_fan_speed", "Ncratio_corefan"),
    ("s13_corrected_fan_speed", "s8_physical_fan_speed", "Ncratio_fan"),
    ("s14_corrected_core_speed", "s9_physical_core_speed", "Ncratio_core"),
    # 冷气流分配
    ("s21_lpt_cool_air_flow", "s20_hpt_cool_air_flow", "Coolratio_LPTHPT"),
    # 温差 (物理∆) — 级间温升/温降
    ("s3_hpc_outlet_temp", "s2_lpc_outlet_temp", "Tdiff_HPCLPC"),
    ("s4_lpt_outlet_temp", "s3_hpc_outlet_temp", "Tdiff_LPTHPC"),
    ("s4_lpt_outlet_temp", "s2_lpc_outlet_temp", "Tdiff_LPTLPC"),
    # 压差
    ("s7_hpc_outlet_pressure", "s5_fan_inlet_pressure", "Pdiff_HPCinlet"),
    # 跨类型 — 热力学效率指标
    ("s3_hpc_outlet_temp", "s7_hpc_outlet_pressure", "TP_HPC"),
    ("s9_physical_core_speed", "s4_lpt_outlet_temp", "NT_core"),
    ("s12_ratio_fuel_flow_ps30", "s7_hpc_outlet_pressure", "fuelP_HPC"),
]
print(f"交叉特征: {len(CROSS_PAIRS)} 个配对 × 2 (ratio+diff) = {len(CROSS_PAIRS)*2} 个")

# ── 5. 滑动窗口特征提取 ──────────────────────────────────────────────
WINDOW_SIZE = 30
x = np.arange(WINDOW_SIZE, dtype=np.float64)

# 预计算线性回归分母（对所有窗口相同）
n = WINDOW_SIZE
sum_x = x.sum()
sum_x2 = (x * x).sum()
denom = n * sum_x2 - sum_x * sum_x  # = 67425


HALF = WINDOW_SIZE // 2  # = 15


def compute_window_features(window_values: np.ndarray) -> dict:
    """
    输入: (window_size, n_sensors) 的numpy数组
    输出: 每个传感器的7种统计量:
      mean, std, slope — 水平 + 趋势
      diff — 后15周期均值-前15周期均值 (退化加速)
      crest — 峰值因子 = max/mean (瞬态尖峰)
      skew  — 偏度 (分布不对称)
      kurt  — 超值峰度 (尾部厚度)
    """
    features = {}
    for i, col in enumerate(sensor_cols):
        vals = window_values[:, i]
        mean_v = vals.mean()
        std_v = vals.std(ddof=0)

        # ── 基本统计量 ──
        sum_y = vals.sum()
        sum_xy = (x * vals).sum()
        slope_v = (n * sum_xy - sum_x * sum_y) / denom

        first_half_mean = vals[:HALF].mean()
        second_half_mean = vals[HALF:].mean()
        diff_v = second_half_mean - first_half_mean

        # ── 波动特征 ──
        # 峰值因子: max/mean (均值为0时置0)
        crest_v = vals.max() / mean_v if abs(mean_v) > 1e-8 else 0.0

        # 偏度 & 峰度
        if std_v > 1e-8:
            z = (vals - mean_v) / std_v  # z-score
            skew_v = (z ** 3).mean()     # 偏度
            kurt_v = (z ** 4).mean() - 3 # 超值峰度
        else:
            skew_v = 0.0
            kurt_v = 0.0

        short = col.replace("_", "").replace(" ", "")
        features[f"{short}_mean"]  = mean_v
        features[f"{short}_std"]   = std_v
        features[f"{short}_slope"] = slope_v
        features[f"{short}_diff"]  = diff_v
        features[f"{short}_crest"] = crest_v
        features[f"{short}_skew"]  = skew_v
        features[f"{short}_kurt"]  = kurt_v

    # ── 交叉特征: 比值 & 差值 ──
    for col_a, col_b, label in CROSS_PAIRS:
        ia, ib = sensor_map[col_a], sensor_map[col_b]
        series_a = window_values[:, ia]  # 30个周期的传感器A值
        series_b = window_values[:, ib]  # 30个周期的传感器B值

        # 逐周期比值，然后取窗口均值
        with np.errstate(divide='ignore', invalid='ignore'):
            ratios = series_b / series_a
            ratios[~np.isfinite(ratios)] = np.nan
        features[f"cross_{label}_ratio"] = np.nanmean(ratios)

        # 逐周期差值，取窗口均值
        diffs = series_b - series_a
        features[f"cross_{label}_diff"] = diffs.mean()

    return features


all_rows = []
engine_windows_count = {}

for unit, group in df.groupby("unit_nr"):
    group = group.sort_values("time_cycles")
    n_cycles = len(group)
    n_windows = n_cycles - WINDOW_SIZE + 1

    if n_windows <= 0:
        print(f"  [SKIP] Engine {unit}: 仅{n_cycles}周期，不足{WINDOW_SIZE}")
        continue

    engine_windows_count[unit] = n_windows

    # 提取传感器矩阵 (n_cycles × n_sensors)
    sensor_matrix = group[sensor_cols].values
    rul_array = group["RUL"].values
    cycles = group["time_cycles"].values

    for start in range(n_windows):
        end = start + WINDOW_SIZE
        win_vals = sensor_matrix[start:end, :]

        row = compute_window_features(win_vals)
        row["unit_nr"] = unit
        row["window_end_cycle"] = cycles[end - 1]
        row["RUL"] = rul_array[end - 1]  # 窗口末尾时刻的RUL
        all_rows.append(row)

# ── 6. 构建特征DataFrame ─────────────────────────────────────────────
feature_df = pd.DataFrame(all_rows)

# 列排序：元信息 → 特征 → 标签
meta_cols = ["unit_nr", "window_end_cycle"]
feat_cols = sorted([c for c in feature_df.columns if c not in meta_cols + ["RUL"]])
feature_df = feature_df[meta_cols + feat_cols + ["RUL"]]

print(f"\n{'='*65}")
print(f"特征DataFrame: {feature_df.shape[0]} 窗口 × {feature_df.shape[1]} 列")
print(f"  元信息列: {len(meta_cols)}")
print(f"  特征列:   {len(feat_cols)} (= {len(sensor_cols)}传感器 × 7统计量 + {len(CROSS_PAIRS)*2}交叉特征)")
print(f"  标签列:   1 (RUL)")
print(f"  覆盖发动机: {feature_df['unit_nr'].nunique()} / {df['unit_nr'].nunique()}")

# ── 7. 预览 ──────────────────────────────────────────────────────────
print(f"\n{'='*65}")
print("前5行预览:")
print(feature_df.head().to_string(max_cols=8))

print(f"\nRUL标签分布:")
print(feature_df["RUL"].describe().to_string())

print(f"\n各发动机窗口数 (前10台):")
for eng, cnt in list(engine_windows_count.items())[:10]:
    print(f"  Engine {eng:3d}: {cnt:4d} 窗口")
print(f"  ... (共{len(engine_windows_count)}台)")

# ── 8. 保存 ──────────────────────────────────────────────────────────
output_path = r"output/cmapss_features_v4.csv"
feature_df.to_csv(output_path, index=False)
print(f"\n特征已保存至: {output_path}")
print("[DONE]")
