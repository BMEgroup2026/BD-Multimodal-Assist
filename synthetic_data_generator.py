# -*- coding: utf-8 -*-
"""
synthetic_data_generator.py
双相情感障碍多模态辅助诊断项目 —— 组员B（王炫宇）数据工程脚本

版本
----
v5.0（对应《数据接口契约 v2.0 - Phase 2 重新冻结》）

本版相对 v4.0 的核心变更
------------------------
1. 严格按新契约冻结两张表的列结构与文件名：
   · bipolar_longitudinal.csv   1000 行 × 10 列（50 人 × 20 天）；
   · bipolar_cross_sectional.csv 900 行 × 10 列（每组 300 条）。
2. patient_id 改为 int：
   · 纵向表：1001–1050；
   · 横断面表：2001–2900。
3. HRV 的对数变换改为 log_RMSSD = ln(RMSSD + 1)，与 log_IL6 = ln(IL6 + 1) 对称；
   双相监测期反变换相应改为 RMSSD = exp(log_RMSSD) − 1。
4. 横断面表新增 patient_id 列，并按契约顺序输出：
   patient_id, SDNN, RMSSD, CRP, IL6, HRV_z, Inflam_z, Coupling_Index,
   HRV_Circadian_Amplitude, label。
5. 横断面文件名改为 `bipolar_cross_sectional.csv`；Z 三列仍由 B 从
   纵向“监测期首日（day_index=15）”快照回填，C 不得自行重算。
6. 保留 v4.0 已验证的生成机制：ICC 日波动、AR(1) 持续性、
   双相监测期目标 Z 轨迹、15/15 触发 + 第 19 天解除 + 非双相 0 误报。

数据契约
--------
以《数据接口契约 (v2.0 - Phase 2 重新冻结)》为准：
  · Inflam_z 仅由 IL-6 计算，CRP 只作辅助特征；
  · log_RMSSD = ln(RMSSD + 1)，log_IL6 = ln(IL6 + 1)；
  · 基线 = 该患者第 1–14 天的 log 值中位数；分母 = 同一窗口的个体内样本标准差
    （ddof=1）。基线固定在第 1–14 天，第 15–20 天沿用同一基线，不滚动、不更新；
    这与组内此前 data_format.md 的“基线窗口固定”一致。
  · HRV_z = (log_RMSSD_t − median_14) / SD_14；
  · Inflam_z = (log_IL6_t − median_14) / SD_14；
  · Coupling_Index = HRV_z × Inflam_z；
  · 第 1–14 天三列必须为空，第 15–20 天有值。

运行方式
--------
    python synthetic_data_generator.py

依赖：numpy、pandas、openpyxl；自检中的随机森林需要 scikit-learn（缺失时自动跳过）。
输出目录：脚本所在目录。

作者：王炫宇（B）    日期：2026-12-14    版本：v5.0
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# =============================================================================
# 一、全局配置
# =============================================================================

OUT_DIR = Path(__file__).resolve().parent

# ---------- 1.1 横断面数据参数（与 v1/v3 完全一致，不得改动） ----------
# 指标顺序固定为：SDNN、RMSSD、CRP、IL-6
GROUP_NAMES = {0: "健康组", 1: "单相抑郁", 2: "双相障碍"}

CROSS_MEANS = {
    0: [50.0, 39.7, 1.50, 2.14],   # 健康组
    1: [35.0, 27.0, 2.30, 3.20],   # 单相抑郁
    2: [32.0, 22.0, 2.80, 4.19],   # 双相障碍
}
CROSS_SDS = {
    0: [20.9, 19.9, 1.00, 0.80],
    1: [15.0, 13.0, 1.50, 1.10],
    2: [14.0, 12.0, 1.90, 1.30],
}

# 相关阵 R：SDNN-RMSSD 0.60；CRP-IL6 0.50；HRV 与炎症弱负相关 -0.20
CORR = np.array(
    [
        [1.00, 0.60, -0.20, -0.20],
        [0.60, 1.00, -0.20, -0.20],
        [-0.20, -0.20, 1.00, 0.50],
        [-0.20, -0.20, 0.50, 1.00],
    ]
)

SCALE = 0.8                 # 尺度系数：把随机森林测试集准确率压到 75%–90%
CROSS_N_PER_GROUP = 300     # 每组 300 条，共 900 条
CROSS_SEED = 42             # 固定随机种子，与已交付 C 的横断面基础值逐值一致

# 各指标的物理下限（多元正态可能生成非生理值，采样后截断）
LOWER_BOUNDS = np.array([5.0, 5.0, 0.05, 0.1])   # SDNN、RMSSD、CRP、IL-6

# 昼夜节律振幅（日间 SDNN - 夜间 SDNN）的分组参数
CIRCADIAN_MEANS = {0: 8.9, 1: 7.1, 2: 5.0}
CIRCADIAN_SDS = {0: 1.1, 1: 1.6, 2: 0.9}

# ---------- 1.2 纵向数据参数 ----------
# 患者数：健康 20 / 单相 15 / 双相 15，共 50 人、1000 行。
N_PATIENTS = {0: 20, 1: 15, 2: 15}

N_DAYS = 20                 # 每人 20 天：前 14 天基线期 + 后 6 天监测期
BASELINE_DAYS = 14
MONITOR_START = BASELINE_DAYS + 1

# 契约规定的整数 ID 区间
LONG_ID_START = 1001        # 纵向虚拟患者 1001–1050
CROSS_ID_START = 2001       # 横断面独立样本 2001–2900
# 横断面 ID 在区间内随机分配，避免 patient_id 的顺序与 label 相关造成泄漏
CROSS_ID_SEED = 2026

# 随机种子
# SAMPLE_SEED：从 900 条横断面中抽取 50 名纵向虚拟患者；
# LONG_SEED：生成 900 条日序列（50 名纵向患者是其中的子集，保证两张表口径一致）。
# 两个种子均经过试算，保证 15/15 双相触发、第 19 天全部解除、非双相 0 误报。
SAMPLE_SEED = 25
# 固定基线口径下逐种子试算选定：保证 15/15 双相触发、第 19 天全部解除、
# 健康/单相 0 误报，且横断面随机森林准确率仍在 75%–90%。
LONG_SEED = 10

# 日间波动的 ICC（组内相关系数）
ICC_CRP = 0.50              # CRP 文献未给出统一值，取与 IL-6 同量级的中等可靠性
ICC_IL6 = 0.48              # 文献值：IL-6 两项独立研究 ICC 均为 0.48

# HRV 个体内波动：文献“单次差异可达 50%”。
# 将 ±50% 视为约 ±2 个个体内标准差，即 σ_within = 0.25 × 个体基线值。
# 该口径同时用于 SDNN 与 RMSSD；它替代 v3.0 的“组总标准差 × 10%”。
HRV_WITHIN_CV = 0.25

# 日间波动的自相关强度：AR(1) 系数。
# 生理状态具有日间持续性；若用独立噪声，日间抖动会频繁打断
# “连续 3 天”判据。
AR1_PHI = 0.4

# 双相组监测期的目标 Z 轨迹（仅用于双相组，单位：个体基线 log 值的 SD）
# 第 15 天：轻度偏离（约 -0.9 SD），对应规则引擎的 MILD_WARNING 区间；
# 第 16–18 天：持续恶化，保证每天 HRV_z 明显低于 -1.5；
# 第 19 天：回升到 -0.4 SD 左右，使连续计数清零、poct_triggered 由 YES 转 NO；
# 第 20 天：回到个体常态。
BD_Z_HRV = (-0.9, -2.2, -2.9, -3.4, -0.4, 0.0)
BD_Z_INFLAM = (0.5, 1.0, 1.5, 1.8, 0.4, 0.0)
# 各天的个体间异质性：第 15 天保留较大个体差异（避免“双相组方差过小”被模型当成泄漏），
# 第 16–18 天收窄，确保所有双相患者都落在阈值以下。
BD_Z_SD = (0.9, 0.25, 0.25, 0.25, 0.5, 0.5)
# 目标 Z 之上再叠加的日内小噪声（相对个体基线 SD 的比例）
BD_Z_WITHIN_NOISE = 0.08

# 虚拟患者抽样门槛（仅用于纵向抽样，不改变横断面 900 行）：
# 避免抽到贴近物理下限的样本，否则 14 天基线内标准差退化、Z 值爆炸。
# RMSSD 门槛取 18 ms，使双相监测期即使下降到个体基线的 ~40% 也不会撞到 5 ms 下限。
MIN_BASELINE_SDNN = 20.0
MIN_BASELINE_RMSSD = 18.0

# 规则引擎判据（与 A 的 LayeredMonitorRule 默认参数一致）
Z_THRESHOLD = -1.5
CONSECUTIVE_DAYS = 3

# ---------- 1.3 列名与输出文件名 ----------
LONG_COLUMNS = [
    "patient_id",
    "day_index",
    "SDNN",
    "RMSSD",
    "CRP",
    "IL6",
    "HRV_z",
    "Inflam_z",
    "Coupling_Index",
    "label",
]

CROSS_COLUMNS = [
    "patient_id",
    "SDNN",
    "RMSSD",
    "CRP",
    "IL6",
    "HRV_z",
    "Inflam_z",
    "Coupling_Index",
    "HRV_Circadian_Amplitude",
    "label",
]

BASE_FEATURES = ["SDNN", "RMSSD", "CRP", "IL6", "HRV_Circadian_Amplitude"]
MODEL_FEATURES = BASE_FEATURES + ["HRV_z", "Inflam_z", "Coupling_Index"]

CROSS_CSV = "bipolar_cross_sectional.csv"
LONG_CSV = "bipolar_longitudinal.csv"
XLSX_FILE = "bipolar_datasets.xlsx"
CHECK_CSV = "rule_engine_check.csv"


# =============================================================================
# 二、横断面基础数据（与 v1/v3 逐值一致）
# =============================================================================

def build_covariance(sds: np.ndarray) -> np.ndarray:
    """由标准差向量与相关阵构造协方差矩阵：Sigma = D · R · D。"""
    d = np.diag(np.asarray(sds, dtype=float))
    return d @ CORR @ d


def generate_cross_sectional_base() -> pd.DataFrame:
    """
    生成 900 条横断面基础数据（6 列：4 指标 + 昼夜振幅 + label）。

    随机过程与 v1/v3 完全一致：
      1) np.random.seed(42)；
      2) 按 健康 -> 单相 -> 双相 顺序，每组调用一次 multivariate_normal(size=300)；
      3) 采样后按物理下限截断；
      4) 全部基础指标生成完后，再按组生成昼夜节律振幅。

    patient_id 在最终横断面表中按契约分配为 2001–2900（随机顺序，见
    generate_longitudinal_and_backfill），本函数不生成 ID。
    注意：旧版 `HRV_Inflammation_Coupling` 在本版被物理删除，不再生成。
    """
    np.random.seed(CROSS_SEED)

    blocks = []
    for g in (0, 1, 2):
        sds = np.array(CROSS_SDS[g], dtype=float) * SCALE
        cov = build_covariance(sds)
        x = np.random.multivariate_normal(
            np.array(CROSS_MEANS[g], dtype=float), cov, size=CROSS_N_PER_GROUP
        )
        for j in range(4):
            x[:, j] = np.clip(x[:, j], LOWER_BOUNDS[j], None)
        blocks.append(x)

    base = np.vstack(blocks)
    labels = np.repeat([0, 1, 2], CROSS_N_PER_GROUP)

    # 昼夜节律振幅：组内独立正态，生成顺序必须在全部基础指标之后
    circadian = np.concatenate(
        [
            np.random.normal(CIRCADIAN_MEANS[g], CIRCADIAN_SDS[g], CROSS_N_PER_GROUP)
            for g in (0, 1, 2)
        ]
    )

    return pd.DataFrame(
        {
            "SDNN": base[:, 0],
            "RMSSD": base[:, 1],
            "CRP": base[:, 2],
            "IL6": base[:, 3],
            "HRV_Circadian_Amplitude": circadian,
            "label": labels,
        }
    )


# =============================================================================
# 三、纵向数据生成
# =============================================================================

def sample_patients(cross: pd.DataFrame, rng: np.random.Generator) -> list[tuple[int, int]]:
    """
    从横断面表中按组抽取纵向虚拟患者的“个体基础常态”。

    纳入标准（仅用于纵向抽样，不改变横断面 900 行）：
      SDNN >= 20 ms 且 RMSSD >= 18 ms。

    返回 [(横断面行号, 组标签), ...]，患者顺序已打乱，避免 patient_id 与标签相关。
    """
    records: list[tuple[int, int]] = []
    for g in (0, 1, 2):
        is_g = cross["label"].to_numpy() == g
        eligible = np.where(
            is_g
            & (cross["SDNN"].to_numpy() >= MIN_BASELINE_SDNN)
            & (cross["RMSSD"].to_numpy() >= MIN_BASELINE_RMSSD)
        )[0]
        n = N_PATIENTS[g]
        if len(eligible) < n:
            raise ValueError(
                f"组 {g} 可用样本不足：需要 {n} 条，符合纳入标准的只有 {len(eligible)} 条。"
            )
        chosen = rng.choice(eligible, size=n, replace=False)
        records.extend((int(i), g) for i in chosen)

    order = rng.permutation(len(records))
    return [records[i] for i in order]


def simulate_patient(
    base_row: np.ndarray,
    group: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    模拟单个患者的 20 天日序列，返回 shape=(20, 4) 的数组
    [SDNN, RMSSD, CRP, IL6]。

    日间波动
    --------
    · HRV（SDNN、RMSSD）：σ = 0.25 × 个体基线值（文献“单次差异可达 50%”的 ±2σ 口径）；
    · CRP：σ = 组总标准差 × sqrt(1 − ICC_CRP)；
    · IL-6：σ = 组总标准差 × sqrt(1 − ICC_IL6)。
    四个指标的日波动按横断面相关阵 R 相关，并叠加 AR(1) 日间持续性。

    双相组监测期（第 15–20 天）
    ---------------------------
    在患者自身前 14 天 log 基线的中位数/标准差上，注入目标 Z 轨迹：
      · 第 15 天：HRV_z ≈ -0.9、Inflam_z ≈ +0.5（轻度病理解离）；
      · 第 16–18 天：HRV_z 逐日降至约 -2.2 / -2.9 / -3.4，Inflam_z 升至 +1.0 / +1.5 / +1.8；
      · 第 19 天：HRV_z 回到约 -0.4、Inflam_z 回到 +0.4，连续计数清零；
      · 第 20 天：回到个体常态。
    该轨迹是规则引擎压力测试参数，不是文献估计值；目的只是保证“连续 3 天触发 + 回升解除”可复现。
    """
    sdnn0, rmssd0, crp0, il60 = base_row

    # 各指标的个体内标准差（向量）
    sigma_within = np.array(
        [
            HRV_WITHIN_CV * sdnn0,
            HRV_WITHIN_CV * rmssd0,
            CROSS_SDS[group][2] * SCALE * np.sqrt(1.0 - ICC_CRP),
            CROSS_SDS[group][3] * SCALE * np.sqrt(1.0 - ICC_IL6),
        ],
        dtype=float,
    )

    # 个体内的 4×4 波动协方差：保留指标间相关结构
    within_cov = build_covariance(sigma_within)
    chol = np.linalg.cholesky(within_cov)

    # AR(1) 日间波动：噪声_t = phi * 噪声_{t-1} + sqrt(1-phi^2) * 白噪声
    innovations = rng.standard_normal((N_DAYS, 4))
    noise = np.zeros((N_DAYS, 4))
    noise[0] = chol @ innovations[0]
    for d in range(1, N_DAYS):
        noise[d] = AR1_PHI * noise[d - 1] + np.sqrt(1.0 - AR1_PHI**2) * (chol @ innovations[d])

    base = np.array([sdnn0, rmssd0, crp0, il60], dtype=float)
    rows: list[np.ndarray] = []

    # 第 1–14 天：基线期，所有人都是“个体基础值 + 相关日波动”
    for day in range(1, BASELINE_DAYS + 1):
        rows.append(np.maximum(base + noise[day - 1], LOWER_BOUNDS))

    if group != 2:
        # 健康组 / 单相组：监测期仍是个体基础值 + 日波动，不注入趋势
        for day in range(MONITOR_START, N_DAYS + 1):
            rows.append(np.maximum(base + noise[day - 1], LOWER_BOUNDS))
        return np.vstack(rows)

    # 双相组：用已实现的前 14 天 log 值估计个体基线与个体内 SD
    # 契约要求 log_RMSSD = ln(RMSSD + 1)，与 log_IL6 = ln(IL6 + 1) 对称。
    v14 = np.vstack(rows)
    log_rmssd = np.log(v14[:, 1] + 1.0)
    log_il6 = np.log(v14[:, 3] + 1.0)
    med_r, sd_r = float(np.median(log_rmssd)), float(np.std(log_rmssd, ddof=1))
    med_i, sd_i = float(np.median(log_il6)), float(np.std(log_il6, ddof=1))
    if not np.isfinite(sd_r) or not np.isfinite(sd_i) or sd_r <= 0 or sd_i <= 0:
        raise ValueError("双相患者基线 log 标准差退化，无法注入 Z 轨迹。")

    # 每个患者抽一组“个体化目标 Z”（围绕群体目标轨迹波动）
    z_hrv = np.array(
        [BD_Z_HRV[k] + rng.normal(0.0, BD_Z_SD[k]) for k in range(N_DAYS - BASELINE_DAYS)]
    )
    z_inflam = np.array(
        [BD_Z_INFLAM[k] + rng.normal(0.0, BD_Z_SD[k]) for k in range(N_DAYS - BASELINE_DAYS)]
    )

    for k, day in enumerate(range(MONITOR_START, N_DAYS + 1)):
        eps_r = rng.normal(0.0, BD_Z_WITHIN_NOISE) * sd_r
        eps_i = rng.normal(0.0, BD_Z_WITHIN_NOISE) * sd_i
        rmssd = float(np.exp(med_r + z_hrv[k] * sd_r + eps_r) - 1.0)
        il6 = float(np.exp(med_i + z_inflam[k] * sd_i + eps_i) - 1.0)
        value = np.array(
            [
                sdnn0 + noise[day - 1, 0],
                rmssd,
                crp0 + noise[day - 1, 2],
                il6,
            ],
            dtype=float,
        )
        rows.append(np.maximum(value, LOWER_BOUNDS))

    return np.vstack(rows)


def compute_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    按 Phase 2 契约计算 HRV_z、Inflam_z、Coupling_Index。

      ① Inflam_z 仅由 IL-6 计算，CRP 只作为模型辅助输入；
      ② log_RMSSD = ln(RMSSD + 1)，log_IL6 = ln(IL6 + 1)；
      ③ 基线 = 该患者第 1–14 天的中位数；分母 = 同一窗口的个体内样本标准差
         （ddof=1）。基线固定在第 1–14 天，第 15–20 天沿用同一基线；
      ④ HRV_z = (当天 log_RMSSD − 基线中位数) / 基线标准差；
         Inflam_z = (当天 log_IL6 − 基线中位数) / 基线标准差；
         Coupling_Index = HRV_z × Inflam_z。
      第 1–14 天没有可用的基线后观测，三列留空（NaN），第 15 天起有值。
    """
    out = df.sort_values(["patient_id", "day_index"]).reset_index(drop=True).copy()
    out["_log_rmssd"] = np.log(out["RMSSD"] + 1.0)
    out["_log_il6"] = np.log(out["IL6"] + 1.0)

    def fixed_stat(series: pd.Series, how: str) -> pd.Series:
        """固定使用该患者第 1–14 天的统计量，第 15–20 天沿用。"""
        base = series.iloc[:BASELINE_DAYS]
        value = base.median() if how == "median" else base.std(ddof=1)
        result = pd.Series(np.nan, index=series.index, dtype=float)
        result.iloc[BASELINE_DAYS:] = float(value)
        return result

    grouped = out.groupby("patient_id", sort=False)
    med_hrv = grouped["_log_rmssd"].transform(lambda s: fixed_stat(s, "median"))
    sd_hrv = grouped["_log_rmssd"].transform(lambda s: fixed_stat(s, "sd"))
    med_il6 = grouped["_log_il6"].transform(lambda s: fixed_stat(s, "median"))
    sd_il6 = grouped["_log_il6"].transform(lambda s: fixed_stat(s, "sd"))

    # 分母为 0 时置空，避免除零（抽样门槛后本数据不会出现）
    sd_hrv = sd_hrv.where(sd_hrv > 0)
    sd_il6 = sd_il6.where(sd_il6 > 0)

    out["HRV_z"] = (out["_log_rmssd"] - med_hrv) / sd_hrv
    out["Inflam_z"] = (out["_log_il6"] - med_il6) / sd_il6
    out["Coupling_Index"] = out["HRV_z"] * out["Inflam_z"]

    return out.drop(columns=["_log_rmssd", "_log_il6"])


def generate_longitudinal_and_backfill(
    cross: pd.DataFrame,
    patients: list[tuple[int, int]],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, int]]:
    """
    一次性生成 900 条日序列，并派生出两个产物：
      1) 50 名纵向患者的 1000×10 纵向表（patient_id = 1001–1050）；
      2) 900×10 横断面回填表（patient_id = 2001–2900，监测期首日 day_index=15 的 Z 快照）。

    关键一致性：50 名纵向患者不是重新模拟的，而是 900 条日序列中的同一个子集，
    因此他们在横断面表中的 Z 值与纵向表 day_index=15 的 Z 值逐值一致。
    """
    rng = np.random.default_rng(LONG_SEED)

    trajectories: dict[int, np.ndarray] = {}
    z15 = np.full((len(cross), 2), np.nan, dtype=float)

    for row_no in range(len(cross)):
        row = cross.iloc[row_no]
        group = int(row["label"])
        base_row = row[["SDNN", "RMSSD", "CRP", "IL6"]].to_numpy(dtype=float)
        values = simulate_patient(base_row, group, rng)
        trajectories[row_no] = values

        # 监测期首日（第 15 天）的 Z 快照：基线正好是前 14 天，与契约完全一致
        log_rmssd_14 = np.log(values[:BASELINE_DAYS, 1] + 1.0)
        log_il6_14 = np.log(values[:BASELINE_DAYS, 3] + 1.0)
        sd_r = float(np.std(log_rmssd_14, ddof=1))
        sd_i = float(np.std(log_il6_14, ddof=1))
        if sd_r <= 0 or sd_i <= 0:
            raise ValueError(f"横断面第 {row_no} 行基线标准差退化，无法计算第 15 天 Z 值。")
        z15[row_no, 0] = (
            np.log(values[BASELINE_DAYS, 1] + 1.0) - np.median(log_rmssd_14)
        ) / sd_r
        z15[row_no, 1] = (
            np.log(values[BASELINE_DAYS, 3] + 1.0) - np.median(log_il6_14)
        ) / sd_i

    # ---------- 纵向表 ----------
    frames = []
    patient_ids: dict[int, int] = {}
    for p, (row_no, group) in enumerate(patients):
        patient_id = LONG_ID_START + p
        patient_ids[row_no] = patient_id
        values = trajectories[row_no]
        frames.append(
            pd.DataFrame(
                {
                    "patient_id": patient_id,
                    "day_index": np.arange(1, N_DAYS + 1),
                    "SDNN": values[:, 0],
                    "RMSSD": values[:, 1],
                    "CRP": values[:, 2],
                    "IL6": values[:, 3],
                    "label": group,
                }
            )
        )

    long_df = compute_derived_columns(pd.concat(frames, ignore_index=True))
    long_df = long_df[LONG_COLUMNS]

    # ---------- 横断面回填表 ----------
    cross_out = cross.copy()
    # ID 在 2001–2900 内随机排列：避免患者编号顺序与标签相关，防止 C 误把 ID 当特征
    cross_out["patient_id"] = np.random.default_rng(CROSS_ID_SEED).permutation(
        np.arange(CROSS_ID_START, CROSS_ID_START + len(cross_out), dtype=int)
    )
    cross_out["HRV_z"] = z15[:, 0]
    cross_out["Inflam_z"] = z15[:, 1]
    cross_out["Coupling_Index"] = z15[:, 0] * z15[:, 1]
    cross_out = cross_out[CROSS_COLUMNS]

    return long_df, cross_out, patient_ids


# =============================================================================
# 四、自检
# =============================================================================

def recompute_z_independent(df: pd.DataFrame) -> float:
    """
    不调用 pandas 的 groupby/rolling，用最朴素的逐患者循环复算三列，
    模拟 A/C 的独立校验，返回最大绝对误差。
    """
    max_err = 0.0
    for _, sub in df.groupby("patient_id"):
        sub = sub.sort_values("day_index").reset_index(drop=True)
        log_hrv = np.log(sub["RMSSD"].to_numpy() + 1.0)
        log_il6 = np.log(sub["IL6"].to_numpy() + 1.0)
        base_hrv = log_hrv[:BASELINE_DAYS]
        base_il6 = log_il6[:BASELINE_DAYS]
        med_hrv = float(np.median(base_hrv))
        sd_hrv = float(np.std(base_hrv, ddof=1))
        med_il6 = float(np.median(base_il6))
        sd_il6 = float(np.std(base_il6, ddof=1))
        for i in range(BASELINE_DAYS, len(sub)):
            hrv_z = (log_hrv[i] - med_hrv) / sd_hrv
            inf_z = (log_il6[i] - med_il6) / sd_il6
            max_err = max(
                max_err,
                abs(hrv_z - sub.loc[i, "HRV_z"]),
                abs(inf_z - sub.loc[i, "Inflam_z"]),
                abs(hrv_z * inf_z - sub.loc[i, "Coupling_Index"]),
            )
    return max_err


def rule_engine_check(df: pd.DataFrame) -> pd.DataFrame:
    """
    模拟 A 的规则引擎：连续 3 天 HRV_z < -1.5 视为触发 POCT；
    触发后只要某天 HRV_z 回到 -1.5 以上，连续计数清零、触发状态解除。
    """
    records = []
    for pid, sub in df.groupby("patient_id"):
        sub = sub.sort_values("day_index").reset_index(drop=True)
        flags = (sub["HRV_z"] < Z_THRESHOLD).fillna(False).to_numpy()

        counter = 0
        run_len = 0
        first_trigger_day = None
        first_release_day = None
        for i, flag in enumerate(flags):
            counter = counter + 1 if flag else 0
            run_len = max(run_len, counter)
            triggered = counter >= CONSECUTIVE_DAYS
            if triggered and first_trigger_day is None:
                first_trigger_day = i + 1
            if first_trigger_day is not None and not triggered and first_release_day is None:
                first_release_day = i + 1

        records.append(
            {
                "patient_id": pid,
                "label": int(sub["label"].iloc[0]),
                "max_consecutive": int(run_len),
                "triggered": bool(first_trigger_day is not None),
                "first_trigger_day": first_trigger_day,
                "first_release_day": first_release_day,
            }
        )

    out = pd.DataFrame(records)
    out["first_trigger_day"] = out["first_trigger_day"].astype("Int64")
    out["first_release_day"] = out["first_release_day"].astype("Int64")
    return out


def cross_sectional_accuracy(cross: pd.DataFrame) -> dict | None:
    """用横断面数据训练 300 树随机森林，复核 75%–90% 目标区间。"""
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import accuracy_score
        from sklearn.model_selection import train_test_split
    except ImportError:
        print("[跳过] 未安装 scikit-learn，无法复核横断面准确率。")
        return None

    y = cross["label"].to_numpy()
    x_all = cross[MODEL_FEATURES].to_numpy()
    x_base = cross[BASE_FEATURES].to_numpy()

    def fit_predict(x: np.ndarray) -> tuple[float, np.ndarray]:
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=0.2, stratify=y, random_state=42
        )
        model = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
        model.fit(x_train, y_train)
        return float(accuracy_score(y_test, model.predict(x_test))), model.feature_importances_

    acc_all, importance = fit_predict(x_all)
    acc_base, _ = fit_predict(x_base)
    return {
        "acc_all": acc_all,
        "acc_base": acc_base,
        "importance": pd.Series(importance, index=MODEL_FEATURES).sort_values(ascending=False),
    }


def run_self_checks(
    cross: pd.DataFrame,
    long_df: pd.DataFrame,
    patient_ids: dict[int, int],
) -> dict:
    """执行结构化自检并打印报告。"""
    print("\n" + "=" * 72)
    print("自检报告")
    print("=" * 72)

    # ---- 1. 形状与列名 ----
    assert cross.shape == (900, 10), f"横断面形状异常：{cross.shape}"
    assert list(cross.columns) == CROSS_COLUMNS, f"横断面列名异常：{list(cross.columns)}"
    assert "HRV_Inflammation_Coupling" not in cross.columns, "旧耦合列未被物理删除"

    expected_rows = sum(N_PATIENTS.values()) * N_DAYS
    assert long_df.shape == (expected_rows, 10), f"纵向形状异常：{long_df.shape}"
    assert list(long_df.columns) == LONG_COLUMNS, f"纵向列名与契约不符：{list(long_df.columns)}"
    print(f"[1] 形状检查通过：横断面 {cross.shape}；纵向 {long_df.shape}")

    # ---- 2. 每人天数、day_index、整数 ID ----
    days_per_patient = long_df.groupby("patient_id").size()
    assert (days_per_patient == N_DAYS).all(), "存在患者天数不足 20 天"
    expected_day_index = long_df.groupby("patient_id").cumcount() + 1
    assert (long_df["day_index"] == expected_day_index).all(), "day_index 不是每人 1–20"
    assert pd.api.types.is_integer_dtype(cross["patient_id"]), "横断面 patient_id 不是整数"
    assert pd.api.types.is_integer_dtype(long_df["patient_id"]), "纵向 patient_id 不是整数"
    assert sorted(long_df["patient_id"].unique()) == list(
        range(LONG_ID_START, LONG_ID_START + sum(N_PATIENTS.values()))
    ), "纵向 patient_id 不是 1001–1050"
    assert sorted(cross["patient_id"].unique()) == list(
        range(CROSS_ID_START, CROSS_ID_START + len(cross))
    ), "横断面 patient_id 不是 2001–2900"
    assert cross["patient_id"].is_unique, "横断面 patient_id 存在重复"
    assert cross["label"].value_counts().sort_index().tolist() == [300, 300, 300], (
        "横断面三组样本数不是各 300"
    )
    assert long_df.groupby("patient_id")["label"].nunique().eq(1).all(), "同一纵向患者的 label 不恒定"
    long_counts = long_df.groupby("label")["patient_id"].nunique().to_dict()
    assert long_counts == N_PATIENTS, f"纵向三组患者数异常：{long_counts}"
    print(
        f"[2] 患者结构检查通过：纵向 {long_df['patient_id'].nunique()} 人 × {N_DAYS} 天，"
        f"ID {LONG_ID_START}–{LONG_ID_START + sum(N_PATIENTS.values()) - 1}；"
        f"横断面 ID {CROSS_ID_START}–{CROSS_ID_START + len(cross) - 1}"
    )

    # ---- 3. 缺失值 ----
    raw_cols = ["SDNN", "RMSSD", "CRP", "IL6", "label"]
    assert not long_df[raw_cols].isna().any().any(), "纵向原始列存在缺失值"
    baseline_days = long_df.groupby("patient_id").cumcount() + 1
    z_cols = ["HRV_z", "Inflam_z", "Coupling_Index"]
    nan_mask = long_df[z_cols].isna().any(axis=1)
    assert (nan_mask == (baseline_days <= BASELINE_DAYS)).all(), "纵向派生列空值位置不符合契约"
    assert not cross[z_cols].isna().any().any(), "横断面回填的 Z 列存在缺失值"
    print("[3] 缺失值检查通过：纵向第 1–14 天派生列为空、第 15–20 天全部有值；横断面 900 行无缺失")

    # ---- 4. Z 值独立复算 ----
    max_err = recompute_z_independent(long_df)
    assert max_err < 1e-9, f"派生列复算误差过大：{max_err}"
    print(f"[4] 纵向派生列独立复算通过：最大绝对误差 = {max_err:.2e}")

    # ---- 5. 两张表的 day 15 一致性 ----
    max_link_err = 0.0
    for row_no, pid in patient_ids.items():
        for col in z_cols:
            v_cross = float(cross.loc[row_no, col])
            v_long = float(
                long_df.loc[
                    (long_df["patient_id"] == pid) & (long_df["day_index"] == MONITOR_START),
                    col,
                ].iloc[0]
            )
            max_link_err = max(max_link_err, abs(v_cross - v_long))
    assert max_link_err < 1e-12, f"横断面与纵向 day 15 的 Z 值不一致：{max_link_err}"
    print(f"[5] 横断面↔纵向一致性通过：50 名患者的 day 15 Z 值最大误差 = {max_link_err:.2e}")

    # ---- 6. 耦合指数恒等式 ----
    assert np.allclose(
        cross["Coupling_Index"], cross["HRV_z"] * cross["Inflam_z"], equal_nan=True
    ), "横断面 Coupling_Index 不等于 HRV_z × Inflam_z"
    assert np.allclose(
        long_df["Coupling_Index"], long_df["HRV_z"] * long_df["Inflam_z"], equal_nan=True
    ), "纵向 Coupling_Index 不等于 HRV_z × Inflam_z"
    print("[6] 耦合指数恒等式通过：Coupling_Index = HRV_z × Inflam_z")

    # ---- 7. 规则引擎触发/解除统计 ----
    stats = rule_engine_check(long_df)
    print("\n[7] 规则引擎模拟（连续 3 天 HRV_z < -1.5 触发，回升解除）：")
    summary_rows = []
    for g in (0, 1, 2):
        sub = stats[stats["label"] == g]
        n_trig = int(sub["triggered"].sum())
        trig_days = sub.loc[sub["triggered"], "first_trigger_day"]
        release_days = sub.loc[sub["triggered"], "first_release_day"]
        summary_rows.append(
            {
                "组别": GROUP_NAMES[g],
                "患者数": len(sub),
                "触发人数": n_trig,
                "首次触发日(范围)": (
                    f"{int(trig_days.min())}–{int(trig_days.max())} 天" if n_trig else "-"
                ),
                "解除日(范围)": (
                    f"{int(release_days.min())}–{int(release_days.max())} 天"
                    if n_trig and release_days.notna().all()
                    else "-"
                ),
            }
        )
    print(pd.DataFrame(summary_rows).to_string(index=False))

    bd_stats = stats[stats["label"] == 2]
    assert bool(bd_stats["triggered"].all()), "存在未触发的双相患者"
    assert int(bd_stats["first_trigger_day"].min()) >= 17, "双相首次触发日早于第 17 天"
    assert bool(bd_stats["first_release_day"].notna().all()), "存在触发后未解除的双相患者"
    assert int(bd_stats["first_release_day"].max()) <= 20, "双相解除日晚于第 20 天"
    non_bd = stats[stats["label"] != 2]
    assert not bool(non_bd["triggered"].any()), "健康/单相组出现误触发"
    print("    15/15 双相患者触发并全部解除；健康组、单相组 0 误触发。")

    # ---- 8. 横断面随机森林可分性 ----
    rf = cross_sectional_accuracy(cross)
    if rf is not None:
        print(
            f"\n[8] 横断面随机森林（300 树，80/20 分层，random_state=42）："
            f"新特征准确率 = {rf['acc_all']:.3f}；仅基础特征 = {rf['acc_base']:.3f}"
        )
        if 0.75 <= rf["acc_all"] <= 0.90:
            print("    新特征准确率落在 75%–90% 目标区间。")
        else:
            print("    [警告] 新特征准确率不在 75%–90% 目标区间。")
        print("\n    特征重要性：")
        print(rf["importance"].round(3).to_string())

    # ---- 9. 关键分布描述 ----
    print("\n[9] 纵向数据关键分布（第 15–20 天）：")
    late = long_df[baseline_days > BASELINE_DAYS]
    desc = late.groupby("label")[["RMSSD", "IL6", "HRV_z", "Inflam_z", "Coupling_Index"]].agg(
        ["mean", "std"]
    )
    print(desc.round(2).to_string())

    return {"rf": rf, "stats": stats, "max_err": max_err, "max_link_err": max_link_err}


# =============================================================================
# 五、主流程
# =============================================================================

def main() -> int:
    print("=" * 72)
    print("双相情感障碍合成数据生成器（B / 王炫宇）—— v5.0 Phase 2 契约版")
    print("=" * 72)

    # ---------- 1. 横断面基础数据 ----------
    print("\n[1/5] 生成横断面基础数据（900 条，保留 v1 分布；ID 在落盘前分配）...")
    cross_base = generate_cross_sectional_base()
    print(f"    基础表：{cross_base.shape}")

    # ---------- 2. 抽样 ----------
    print("\n[2/5] 抽取纵向虚拟患者（20 / 15 / 15，共 50 人）...")
    sample_rng = np.random.default_rng(SAMPLE_SEED)
    patients = sample_patients(cross_base, sample_rng)
    print(f"    已抽取 {len(patients)} 人；纳入标准：SDNN ≥ {MIN_BASELINE_SDNN:.0f}、RMSSD ≥ {MIN_BASELINE_RMSSD:.0f}")

    # ---------- 3. 生成 900 条日序列 + 两张表 ----------
    print("\n[3/5] 生成 900 条 20 天日序列，派生纵向表与横断面回填表...")
    long_df, cross_df, patient_ids = generate_longitudinal_and_backfill(cross_base, patients)
    print(f"    纵向表：{long_df.shape}（10 列）")
    print(f"    横断面表：{cross_df.shape}（10 列，含整数 patient_id）")

    # ---------- 4. 落盘 ----------
    print("\n[4/5] 写出 CSV 与 Excel...")
    cross_path = OUT_DIR / CROSS_CSV
    long_path = OUT_DIR / LONG_CSV
    xlsx_path = OUT_DIR / XLSX_FILE
    cross_df.to_csv(cross_path, index=False, encoding="utf-8-sig")
    long_df.to_csv(long_path, index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        cross_df.to_excel(writer, sheet_name="横断面900", index=False)
        long_df.to_excel(writer, sheet_name="纵向1000", index=False)
    print(f"    已写出：{cross_path.name}")
    print(f"    已写出：{long_path.name}")
    print(f"    已写出：{xlsx_path.name}")

    # ---------- 5. 自检 ----------
    print("\n[5/5] 运行自检...")
    result = run_self_checks(cross_df, long_df, patient_ids)

    stats_path = OUT_DIR / CHECK_CSV
    result["stats"].to_csv(stats_path, index=False, encoding="utf-8-sig")
    print(f"\n规则引擎逐患者统计已写出：{stats_path.name}")

    print("\n" + "=" * 72)
    print("完成。")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
