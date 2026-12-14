# 数据接口契约 (v2.0 - Phase 2 重新冻结)

> **组长提示**：本文件为全组数据交互的唯一标准。Phase 1 的 7 列冻结声明作废。Phase 2 起，所有数据生成、模型训练、规则引擎必须严格遵守以下 v2.0 口径。

## 1. 纵向时序数据集 (bipolar_longitudinal.csv) - 供 A 验证规则引擎
**用途**：验证“14天基线学习 + 连续3天触发”的动态预警逻辑。
**规模**：50 个虚拟患者 × 20 天 = 1000 行。

| 列名 | 类型 | 说明 | 示例值 |
| :--- | :--- | :--- | :--- |
| `patient_id` | int | 虚拟患者唯一 ID | 1001 |
| `day_index` | int | 监测天数 (1-20)，1-14为基线期，15-20为监测期 | 15 |
| `SDNN` | float | HRV 时域特征 (ms) | 45.2 |
| `RMSSD` | float | HRV 时域特征 (ms) | 38.5 |
| `CRP` | float | C 反应蛋白 (mg/L)，仅作辅助特征 | 1.5 |
| `IL6` | float | 白介素-6 (pg/mL)，**计算 Inflam_z 的唯一来源** | 2.8 |
| `HRV_z` | float | 基于前14天 `log_RMSSD` 中位数和个体内 SD 计算的 Z-score | -1.2 |
| `Inflam_z` | float | 基于前14天 `log_IL6` 中位数和个体内 SD 计算的 Z-score | 1.5 |
| `Coupling_Index`| float | 耦合偏离指数 (`HRV_z` × `Inflam_z`) | -1.8 |
| `label` | int | 疾病标签 (0=健康, 1=单相, 2=双相) | 2 |

**核心计算口径（B 必须在生成脚本中严格执行，A/C 直接读取，严禁自行重算）**：
1. **指标锁定**：`Inflam_z` **仅由 IL-6 计算**（CRP 仅作辅助特征，不进 Z-score）。
2. **强制对数变换**：由于 IL-6 呈严重右偏分布，计算前必须执行 `log_IL6 = ln(IL6 + 1)`。HRV 同理执行 `log_RMSSD = ln(RMSSD + 1)`。
3. **基线与标准差**：基线 = 该患者前 14 天 `log_IL6` 的**中位数**；分母 = 前 14 天 `log_IL6` 的**个体内标准差**。
4. **最终公式**：
   - `HRV_z = (当天 log_RMSSD - 前14天中位数) / 个体内SD`
   - `Inflam_z = (当天 log_IL6 - 前14天中位数) / 个体内SD`
   - `Coupling_Index = HRV_z × Inflam_z`

---

## 2. 横断面数据集 (bipolar_cross_sectional.csv) - 供 C 训练模型
**用途**：训练多模态随机森林三分类模型。
**规模**：900 条独立样本（健康/单相/双相各 300）。

| 列名 | 类型 | 说明 | 示例值 |
| :--- | :--- | :--- | :--- |
| `patient_id` | int | 虚拟患者唯一 ID | 2001 |
| `SDNN` | float | HRV 时域特征 (ms) | 35.2 |
| `RMSSD` | float | HRV 时域特征 (ms) | 28.4 |
| `CRP` | float | C 反应蛋白 (mg/L) | 2.1 |
| `IL6` | float | 白介素-6 (pg/mL) | 3.5 |
| `HRV_z` | float | 监测期快照的 HRV Z-score | -1.8 |
| `Inflam_z` | float | 监测期快照的炎症 Z-score | 1.6 |
| `Coupling_Index`| float | 耦合偏离指数 | -2.88 |
| `HRV_Circadian_Amplitude`| float | 昼夜节律振幅 (日间 SDNN - 夜间 SDNN) | 8.5 |
| `label` | int | 疾病标签 (0=健康, 1=单相, 2=双相) | 1 |

**注意**：此表中的 `HRV_z`、`Inflam_z`、`Coupling_Index` 列，由 B 从纵向数据的“监测期”快照中提取并回填，**C 严禁在代码中自行计算 Z-score**。

---

## 3. 模型预测输出契约 (A/C 接口，保持不变)
**文件名**：`model_predictions_A_contract.csv`

| 列名 | 类型 | 说明 | 示例值 |
| :--- | :--- | :--- | :--- |
| `patient_id` | int | 虚拟患者唯一 ID | 2001 |
| `date` | str | 演示日期 (YYYY-MM-DD) | 2026-04-15 |
| `prob_healthy` | float | 预测为健康的概率 | 0.12 |
| `prob_unipolar`| float | 预测为单相抑郁的概率 | 0.25 |
| `prob_bipolar` | float | 预测为双相障碍的概率 | 0.63 |
| `pred_label` | int | 最终预测标签 | 2 |
