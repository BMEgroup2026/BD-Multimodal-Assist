# 数据接口契约 (v2.0 - Phase 2 重新冻结)

> **组长提示**：本文件为全组数据交互的唯一标准。Phase 1 的 7 列冻结声明作废。Phase 2 起，所有数据生成、模型训练、规则引擎必须严格遵守以下 v2.0 口径。

## 1. 纵向时序数据集 (bipolar_longitudinal.csv) - 供 A 验证规则引擎
**用途**：验证“14天基线学习 + 连续3天触发”的动态预警逻辑。
**规模**：50 个虚拟患者 × 20 天 = 1000 行。
**表头定义**：
`patient_id`, `day_index`, `SDNN`, `RMSSD`, `CRP`, `IL6`, `HRV_z`, `Inflam_z`, `Coupling_Index`, `label`

**核心计算口径（B 必须在生成脚本中严格执行，A/C 直接读取，严禁自行重算）**：
1. **指标锁定**：`Inflam_z` **仅由 IL-6 计算**（CRP 仅作辅助特征，不进 Z-score）。
2. **强制对数变换**：由于 IL-6 呈严重右偏分布，计算前必须执行 `log_IL6 = ln(IL6 + 1)`。HRV 同理执行 `log_RMSSD = ln(RMSSD + 1)`。
3. **基线与标准差**：基线 = 该患者前 14 天 `log_IL6` 的**中位数**；分母 = 前 14 天 `log_IL6` 的**个体内标准差**。
4. **最终公式**：
   - `HRV_z = (当天 log_RMSSD - 前14天中位数) / 个体内SD`
   - `Inflam_z = (当天 log_IL6 - 前14天中位数) / 个体内SD`
   - `Coupling_Index = HRV_z × Inflam_z`

## 2. 横断面数据集 (bipolar_cross_sectional.csv) - 供 C 训练模型
**用途**：训练多模态随机森林三分类模型。
**规模**：900 条独立样本（健康/单相/双相各 300）。
**表头定义**：
`patient_id`, `SDNN`, `RMSSD`, `CRP`, `IL6`, `HRV_z`, `Inflam_z`, `Coupling_Index`, `HRV_Circadian_Amplitude`, `label`

**注意**：此表中的 `HRV_z`、`Inflam_z`、`Coupling_Index` 列，由 B 从纵向数据的“监测期”快照中提取并回填，**C 严禁在代码中自行计算 Z-score**。

## 3. 模型预测输出契约 (A/C 接口，保持不变)
**文件名**：`model_predictions_A_contract.csv`
**表头**：`patient_id`, `date`, `prob_healthy`, `prob_unipolar`, `prob_bipolar`, `pred_label`
