# C任务第三部分：Phase 2契约版结果

## 数据与边界

- 输入：`bipolar_cross_sectional.csv`，B提供的900条独立横断面虚拟样本。
- C直接读取B计算的HRV_z、Inflam_z和Coupling_Index，没有自行重算Z-score。
- 所有数据均为合成数据，结果仅用于方法验证，不能解释为临床诊断效能。

## 实验设置

- 每个patient_id仅一行，按80/20分层划分；patient_id不进入模型。
- HRV单模态：SDNN, RMSSD, HRV_z, HRV_Circadian_Amplitude。
- 双模态：SDNN, RMSSD, CRP, IL6, HRV_z, Inflam_z, Coupling_Index, HRV_Circadian_Amplitude。
- 两种模型使用相同样本划分与随机森林参数。

## 测试集结果

| 模型 | Macro AUC | Accuracy | Balanced accuracy | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| HRV单模态 | 0.905 | 0.767 | 0.767 | 0.762 |
| HRV与炎症双模态 | 0.955 | 0.861 | 0.861 | 0.861 |

双模态相对单模态的Macro AUC差值为+0.049。这是固定随机种子下的一次划分结果，不应据此声称稳定的临床优势。

## 联调接口

- A读取`model_predictions_A_contract.csv`，本文件包含180条保留测试集预测，日期为横断面day-15快照的可配置演示日期。
- D读取`random_forest_hrv_inflammation_multimodal.joblib`与`shap_test_bundle.npz`，特征顺序以两者内保存的feature_names为准。
