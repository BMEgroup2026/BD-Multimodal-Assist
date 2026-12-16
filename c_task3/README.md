# C任务第三部分：Phase 2模型训练与联调交付

基于仓库`main`最新版本（获取时HEAD：`5cc98ab`）及`data_format(newest version).md`实现。

## 已完成的C侧工作

- 读取并校验B的`bipolar_cross_sectional.csv`（900行×10列）。
- 校验`preprocessing_frozen.json`中的输入SHA-256、列顺序、标签、独立`patient_id`和耦合乘积。
- 直接读取B计算的`HRV_z`、`Inflam_z`、`Coupling_Index`；C代码不复算Z-score。
- `patient_id`仅作标识，绝不进入模型。
- 在同一80/20分层划分上训练HRV单模态与HRV+炎症双模态随机森林。
- 输出Accuracy、Balanced accuracy、Macro F1、Macro AUC、分类别AUC、ROC、混淆矩阵和特征重要性。
- 输出A的六列预测契约及D所需模型和SHAP测试包。
- 补充同划分Coupling_Index消融与保留测试集排列重要性。

## 复现

在仓库根目录执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r c_task3/requirements.txt
python c_task3/test_c_task3.py
python c_task3/run_c_task3.py
python c_task3/analyze_coupling_increment.py
```

只校验输入、不训练：

```bash
python c_task3/run_c_task3.py --validate-only
```

横断面数据没有真实日期。输出契约中的`date`是可配置演示日期，默认`2026-04-15`；正式联调时可修改：

```bash
python c_task3/run_c_task3.py --prediction-date 2026-04-15
```

## 核心输出

全部位于`c_task3/outputs/`：

- `model_predictions_A_contract.csv`：固定六列、180条保留测试集预测。
- `random_forest_hrv_inflammation_multimodal.joblib`：D使用的双模态模型和特征顺序。
- `shap_test_bundle.npz`：180×8测试输入、标签、ID、演示日期和特征名。
- `metrics_summary.csv`、`roc_by_class_metrics.csv`：整体及分类别指标。
- `roc_unimodal_vs_multimodal.png`、`roc_by_class.png`：宏平均与分类别ROC。
- `confusion_matrix_comparison.png`：单模态／双模态混淆矩阵。
- `feature_importance_comparison.png`：随机森林杂质下降重要性。
- `coupling_ablation_metrics.csv`、`coupling_ablation_comparison.png`：完整模型与删除Coupling_Index模型的同划分对比。
- `permutation_importance_multimodal.csv`、`permutation_importance_multimodal.png`：50次保留测试集排列重要性。
- `input_validation_report.json`、`run_manifest.json`：输入哈希、配置哈希、划分和版本记录。

## A／D联调边界

- A的预测文件遵循六列格式，但当前180行来自横断面测试集（ID 2001–2900），**不能与纵向表1001–1050按ID直接合并**。若A需要50名纵向患者逐日概率，需要另冻结纵向评分输出任务。
- D必须使用模型文件和NPZ内保存的相同`feature_names`顺序；`patient_id`不进入SHAP。
- 新耦合方向为：`HRV_z < 0`且`Inflam_z > 0`时，`Coupling_Index < 0`，越负表示两类偏离叠加越明显。
- 所有结果均来自合成数据，只能表述为方法验证／辅助诊断流程演示，不能宣称临床确诊效能。
