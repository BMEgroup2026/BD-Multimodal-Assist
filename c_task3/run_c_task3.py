#!/usr/bin/env python3
"""C task 3: Phase-2 random-forest training, evaluation and A/D exports.

C reads B-computed HRV_z, Inflam_z and Coupling_Index. It never recomputes them.
All source data are synthetic; metrics are method demonstrations, not clinical claims.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import date as date_type
from pathlib import Path

import numpy as np
import pandas as pd


TASK_DIR = Path(__file__).resolve().parent
REPO_DIR = TASK_DIR.parent
DEFAULT_INPUT = REPO_DIR / "bipolar_cross_sectional.csv"
DEFAULT_CONFIG = REPO_DIR / "preprocessing_frozen.json"
DEFAULT_OUTPUT = TASK_DIR / "outputs"
LABEL_NAMES = {0: "Healthy", 1: "MDD", 2: "BD"}
HRV_FEATURES = ["SDNN", "RMSSD", "HRV_z", "HRV_Circadian_Amplitude"]
MODEL_NAMES = ["hrv_unimodal", "hrv_inflammation_multimodal"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument(
        "--prediction-date",
        default="2026-04-15",
        help="Demonstration date attached to cross-sectional day-15 snapshots",
    )
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def multimodal_features(config: dict[str, object]) -> list[str]:
    return list(config["feature_columns"])


def model_specs(config: dict[str, object]) -> dict[str, list[str]]:
    multi = multimodal_features(config)
    if not set(HRV_FEATURES).issubset(multi):
        raise ValueError("Frozen feature_columns do not contain the required HRV features")
    return {"hrv_unimodal": HRV_FEATURES.copy(), "hrv_inflammation_multimodal": multi}


def inspect_input(
    source: pd.DataFrame,
    config: dict[str, object],
    input_path: Path,
) -> tuple[pd.DataFrame | None, dict[str, object]]:
    errors: list[str] = []
    frozen = config["source_files"]["cross_sectional"]
    required = list(frozen["columns"])
    missing = [column for column in required if column not in source.columns]
    extra = [column for column in source.columns if column not in required]
    if missing:
        errors.append("Missing required columns: " + ", ".join(missing))
    if extra:
        errors.append("Unexpected columns outside the frozen schema: " + ", ".join(extra))
    if "HRV_Inflammation_Coupling" in source.columns:
        errors.append("Legacy HRV_Inflammation_Coupling is forbidden")

    report: dict[str, object] = {
        "valid": False,
        "rows": int(len(source)),
        "columns": source.columns.tolist(),
        "required_columns": required,
        "missing_columns": missing,
        "extra_columns": extra,
        "errors": errors,
        "warnings": [],
        "z_score_policy": "read_B_supplied_values_only_C_does_not_recompute",
        "coupling_formula": "Coupling_Index = HRV_z * Inflam_z",
    }
    if missing:
        return None, report

    df = source.copy()
    if df.empty:
        errors.append("Input data is empty")
        return None, report
    if len(df) != int(frozen["rows"]):
        errors.append(f"Expected {frozen['rows']} rows, found {len(df)}")
    if list(df.columns) != required:
        errors.append("Column order does not match preprocessing_frozen.json")

    numeric_columns = [column for column in required if column != "patient_id"]
    for column in ["patient_id", *numeric_columns]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    if df[required].isna().any().any():
        errors.append("Frozen cross-sectional input contains missing or non-numeric values")
    elif not np.isfinite(df[required].to_numpy(dtype=float)).all():
        errors.append("Input contains infinite values")

    if df["patient_id"].isna().any() or df["patient_id"].duplicated().any():
        errors.append("patient_id must be non-missing and unique for every independent sample")
    elif not np.equal(df["patient_id"], np.floor(df["patient_id"])).all():
        errors.append("patient_id must contain integer identifiers")

    labels = df["label"].dropna()
    if not labels.isin([0, 1, 2]).all():
        errors.append("label must contain only exact values 0, 1 and 2")
    if sorted(labels.astype(int).unique().tolist()) != [0, 1, 2]:
        errors.append("All three classes must be present")

    if not df[["HRV_z", "Inflam_z", "Coupling_Index"]].isna().any().any():
        expected = df["HRV_z"].to_numpy(dtype=float) * df["Inflam_z"].to_numpy(dtype=float)
        actual = df["Coupling_Index"].to_numpy(dtype=float)
        maximum_error = float(np.max(np.abs(expected - actual)))
        report["coupling_maximum_absolute_error"] = maximum_error
        if not np.allclose(actual, expected, rtol=1e-7, atol=1e-9):
            errors.append("Coupling_Index does not equal HRV_z * Inflam_z")

    if input_path.exists():
        actual_hash = sha256_file(input_path)
        expected_hash = str(frozen["sha256"])
        report["input_sha256"] = actual_hash
        report["frozen_input_sha256"] = expected_hash
        report["hash_matches_frozen_config"] = actual_hash == expected_hash
        if actual_hash != expected_hash:
            errors.append("Input SHA-256 does not match preprocessing_frozen.json")

    try:
        specs = model_specs(config)
        report["feature_sets"] = specs
        if config["id_column"] in specs["hrv_inflammation_multimodal"]:
            errors.append("patient_id must not be a model feature")
    except (KeyError, TypeError, ValueError) as exc:
        errors.append(f"Invalid frozen feature configuration: {exc}")

    if not errors:
        df["patient_id"] = df["patient_id"].astype(int)
        df["label"] = df["label"].astype(int)
        report["patient_counts_by_label"] = {
            str(key): int(value)
            for key, value in df.groupby("label")["patient_id"].nunique().items()
        }
    report["valid"] = not errors
    return (df if not errors else None), report


def split_independent_patients(
    df: pd.DataFrame, test_size: float, random_state: int
) -> tuple[pd.DataFrame, set[int], set[int]]:
    from sklearn.model_selection import train_test_split

    if not df["patient_id"].is_unique:
        raise ValueError("This cross-sectional split requires one row per patient_id")
    train_ids, test_ids = train_test_split(
        df["patient_id"].to_numpy(dtype=int),
        test_size=test_size,
        random_state=random_state,
        stratify=df["label"].to_numpy(dtype=int),
    )
    train_set = set(int(value) for value in train_ids)
    test_set = set(int(value) for value in test_ids)
    if train_set & test_set:
        raise AssertionError("Patient leakage across train/test split")
    result = df.copy()
    result["split"] = np.where(result["patient_id"].isin(test_set), "test", "train")
    return result, train_set, test_set


def evaluate_predictions(y_true: np.ndarray, proba: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro")),
        "macro_auc_ovr": float(
            roc_auc_score(y_true, proba, multi_class="ovr", average="macro")
        ),
    }


def fit_models(
    df: pd.DataFrame,
    config: dict[str, object],
    n_estimators: int,
    random_state: int,
    output_dir: Path,
    config_hash: str,
) -> tuple[dict[str, dict[str, object]], pd.DataFrame, pd.DataFrame]:
    import joblib
    from sklearn.ensemble import RandomForestClassifier

    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]
    x_train = train
    x_test = test
    y_train = train["label"].to_numpy(dtype=int)
    y_test = test["label"].to_numpy(dtype=int)
    predictions: dict[str, dict[str, object]] = {}
    metric_rows: list[dict[str, object]] = []
    importance_rows: list[dict[str, object]] = []

    for model_name, features in model_specs(config).items():
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1,
        )
        model.fit(x_train[features].to_numpy(dtype=float), y_train)
        proba = model.predict_proba(x_test[features].to_numpy(dtype=float))
        if model.classes_.tolist() != [0, 1, 2]:
            raise ValueError(f"Unexpected class order: {model.classes_.tolist()}")
        pred = model.classes_[np.argmax(proba, axis=1)].astype(int)
        metrics = evaluate_predictions(y_test, proba, pred)
        metric_rows.append(
            {
                "model": model_name,
                "n_features": len(features),
                "n_train_rows": int(len(train)),
                "n_test_rows": int(len(test)),
                "n_train_patients": int(train["patient_id"].nunique()),
                "n_test_patients": int(test["patient_id"].nunique()),
                **metrics,
            }
        )
        predictions[model_name] = {"model": model, "proba": proba, "pred": pred}
        for feature, importance in zip(features, model.feature_importances_):
            importance_rows.append(
                {"model": model_name, "feature": feature, "importance": float(importance)}
            )
        joblib.dump(
            {
                "model": model,
                "feature_names": features,
                "class_order": [0, 1, 2],
                "label_names": LABEL_NAMES,
                "random_state": random_state,
                "n_estimators": n_estimators,
                "contract_version": config["contract_version"],
                "config_sha256": config_hash,
                "synthetic_data_only": True,
            },
            output_dir / f"random_forest_{model_name}.joblib",
        )
    return predictions, pd.DataFrame(metric_rows), pd.DataFrame(importance_rows)


def write_prediction_outputs(
    df: pd.DataFrame,
    predictions: dict[str, dict[str, object]],
    config: dict[str, object],
    prediction_date: str,
    output_dir: Path,
) -> None:
    date_type.fromisoformat(prediction_date)
    test = df[df["split"] == "test"]
    base = predictions["hrv_unimodal"]
    multi = predictions["hrv_inflammation_multimodal"]
    comparison = pd.DataFrame(
        {
            "patient_id": test["patient_id"].to_numpy(dtype=int),
            "date": prediction_date,
            "y_true": test["label"].to_numpy(dtype=int),
            "prob_healthy_hrv": base["proba"][:, 0],
            "prob_unipolar_hrv": base["proba"][:, 1],
            "prob_bipolar_hrv": base["proba"][:, 2],
            "pred_label_hrv": base["pred"],
            "prob_healthy_multimodal": multi["proba"][:, 0],
            "prob_unipolar_multimodal": multi["proba"][:, 1],
            "prob_bipolar_multimodal": multi["proba"][:, 2],
            "pred_label_multimodal": multi["pred"],
        }
    )
    comparison.to_csv(
        output_dir / "unimodal_vs_multimodal_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    contract = pd.DataFrame(
        {
            "patient_id": test["patient_id"].to_numpy(dtype=int),
            "date": prediction_date,
            "prob_healthy": multi["proba"][:, 0],
            "prob_unipolar": multi["proba"][:, 1],
            "prob_bipolar": multi["proba"][:, 2],
            "pred_label": multi["pred"].astype(int),
        }
    )
    expected_columns = [
        item["name"] for item in config["prediction_output_contract"]["columns"]
    ]
    if contract.columns.tolist() != expected_columns:
        raise AssertionError("A/C prediction contract mismatch")
    if not np.allclose(
        contract[["prob_healthy", "prob_unipolar", "prob_bipolar"]].sum(axis=1),
        1.0,
        atol=1e-12,
    ):
        raise AssertionError("Prediction probabilities do not sum to 1")
    filename = config["prediction_output_contract"]["filename"]
    contract.to_csv(output_dir / filename, index=False, encoding="utf-8-sig")

    features = multimodal_features(config)
    np.savez_compressed(
        output_dir / "shap_test_bundle.npz",
        X_test=test[features].to_numpy(dtype=float),
        y_test=test["label"].to_numpy(dtype=int),
        feature_names=np.array(features, dtype=str),
        patient_id=test["patient_id"].to_numpy(dtype=int),
        date=np.array([prediction_date] * len(test), dtype=str),
    )


def macro_roc(y_true: np.ndarray, proba: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    from sklearn.metrics import roc_auc_score, roc_curve
    from sklearn.preprocessing import label_binarize

    one_hot = label_binarize(y_true, classes=[0, 1, 2])
    grid = np.linspace(0.0, 1.0, 1001)
    mean_tpr = np.zeros_like(grid)
    for label in [0, 1, 2]:
        fpr, tpr, _ = roc_curve(one_hot[:, label], proba[:, label])
        mean_tpr += np.interp(grid, fpr, tpr)
    mean_tpr /= 3.0
    mean_tpr[0], mean_tpr[-1] = 0.0, 1.0
    score = float(roc_auc_score(y_true, proba, multi_class="ovr", average="macro"))
    return grid, mean_tpr, score


def write_figures(
    df: pd.DataFrame,
    predictions: dict[str, dict[str, object]],
    config: dict[str, object],
    output_dir: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import auc, confusion_matrix, roc_curve
    from sklearn.preprocessing import label_binarize

    test = df[df["split"] == "test"]
    y_true = test["label"].to_numpy(dtype=int)
    colors = {"hrv_unimodal": "#526B7D", "hrv_inflammation_multimodal": "#9D5C2E"}
    labels = {"hrv_unimodal": "HRV only", "hrv_inflammation_multimodal": "HRV + inflammation"}

    fig, axis = plt.subplots(figsize=(7.2, 5.8), constrained_layout=True)
    for model_name in MODEL_NAMES:
        fpr, tpr, score = macro_roc(y_true, predictions[model_name]["proba"])
        axis.plot(fpr, tpr, linewidth=2.4, color=colors[model_name], label=f"{labels[model_name]} (AUC={score:.3f})")
    axis.plot([0, 1], [0, 1], linestyle="--", color="#888888", linewidth=1)
    axis.set(xlabel="False positive rate", ylabel="True positive rate", title="Three-class macro ROC")
    axis.legend(loc="lower right", frameon=False)
    fig.savefig(output_dir / "roc_unimodal_vs_multimodal.png", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.7), constrained_layout=True)
    for axis, model_name in zip(axes, MODEL_NAMES):
        matrix = confusion_matrix(y_true, predictions[model_name]["pred"], labels=[0, 1, 2])
        image = axis.imshow(matrix, cmap="Blues")
        for row in range(3):
            for column in range(3):
                color = "white" if matrix[row, column] > matrix.max() / 2 else "black"
                axis.text(column, row, str(matrix[row, column]), ha="center", va="center", color=color)
        axis.set_xticks([0, 1, 2], ["Healthy", "MDD", "BD"])
        axis.set_yticks([0, 1, 2], ["Healthy", "MDD", "BD"])
        axis.set(xlabel="Predicted", ylabel="True", title=labels[model_name])
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.savefig(output_dir / "confusion_matrix_comparison.png", dpi=220)
    plt.close(fig)

    one_hot = label_binarize(y_true, classes=[0, 1, 2])
    class_titles = {0: "Healthy", 1: "MDD (unipolar)", 2: "BD (bipolar)"}
    class_rows: list[dict[str, object]] = []
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.9), constrained_layout=True)
    for label, axis in zip([0, 1, 2], axes):
        for model_name in MODEL_NAMES:
            fpr, tpr, _ = roc_curve(one_hot[:, label], predictions[model_name]["proba"][:, label])
            score = float(auc(fpr, tpr))
            class_rows.append({"label": label, "class_name": class_titles[label], "model": model_name, "auc": score})
            axis.plot(fpr, tpr, linewidth=2.2, color=colors[model_name], label=f"{labels[model_name]} (AUC={score:.3f})")
        axis.plot([0, 1], [0, 1], linestyle="--", color="#888888", linewidth=1)
        axis.set(xlabel="False positive rate", ylabel="True positive rate", title=class_titles[label])
        axis.legend(loc="lower right", frameon=False, fontsize=9)
    fig.savefig(output_dir / "roc_by_class.png", dpi=220)
    plt.close(fig)
    pd.DataFrame(class_rows).to_csv(output_dir / "roc_by_class_metrics.csv", index=False, encoding="utf-8-sig")

    specs = model_specs(config)
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.8), constrained_layout=True)
    for axis, model_name in zip(axes, MODEL_NAMES):
        model = predictions[model_name]["model"]
        features = specs[model_name]
        importances = np.asarray(model.feature_importances_, dtype=float)
        order = np.argsort(importances)
        sorted_importances = importances[order]
        axis.barh([features[index] for index in order], sorted_importances, color=colors[model_name], alpha=0.9)
        for position, value in enumerate(sorted_importances):
            axis.text(value, position, f" {value:.3f}", va="center", fontsize=9)
        axis.set_xlim(0, max(float(sorted_importances.max()) * 1.20, 0.01))
        axis.set(xlabel="Mean decrease in impurity", title=labels[model_name])
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output_dir / "feature_importance_comparison.png", dpi=220)
    plt.close(fig)


def write_report(
    output_dir: Path,
    metrics: pd.DataFrame,
    input_path: Path,
    config: dict[str, object],
) -> None:
    base = metrics.set_index("model").loc["hrv_unimodal"]
    multi = metrics.set_index("model").loc["hrv_inflammation_multimodal"]
    delta = float(multi.macro_auc_ovr - base.macro_auc_ovr)
    multi_features = ", ".join(multimodal_features(config))
    report = f"""# C任务第三部分：Phase 2契约版结果

## 数据与边界

- 输入：`{input_path.name}`，B提供的900条独立横断面虚拟样本。
- C直接读取B计算的HRV_z、Inflam_z和Coupling_Index，没有自行重算Z-score。
- 所有数据均为合成数据，结果仅用于方法验证，不能解释为临床诊断效能。

## 实验设置

- 每个patient_id仅一行，按80/20分层划分；patient_id不进入模型。
- HRV单模态：{', '.join(HRV_FEATURES)}。
- 双模态：{multi_features}。
- 两种模型使用相同样本划分与随机森林参数。

## 测试集结果

| 模型 | Macro AUC | Accuracy | Balanced accuracy | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| HRV单模态 | {base.macro_auc_ovr:.3f} | {base.accuracy:.3f} | {base.balanced_accuracy:.3f} | {base.macro_f1:.3f} |
| HRV与炎症双模态 | {multi.macro_auc_ovr:.3f} | {multi.accuracy:.3f} | {multi.balanced_accuracy:.3f} | {multi.macro_f1:.3f} |

双模态相对单模态的Macro AUC差值为{delta:+.3f}。这是固定随机种子下的一次划分结果，不应据此声称稳定的临床优势。

## 联调接口

- A读取`model_predictions_A_contract.csv`，本文件包含180条保留测试集预测，日期为横断面day-15快照的可配置演示日期。
- D读取`random_forest_hrv_inflammation_multimodal.joblib`与`shap_test_bundle.npz`，特征顺序以两者内保存的feature_names为准。
"""
    (output_dir / "C_task3_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    config_path = args.config.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    source = pd.read_csv(input_path, encoding="utf-8-sig")
    df, validation = inspect_input(source, config, input_path)
    validation.update(
        {
            "input_file": str(input_path),
            "config_file": str(config_path),
            "config_sha256": sha256_file(config_path),
            "contract_version": config.get("contract_version"),
        }
    )
    (output_dir / "input_validation_report.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if args.validate_only:
        print(json.dumps(validation, ensure_ascii=False, indent=2))
        return
    if df is None:
        raise ValueError("Input violates the frozen Phase-2 contract; see input_validation_report.json")

    df, train_ids, test_ids = split_independent_patients(df, args.test_size, args.random_state)
    df[["patient_id", "label", "split"]].to_csv(
        output_dir / "data_split.csv", index=False, encoding="utf-8-sig"
    )
    config_hash = sha256_file(config_path)
    predictions, metrics, importance = fit_models(
        df, config, args.n_estimators, args.random_state, output_dir, config_hash
    )
    metrics.to_csv(output_dir / "metrics_summary.csv", index=False, encoding="utf-8-sig")
    importance.to_csv(output_dir / "feature_importance.csv", index=False, encoding="utf-8-sig")
    write_prediction_outputs(df, predictions, config, args.prediction_date, output_dir)
    write_figures(df, predictions, config, output_dir)
    write_report(output_dir, metrics, input_path, config)

    import joblib
    import matplotlib
    import sklearn

    manifest = {
        "input_file": str(input_path),
        "input_sha256": sha256_file(input_path),
        "config_file": str(config_path),
        "config_sha256": config_hash,
        "contract_version": config["contract_version"],
        "synthetic_data_only": True,
        "z_scores_recomputed_by_C": False,
        "split_unit": "patient_id (one independent cross-sectional row per ID)",
        "train_patient_count": len(train_ids),
        "test_patient_count": len(test_ids),
        "prediction_rows": len(test_ids),
        "prediction_date": args.prediction_date,
        "feature_sets": model_specs(config),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
            "joblib": joblib.__version__,
        },
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(metrics.to_string(index=False))
    print(f"\nC task outputs written to: {output_dir}")


if __name__ == "__main__":
    main()
