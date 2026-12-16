#!/usr/bin/env python3
"""Exploratory Coupling_Index ablation and held-out permutation importance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_c_task3 as pipeline


TASK_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=pipeline.DEFAULT_INPUT)
    parser.add_argument("--config", type=Path, default=pipeline.DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=pipeline.DEFAULT_OUTPUT)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-repeats", type=int, default=50)
    return parser.parse_args()


def macro_auc_scorer(model, features: pd.DataFrame, y_true: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    proba = model.predict_proba(features)
    return float(roc_auc_score(y_true, proba, multi_class="ovr", average="macro"))


def write_figures(
    metrics: pd.DataFrame,
    importance: pd.DataFrame,
    output_dir: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {
        "multimodal_full": "Full multimodal",
        "multimodal_without_coupling": "Without Coupling_Index",
    }
    colors = {"multimodal_full": "#9D5C2E", "multimodal_without_coupling": "#526B7D"}
    metric_columns = ["accuracy", "balanced_accuracy", "macro_f1", "macro_auc_ovr"]
    metric_labels = ["Accuracy", "Balanced accuracy", "Macro F1", "Macro AUC"]
    indexed = metrics.set_index("model")
    x = np.arange(len(metric_columns))
    width = 0.36
    fig, axis = plt.subplots(figsize=(10.8, 5.8), constrained_layout=True)
    for offset, model_name in [(-width / 2, "multimodal_full"), (width / 2, "multimodal_without_coupling")]:
        values = indexed.loc[model_name, metric_columns].astype(float).to_numpy()
        bars = axis.bar(x + offset, values, width, label=labels[model_name], color=colors[model_name])
        axis.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    delta = float(
        indexed.loc["multimodal_full", "macro_auc_ovr"]
        - indexed.loc["multimodal_without_coupling", "macro_auc_ovr"]
    )
    axis.set_xticks(x, metric_labels)
    axis.set_ylim(0, 1.08)
    axis.set_ylabel("Held-out score")
    axis.set_title(f"Coupling_Index ablation (Δ Macro AUC = {delta:+.6f})")
    axis.legend(frameon=False, loc="lower right")
    axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output_dir / "coupling_ablation_comparison.png", dpi=220)
    plt.close(fig)

    ordered = importance.sort_values("mean_auc_decrease")
    fig, axis = plt.subplots(figsize=(9.2, 6.2), constrained_layout=True)
    bar_colors = ["#9D5C2E" if feature == "Coupling_Index" else "#526B7D" for feature in ordered["feature"]]
    axis.barh(
        ordered["feature"],
        ordered["mean_auc_decrease"],
        xerr=ordered["std_auc_decrease"],
        color=bar_colors,
        alpha=0.9,
        capsize=3,
    )
    axis.axvline(0, color="#444444", linewidth=1)
    axis.set_xlabel("Macro AUC decrease after permutation (mean ± SD)")
    axis.set_title("Held-out permutation importance: full multimodal model")
    axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output_dir / "permutation_importance_multimodal.png", dpi=220)
    plt.close(fig)


def main() -> None:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.inspection import permutation_importance

    args = parse_args()
    input_path = args.input.expanduser().resolve()
    config_path = args.config.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    source = pd.read_csv(input_path, encoding="utf-8-sig")
    df, validation = pipeline.inspect_input(source, config, input_path)
    if df is None:
        raise ValueError(f"Input validation failed: {validation['errors']}")
    df, train_ids, test_ids = pipeline.split_independent_patients(
        df, test_size=0.2, random_state=args.random_state
    )
    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]
    y_train = train["label"].to_numpy(dtype=int)
    y_test = test["label"].to_numpy(dtype=int)
    full_features = pipeline.multimodal_features(config)
    reduced_features = [feature for feature in full_features if feature != "Coupling_Index"]
    specs = {
        "multimodal_full": full_features,
        "multimodal_without_coupling": reduced_features,
    }
    models = {}
    metric_rows = []
    for model_name, features in specs.items():
        model = RandomForestClassifier(
            n_estimators=args.n_estimators,
            random_state=args.random_state,
            n_jobs=-1,
        )
        model.fit(train[features], y_train)
        proba = model.predict_proba(test[features])
        pred = model.classes_[np.argmax(proba, axis=1)].astype(int)
        models[model_name] = model
        metric_rows.append(
            {
                "model": model_name,
                "n_features": len(features),
                "removed_feature": "none" if model_name == "multimodal_full" else "Coupling_Index",
                "n_train_patients": len(train_ids),
                "n_test_patients": len(test_ids),
                **pipeline.evaluate_predictions(y_test, proba, pred),
            }
        )
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(output_dir / "coupling_ablation_metrics.csv", index=False, encoding="utf-8-sig")
    indexed = metrics.set_index("model")
    deltas = {
        metric: float(indexed.loc["multimodal_full", metric] - indexed.loc["multimodal_without_coupling", metric])
        for metric in ["accuracy", "balanced_accuracy", "macro_f1", "macro_auc_ovr"]
    }

    permutation = permutation_importance(
        models["multimodal_full"],
        test[full_features],
        y_test,
        scoring=macro_auc_scorer,
        n_repeats=args.n_repeats,
        random_state=args.random_state,
        n_jobs=-1,
    )
    importance = pd.DataFrame(
        {
            "feature": full_features,
            "mean_auc_decrease": permutation.importances_mean,
            "std_auc_decrease": permutation.importances_std,
        }
    ).sort_values("mean_auc_decrease", ascending=False)
    importance.to_csv(output_dir / "permutation_importance_multimodal.csv", index=False, encoding="utf-8-sig")
    repeats = pd.DataFrame(permutation.importances.T, columns=full_features)
    repeats.insert(0, "repeat", np.arange(args.n_repeats))
    repeats.to_csv(output_dir / "permutation_importance_repeats.csv", index=False, encoding="utf-8-sig")
    write_figures(metrics, importance, output_dir)

    coupling_row = importance.set_index("feature").loc["Coupling_Index"]
    summary = {
        "synthetic_data_only": True,
        "split": "same_720_train_180_test_independent_patient_ids_for_both_models",
        "random_state": args.random_state,
        "n_estimators": args.n_estimators,
        "permutation_repeats": args.n_repeats,
        "full_minus_without_coupling": deltas,
        "coupling_permutation_mean_auc_decrease": float(coupling_row["mean_auc_decrease"]),
        "coupling_permutation_std_auc_decrease": float(coupling_row["std_auc_decrease"]),
        "interpretation_limit": "single-split exploratory analysis; no causal or clinical inference",
    }
    (output_dir / "coupling_increment_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = f"""# Coupling_Index增量检查（合成数据）

## 同划分消融

完整模型与删除Coupling_Index的模型均使用相同720名训练样本和180名保留测试样本，随机种子为{args.random_state}。

| 指标 | 完整模型 | 删除Coupling_Index | 差值 |
| --- | ---: | ---: | ---: |
| Accuracy | {indexed.loc['multimodal_full', 'accuracy']:.4f} | {indexed.loc['multimodal_without_coupling', 'accuracy']:.4f} | {deltas['accuracy']:+.4f} |
| Balanced accuracy | {indexed.loc['multimodal_full', 'balanced_accuracy']:.4f} | {indexed.loc['multimodal_without_coupling', 'balanced_accuracy']:.4f} | {deltas['balanced_accuracy']:+.4f} |
| Macro F1 | {indexed.loc['multimodal_full', 'macro_f1']:.4f} | {indexed.loc['multimodal_without_coupling', 'macro_f1']:.4f} | {deltas['macro_f1']:+.4f} |
| Macro AUC | {indexed.loc['multimodal_full', 'macro_auc_ovr']:.6f} | {indexed.loc['multimodal_without_coupling', 'macro_auc_ovr']:.6f} | {deltas['macro_auc_ovr']:+.6f} |

## 保留测试集排列重要性

Coupling_Index被打乱后的平均Macro AUC下降为{float(coupling_row['mean_auc_decrease']):+.4f}，{args.n_repeats}次排列的SD为{float(coupling_row['std_auc_decrease']):.4f}。负值表示在该次有限测试集上，打乱后分数平均略升高，不应解释为特征有害。

以上均为单次划分的合成数据探索，不提供因果结论或临床效能证据。
"""
    (output_dir / "coupling_increment_report.md").write_text(report, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
