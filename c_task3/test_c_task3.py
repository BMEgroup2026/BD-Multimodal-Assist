#!/usr/bin/env python3
"""Tests for the C Phase-2 pipeline using B's frozen synthetic delivery."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import run_c_task3 as pipeline


TASK_DIR = Path(__file__).resolve().parent
REPO_DIR = TASK_DIR.parent


class ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.input_path = REPO_DIR / "bipolar_cross_sectional.csv"
        cls.config = json.loads(
            (REPO_DIR / "preprocessing_frozen.json").read_text(encoding="utf-8")
        )
        cls.source = pd.read_csv(cls.input_path, encoding="utf-8-sig")

    def test_frozen_delivery_passes(self) -> None:
        validated, report = pipeline.inspect_input(
            self.source, self.config, self.input_path
        )
        self.assertIsNotNone(validated, report["errors"])
        self.assertTrue(report["hash_matches_frozen_config"])
        self.assertEqual(report["rows"], 900)
        self.assertEqual(report["patient_counts_by_label"], {"0": 300, "1": 300, "2": 300})

    def test_identifier_is_not_a_feature(self) -> None:
        specs = pipeline.model_specs(self.config)
        self.assertNotIn("patient_id", specs["hrv_unimodal"])
        self.assertNotIn("patient_id", specs["hrv_inflammation_multimodal"])
        self.assertEqual(
            specs["hrv_inflammation_multimodal"], self.config["feature_columns"]
        )

    def test_bad_coupling_is_rejected(self) -> None:
        changed = self.source.copy()
        changed.loc[changed.index[0], "Coupling_Index"] += 0.1
        validated, report = pipeline.inspect_input(changed, self.config, self.input_path)
        self.assertIsNone(validated)
        self.assertTrue(any("Coupling_Index" in error for error in report["errors"]))

    def test_legacy_coupling_is_rejected(self) -> None:
        changed = self.source.copy()
        changed["HRV_Inflammation_Coupling"] = 0.5
        validated, report = pipeline.inspect_input(changed, self.config, self.input_path)
        self.assertIsNone(validated)
        self.assertTrue(any("Legacy" in error for error in report["errors"]))

    def test_split_has_no_patient_overlap(self) -> None:
        validated, report = pipeline.inspect_input(
            self.source, self.config, self.input_path
        )
        self.assertIsNotNone(validated, report["errors"])
        split, train_ids, test_ids = pipeline.split_independent_patients(
            validated, test_size=0.2, random_state=42
        )
        self.assertTrue(train_ids.isdisjoint(test_ids))
        self.assertEqual((len(train_ids), len(test_ids)), (720, 180))
        self.assertTrue(split.groupby("patient_id")["split"].nunique().eq(1).all())


class EndToEndTest(unittest.TestCase):
    def test_complete_export(self) -> None:
        with tempfile.TemporaryDirectory(prefix=".c_phase2_test_", dir=TASK_DIR) as temporary:
            output = Path(temporary)
            completed = subprocess.run(
                [
                    sys.executable,
                    str(TASK_DIR / "run_c_task3.py"),
                    "--output-dir",
                    str(output),
                    "--n-estimators",
                    "20",
                ],
                cwd=TASK_DIR,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(
                completed.returncode,
                0,
                f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}",
            )
            expected = {
                "input_validation_report.json",
                "data_split.csv",
                "metrics_summary.csv",
                "feature_importance.csv",
                "model_predictions_A_contract.csv",
                "unimodal_vs_multimodal_predictions.csv",
                "roc_unimodal_vs_multimodal.png",
                "roc_by_class.png",
                "roc_by_class_metrics.csv",
                "confusion_matrix_comparison.png",
                "feature_importance_comparison.png",
                "random_forest_hrv_unimodal.joblib",
                "random_forest_hrv_inflammation_multimodal.joblib",
                "shap_test_bundle.npz",
                "C_task3_report.md",
                "run_manifest.json",
            }
            self.assertFalse(expected - {path.name for path in output.iterdir()})

            predictions = pd.read_csv(output / "model_predictions_A_contract.csv")
            self.assertEqual(len(predictions), 180)
            self.assertEqual(
                predictions.columns.tolist(),
                [
                    "patient_id",
                    "date",
                    "prob_healthy",
                    "prob_unipolar",
                    "prob_bipolar",
                    "pred_label",
                ],
            )
            self.assertEqual(predictions["patient_id"].nunique(), 180)
            self.assertTrue(
                np.allclose(
                    predictions[
                        ["prob_healthy", "prob_unipolar", "prob_bipolar"]
                    ].sum(axis=1),
                    1.0,
                    atol=1e-12,
                )
            )
            self.assertTrue(predictions["pred_label"].isin([0, 1, 2]).all())

            split = pd.read_csv(output / "data_split.csv")
            test_ids = set(split.loc[split["split"] == "test", "patient_id"])
            self.assertEqual(set(predictions["patient_id"]), test_ids)
            bundle = np.load(output / "shap_test_bundle.npz")
            self.assertEqual(bundle["X_test"].shape, (180, 8))
            model_bundle = joblib.load(
                output / "random_forest_hrv_inflammation_multimodal.joblib"
            )
            self.assertNotIn("patient_id", model_bundle["feature_names"])
            self.assertEqual(
                bundle["feature_names"].tolist(), model_bundle["feature_names"]
            )
            manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertFalse(manifest["z_scores_recomputed_by_C"])
            self.assertTrue(manifest["synthetic_data_only"])

            analysis = subprocess.run(
                [
                    sys.executable,
                    str(TASK_DIR / "analyze_coupling_increment.py"),
                    "--output-dir",
                    str(output),
                    "--n-estimators",
                    "20",
                    "--n-repeats",
                    "3",
                ],
                cwd=TASK_DIR,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(
                analysis.returncode,
                0,
                f"STDOUT:\n{analysis.stdout}\nSTDERR:\n{analysis.stderr}",
            )
            ablation = pd.read_csv(output / "coupling_ablation_metrics.csv").set_index("model")
            core_metrics = pd.read_csv(output / "metrics_summary.csv").set_index("model")
            self.assertAlmostEqual(
                ablation.loc["multimodal_full", "macro_auc_ovr"],
                core_metrics.loc["hrv_inflammation_multimodal", "macro_auc_ovr"],
                places=12,
            )
            permutation = pd.read_csv(output / "permutation_importance_multimodal.csv")
            self.assertEqual(len(permutation), 8)
            self.assertIn("Coupling_Index", permutation["feature"].tolist())
            for filename in [
                "coupling_ablation_comparison.png",
                "permutation_importance_multimodal.png",
                "coupling_increment_summary.json",
                "coupling_increment_report.md",
            ]:
                self.assertTrue((output / filename).is_file(), filename)


if __name__ == "__main__":
    unittest.main(verbosity=2)
