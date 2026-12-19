"""Audit target leakage and compare reduced-feature classifiers."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbalancedPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "data" / "dataset.csv"
OUTPUT_PATH = ROOT / "reports" / "leakage_audit.json"
MODEL_PATH = ROOT / "reports" / "reduced_feature_model.joblib"
AUDIT_DATASET_PATH = ROOT / "reports" / "leakage_audit_dataset.csv"
RANDOM_STATE = 42
RISK_THRESHOLD = 8
TARGET = "diabetic_risk"

# Every variable used to construct the target, including engineered versions.
RULE_FEATURES = {
    "energy_kcal",
    "carbohydrates_g",
    "sugars_g",
    "fiber_g",
    "proteins_g",
    "nova_group",
    "nutriscore_numeric",
    "glycemic_load",
    "sugar_fiber_ratio",
    "sugar_category",
    "is_high_sugar",
    "is_high_fiber",
}

NUMERIC_FEATURES = [
    "fat_g",
    "saturated_fat_g",
    "salt_g",
    "additives_count",
    "is_organic",
]
CATEGORICAL_FEATURES = ["category"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def normalize_product_name(value: Any) -> str:
    """Normalize a product name for source-local duplicate detection."""
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    return " ".join(re.findall(r"\w+", text, flags=re.UNICODE))


def deduplicate_products(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Deduplicate by normalized name within each source before splitting."""
    required = {"source", "product_name"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns required for deduplication: {sorted(missing)}")

    result = frame.copy()
    result["_dedup_key"] = result["product_name"].map(normalize_product_name)
    empty_names = result["_dedup_key"].eq("")
    if empty_names.any():
        raise ValueError(f"Cannot deduplicate {int(empty_names.sum())} rows with empty product names")

    before = len(result)
    result["_source_key"] = result["source"].astype(str).str.strip().str.casefold()
    result = result.drop_duplicates(
        subset=["_source_key", "_dedup_key"], keep="first"
    ).drop(columns=["_source_key", "_dedup_key"])
    return result.reset_index(drop=True), before - len(result)


def make_rule_predictions(frame: pd.DataFrame) -> np.ndarray:
    """Reproduce the documented score rule; this is not an independent label."""
    score = pd.Series(0, index=frame.index, dtype="int64")
    sugars = frame["sugars_g"].fillna(0)
    carbohydrates = frame["carbohydrates_g"].fillna(0)
    fiber = frame["fiber_g"].fillna(0)
    proteins = frame["proteins_g"].fillna(0)
    energy = frame["energy_kcal"].fillna(0)
    nova = frame["nova_group"].fillna(1)
    nutriscore = frame["nutriscore_numeric"].fillna(3)
    glycemic_load = sugars * carbohydrates / 100

    score += (sugars > 10).astype(int) * 3
    score += (sugars > 5).astype(int)
    score += (carbohydrates > 45).astype(int) * 2
    score += (glycemic_load > 20).astype(int) * 3
    score += (nova == 4).astype(int) * 2
    score += (nova == 3).astype(int)
    score += (nutriscore == 5).astype(int) * 2
    score += (nutriscore == 4).astype(int)
    score += (energy > 400).astype(int)
    score -= (fiber > 5).astype(int) * 2
    score -= (fiber > 3).astype(int)
    score -= (proteins > 15).astype(int)
    return (score >= RISK_THRESHOLD).astype(int).to_numpy()


def make_pipeline(estimator: Any) -> ImbalancedPipeline:
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
    return ImbalancedPipeline(
        [
            ("preprocessor", preprocessor),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("estimator", estimator),
        ]
    )


def select_f1_threshold(y_true: pd.Series, probabilities: np.ndarray) -> float:
    thresholds = np.unique(np.concatenate(([0.0], probabilities, [1.0])))
    return max(
        thresholds,
        key=lambda threshold: (
            f1_score(y_true, probabilities >= threshold, zero_division=0),
            threshold,
        ),
    )


def metric_set(y_true: pd.Series, predictions: np.ndarray) -> dict[str, Any]:
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    return {
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "confusion_matrix_tn_fp_fn_tp": matrix.tolist(),
    }


def probability_metrics(y_true: pd.Series, probabilities: np.ndarray) -> dict[str, float]:
    return {
        "pr_auc": float(average_precision_score(y_true, probabilities)),
    }


def run_audit(dataset_path: Path = DATASET_PATH) -> dict[str, Any]:
    original_frame = pd.read_csv(dataset_path)
    original_rows = len(original_frame)
    original_y = original_frame[TARGET].astype(int)
    original_rule_y = make_rule_predictions(original_frame)
    mismatch_mask = original_y.to_numpy() != original_rule_y
    calculated_glycemic_load = (
        original_frame["sugars_g"].fillna(0)
        * original_frame["carbohydrates_g"].fillna(0)
        / 100
    )
    glycemic_load_mismatch_count = int(
        (
            ~np.isclose(
                original_frame["glycemic_load"].fillna(0),
                calculated_glycemic_load,
                rtol=1e-9,
                atol=1e-9,
            )
        ).sum()
    )
    mismatch_rows = original_frame.loc[
        mismatch_mask, ["source", "product_name", TARGET]
    ].copy()
    mismatch_rows["rule_label"] = original_rule_y[mismatch_mask]

    frame = original_frame
    frame, duplicates_removed = deduplicate_products(frame)
    frame["glycemic_load"] = (
        frame["sugars_g"].fillna(0)
        * frame["carbohydrates_g"].fillna(0)
        / 100
    )

    required_columns = set(FEATURES + [
        "source",
        "product_name",
        TARGET,
        "energy_kcal",
        "carbohydrates_g",
        "sugars_g",
        "fiber_g",
        "proteins_g",
        "nova_group",
        "nutriscore_numeric",
    ])
    missing_columns = required_columns.difference(frame.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    leakage_in_features = set(FEATURES).intersection(RULE_FEATURES)
    if leakage_in_features:
        raise AssertionError(f"Target-rule features remain in X: {sorted(leakage_in_features)}")

    # Regenerate y from the documented rule, correcting the stale source label if needed.
    y = pd.Series(make_rule_predictions(frame), index=frame.index, name=TARGET)
    frame[TARGET] = y

    X = frame[FEATURES].copy()
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_validation, y_train, y_validation = train_test_split(
        X_temp,
        y_temp,
        test_size=0.1765,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    estimators = {
        "logistic_regression": LogisticRegression(
            max_iter=2000, random_state=RANDOM_STATE
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }
    scoring = {
        "f1": "f1",
        "recall": "recall",
        "precision": "precision",
    }
    naive_model = DummyClassifier(strategy="constant", constant=1)
    naive_cv = cross_validate(
        naive_model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False,
    )
    naive_model.fit(X_train, y_train)
    naive_test_predictions = naive_model.predict(X_test)

    results: dict[str, Any] = {
        "random_state": RANDOM_STATE,
        "target_definition": (
            "Rule-derived synthetic label: score >= 8. It is not a clinical outcome."
        ),
        "label_rule_mismatches_corrected": int(mismatch_mask.sum()),
        "label_rule_mismatch_examples": mismatch_rows.to_dict(orient="records"),
        "stored_glycemic_load_formula_mismatches": glycemic_load_mismatch_count,
        "original_rows": int(original_rows),
        "deduplicated_rows": int(len(frame)),
        "source_rows_after_deduplication": {
            str(source): int(count)
            for source, count in frame["source"].value_counts().items()
        },
        "duplicates_removed_before_split": int(duplicates_removed),
        "duplicate_key": "normalized product_name within source (stable source IDs unavailable in dataset.csv)",
        "rule_features_excluded_from_X": sorted(RULE_FEATURES),
        "features_used": FEATURES,
        "class_distribution": {
            str(label): int(count) for label, count in y.value_counts().items()
        },
        "split_sizes": {
            "train": int(len(X_train)),
            "validation": int(len(X_validation)),
            "test": int(len(X_test)),
        },
        "baseline_rule": {},
        "baseline_naive": {
            "meaning": "Always predicts class 1; no features or fitted decision threshold.",
            "cv_train_mean": {
                metric: float(np.mean(naive_cv[f"test_{metric}"]))
                for metric in scoring
            },
            "test": metric_set(y_test, naive_test_predictions),
        },
        "models": {},
        "selected_model": None,
        "test_set_used_for": "one final evaluation after CV model selection and validation threshold tuning",
    }

    # The fixed rule is the label generator; this result is a consistency check,
    # not evidence of predictive performance.
    rule_prediction = pd.Series(make_rule_predictions(frame), index=frame.index)
    rule_test_mask = y_test.index
    results["baseline_rule"] = {
        "meaning": "Tautological reference: same documented rule used to create y.",
        "cv_train_mean": {
            metric: float(np.mean([
                metric_set(y_train.iloc[validation_idx],
                           rule_prediction.loc[y_train.index[validation_idx]].to_numpy())[metric]
                for _, validation_idx in cv.split(X_train, y_train)
            ]))
            for metric in ("f1", "recall", "precision")
        },
        "test": metric_set(
            y_test, rule_prediction.loc[rule_test_mask].to_numpy()
        ),
    }

    for name, estimator in estimators.items():
        pipeline = make_pipeline(estimator)
        cv_results = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            return_train_score=False,
        )
        pipeline.fit(X_train, y_train)
        validation_probabilities = pipeline.predict_proba(X_validation)[:, 1]
        threshold = float(select_f1_threshold(y_validation, validation_probabilities))
        validation_predictions = validation_probabilities >= threshold

        # The test set is evaluated once for each prespecified candidate model.
        test_probabilities = pipeline.predict_proba(X_test)[:, 1]
        test_predictions = test_probabilities >= threshold
        results["models"][name] = {
            "cv_train_mean": {
                metric: float(np.mean(cv_results[f"test_{metric}"]))
                for metric in scoring
            },
            "cv_train_std": {
                metric: float(np.std(cv_results[f"test_{metric}"], ddof=1))
                for metric in scoring
            },
            "validation_threshold_max_f1": threshold,
            "validation": metric_set(y_validation, validation_predictions),
            "test": metric_set(y_test, test_predictions),
            "test_probability_metrics": probability_metrics(
                y_test, test_probabilities
            ),
        }

    selected_name = max(
        estimators,
        key=lambda name: results["models"][name]["cv_train_mean"]["f1"],
    )
    results["selected_model"] = selected_name

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(AUDIT_DATASET_PATH, index=False)
    selected_pipeline = make_pipeline(estimators[selected_name])
    selected_pipeline.fit(X_train, y_train)
    selected_test_results = results["models"][selected_name]
    joblib.dump(
        {
            "pipeline": selected_pipeline,
            "features": FEATURES,
            "threshold": results["models"][selected_name][
                "validation_threshold_max_f1"
            ],
            "model_type": "RandomForestClassifier",
            "version": "2.0.0-experimental",
            "training_date": pd.Timestamp.now(tz="UTC").date().isoformat(),
            "evaluation": {
                **selected_test_results["test"],
                **selected_test_results["test_probability_metrics"],
            },
            "target_note": (
                "Research-only model against a synthetic rule-derived target; "
                "not suitable for clinical or product-risk claims."
            ),
        },
        MODEL_PATH,
    )

    OUTPUT_PATH.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return results


if __name__ == "__main__":
    report = run_audit()
    print(json.dumps(report, indent=2, ensure_ascii=False))
