"""Training-only OOF group metrics for the frozen HGB full-feature pipeline."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, PROJECT_ROOT, RANDOM_SEED, SPLIT_INDEX_PATH
from src.interpretation import _training_data_only
from src.preprocessing import make_model_pipeline, make_preprocessor


TABLES = PROJECT_ROOT / "results" / "tables"
PLOTS = PROJECT_ROOT / "results" / "plots"
FROZEN_MANIFEST = TABLES / "final_model_candidates_frozen.csv"
METRICS_PATH = TABLES / "fairness_oof_group_metrics.csv"
GAPS_PATH = TABLES / "fairness_metric_gap_summary.csv"
AGE_PATH = TABLES / "fairness_age_group_metrics.csv"
OOF_COVERAGE_PATH = TABLES / "fairness_oof_coverage.csv"

AGE_BINS = [0, 25, 35, 45, 55, 65, np.inf]
AGE_LABELS = ["<25", "25-34", "35-44", "45-54", "55-64", "65+"]
PROTECTED_ATTRIBUTES = ["AgeGroup", "Education", "MaritalStatus", "HasDependents", "EmploymentType"]
PERFORMANCE_METRICS = ["recall_tpr", "false_positive_rate", "precision", "balanced_accuracy"]


def _load_frozen_hgb_parameters():
    manifest = pd.read_csv(FROZEN_MANIFEST)
    row = manifest.loc[manifest["candidate"] == "Emre_HistGradientBoosting_full"]
    if len(row) != 1 or row.iloc[0]["feature_set"] != "full":
        raise ValueError("Expected exactly one frozen Emre HGB full candidate.")
    params = json.loads(row.iloc[0]["model_parameters_json"])
    threshold = float(row.iloc[0]["frozen_decision_threshold"])
    return params, threshold


def _training_oof_predictions():
    """Fit only the five saved CV training folds; never load test row positions."""
    X_train, y_train = _training_data_only()
    params, threshold = _load_frozen_hgb_parameters()
    with np.load(SPLIT_INDEX_PATH, allow_pickle=False) as split:
        fold_pairs = [(split[f"cv_{fold}_train"].copy(), split[f"cv_{fold}_valid"].copy()) for fold in range(5)]

    scores = np.full(len(X_train), np.nan, dtype=float)
    fold_assignment = np.full(len(X_train), -1, dtype=np.int8)
    for fold, (fit_indices, valid_indices) in enumerate(fold_pairs):
        if np.any(fold_assignment[valid_indices] != -1):
            raise ValueError(f"CV validation positions overlap in fold {fold + 1}.")
        model = HistGradientBoostingClassifier(**params)
        pipeline = make_model_pipeline(
            make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES, scale_numeric=False),
            model,
        )
        pipeline.fit(X_train.iloc[fit_indices], y_train.iloc[fit_indices])
        positive_index = int(np.flatnonzero(pipeline.classes_ == 1)[0])
        scores[valid_indices] = pipeline.predict_proba(X_train.iloc[valid_indices])[:, positive_index]
        fold_assignment[valid_indices] = fold

    if np.isnan(scores).any() or (fold_assignment < 0).any():
        raise ValueError("OOF predictions do not cover each training row exactly once.")
    predictions = (scores >= threshold).astype(np.int8)
    return X_train, y_train.to_numpy(dtype=np.int8), scores, predictions, fold_assignment, params, threshold


def _group_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_rows: int) -> dict:
    positive = y_true == 1
    negative = ~positive
    predicted_positive = y_pred == 1
    tp = int(np.sum(positive & predicted_positive))
    fn = int(np.sum(positive & ~predicted_positive))
    fp = int(np.sum(negative & predicted_positive))
    tn = int(np.sum(negative & ~predicted_positive))
    tpr = tp / (tp + fn) if (tp + fn) else np.nan
    fpr = fp / (fp + tn) if (fp + tn) else np.nan
    precision = tp / (tp + fp) if (tp + fp) else np.nan
    balanced = (tpr + (1 - fpr)) / 2 if np.isfinite(tpr) and np.isfinite(fpr) else np.nan
    return {
        "group_rows": int(n_rows), "default_rows": int(np.sum(positive)),
        "nondefault_rows": int(np.sum(negative)), "default_rate": float(np.mean(positive)),
        "oof_predicted_default_rows": int(np.sum(predicted_positive)),
        "true_positive": tp, "false_negative": fn, "false_positive": fp, "true_negative": tn,
        "recall_tpr": tpr, "false_positive_rate": fpr, "precision": precision,
        "balanced_accuracy": balanced,
    }


def calculate_group_metrics():
    X, y, scores, predictions, fold_assignment, params, threshold = _training_oof_predictions()
    groups = pd.DataFrame(index=np.arange(len(X)))
    groups["AgeGroup"] = pd.cut(X["Age"], bins=AGE_BINS, labels=AGE_LABELS, right=False, include_lowest=True).astype(str)
    for feature in ["Education", "MaritalStatus", "HasDependents", "EmploymentType"]:
        groups[feature] = X[feature].astype("string").fillna("<missing>").astype(str)

    metric_rows = []
    for attribute in PROTECTED_ATTRIBUTES:
        for group in sorted(groups[attribute].unique().tolist(), key=lambda value: (value not in AGE_LABELS, AGE_LABELS.index(value) if value in AGE_LABELS else value)):
            mask = groups[attribute].to_numpy() == group
            values = _group_metrics(y[mask], predictions[mask], int(mask.sum()))
            metric_rows.append({"attribute": attribute, "group": group, **values})
    metrics = pd.DataFrame(metric_rows)
    metrics["default_rate_percent"] = 100 * metrics["default_rate"]
    metrics.to_csv(METRICS_PATH, index=False, encoding="utf-8-sig", float_format="%.6f")
    metrics[metrics["attribute"] == "AgeGroup"].to_csv(AGE_PATH, index=False, encoding="utf-8-sig", float_format="%.6f")

    gap_rows = []
    for attribute, part in metrics.groupby("attribute", sort=False):
        for metric in ["default_rate", *PERFORMANCE_METRICS]:
            nonmissing = part.dropna(subset=[metric])
            if nonmissing.empty:
                continue
            low_idx = nonmissing[metric].idxmin()
            high_idx = nonmissing[metric].idxmax()
            low, high = metrics.loc[low_idx], metrics.loc[high_idx]
            gap_rows.append({"attribute": attribute, "metric": metric, "min_group": low["group"],
                             "min_value": float(low[metric]), "max_group": high["group"],
                             "max_value": float(high[metric]), "absolute_gap": float(high[metric] - low[metric]),
                             "gap_percentage_points": float(100 * (high[metric] - low[metric]))})
    gaps = pd.DataFrame(gap_rows)
    gaps.to_csv(GAPS_PATH, index=False, encoding="utf-8-sig", float_format="%.6f")

    coverage = pd.DataFrame({
        "fold": np.arange(1, 6),
        "oof_validation_rows": np.bincount(fold_assignment, minlength=5),
    })
    coverage["training_rows_total"] = len(y)
    coverage["each_row_predicted_once"] = True
    coverage.to_csv(OOF_COVERAGE_PATH, index=False, encoding="utf-8-sig")
    return metrics, gaps, coverage, params, threshold


def make_plots(metrics: pd.DataFrame):
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, attribute in zip(axes.flat, PROTECTED_ATTRIBUTES):
        part = metrics[metrics["attribute"] == attribute]
        ax.bar(part["group"], part["default_rate"] * 100, color="#4C78A8")
        ax.set_title(attribute)
        ax.set_xlabel("Group")
        ax.set_ylabel("Observed Default=1 rate (%)")
        ax.tick_params(axis="x", rotation=30)
        ax.set_ylim(bottom=0)
    axes.flat[-1].axis("off")
    fig.suptitle("Training data Default prevalence by group (five-fold OOF analysis)")
    fig.tight_layout()
    fig.savefig(PLOTS / "fairness_oof_default_rates.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    display_metrics = [("recall_tpr", "Recall / TPR"), ("false_positive_rate", "False Positive Rate"),
                       ("precision", "Precision"), ("balanced_accuracy", "Balanced Accuracy")]
    x = np.arange(len(display_metrics))
    for ax, attribute in zip(axes.flat, PROTECTED_ATTRIBUTES):
        part = metrics[metrics["attribute"] == attribute].reset_index(drop=True)
        width = min(0.13, 0.72 / max(1, len(part)))
        offsets = np.linspace(-0.36, 0.36, len(part)) if len(part) > 1 else np.array([0.0])
        for group_index, (_, row) in enumerate(part.iterrows()):
            values = [row[metric] for metric, _ in display_metrics]
            ax.bar(x + offsets[group_index], values, width=width, label=row["group"])
        ax.set_xticks(x, [label for _, label in display_metrics], rotation=22, ha="right")
        ax.set_ylim(0, 1)
        ax.set_title(attribute)
        ax.set_ylabel("OOF rate / score")
        ax.legend(title="Group", fontsize=7, title_fontsize=8)
    axes.flat[-1].axis("off")
    fig.suptitle("Frozen HGB full pipeline: training-only five-fold OOF group metrics (threshold=0.5)")
    fig.tight_layout()
    fig.savefig(PLOTS / "fairness_oof_performance_metrics.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    TABLES.mkdir(parents=True, exist_ok=True)
    metrics, gaps, coverage, params, threshold = calculate_group_metrics()
    make_plots(metrics)
    print("Training-only OOF groups:", len(metrics), "rows; CV folds:", len(coverage),
          "coverage:", int(coverage.oof_validation_rows.sum()), "threshold:", threshold)
    print("Parameters:", params)
    print("Group metrics:")
    print(metrics[["attribute", "group", "group_rows", "default_rate", "recall_tpr", "false_positive_rate", "precision", "balanced_accuracy"]].to_string(index=False))
