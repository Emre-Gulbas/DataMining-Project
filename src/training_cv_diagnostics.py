"""Training-fold diagnostics and training-only OOF ROC curves.

This module reads only saved training-row positions and never accesses the
saved test positions or final-test artifacts. Existing CV/test result files
are treated as read-only reference material where explicitly stated.
"""
from __future__ import annotations

import ast
import json
import warnings
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score, roc_curve

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, PROJECT_ROOT, SPLIT_INDEX_PATH
from src.interpretation import _training_data_only
from src.modeling import _pipeline, _student_specs


TABLES = PROJECT_ROOT / "results" / "tables"
PLOTS = PROJECT_ROOT / "results" / "plots"
CV_PATH = TABLES / "model_cv_comparison_all.csv"
TUNING_PATH = TABLES / "emre_l1_selector_tuning.csv"
FROZEN_PATH = TABLES / "final_model_candidates_frozen.csv"
FOLD_OUTPUT = TABLES / "training_cv_gap_by_fold.csv"
SUMMARY_OUTPUT = TABLES / "training_cv_gap_summary.csv"
ROC_OUTPUT = TABLES / "roc_curve_auc_summary.csv"
ROC_PLOT = PLOTS / "roc_curves_all_models.png"
METRICS = ("pr_auc", "recall", "f1", "roc_auc")


def _selector_config(student: str, parameters: dict, selected: bool) -> dict | None:
    if not selected:
        return None
    if student == "hamdi":
        return {"k": int(parameters.get("feature_selection__k", 12))}
    threshold = parameters.get("feature_selection__threshold", 1e-5)
    if isinstance(threshold, str) and threshold not in {"mean", "median"}:
        threshold = float(threshold)
    return {
        "C": float(parameters.get("feature_selection__estimator__C", 0.1)),
        "tol": float(parameters.get("feature_selection__estimator__tol", 0.01)),
        "max_iter": int(parameters.get("feature_selection__estimator__max_iter", 5000)),
        "threshold": threshold,
    }


def _build_pipeline(student: str, model_name: str, feature_set: str,
                    parameters: dict, y_train: pd.Series, selector_config: dict | None = None):
    selected = feature_set != "full"
    models, selector, _ = _student_specs(student, y_train, selector_config=selector_config)
    if model_name == "DummyClassifier":
        estimator = DummyClassifier(strategy="prior")
    else:
        estimator = models[model_name][0]
    scale_numeric = model_name in {"KNN", "LogisticRegression"} or selected
    pipeline = _pipeline(estimator, selector=selector if selected else None,
                         scale_numeric=scale_numeric)
    if parameters:
        pipeline.set_params(**parameters)
    return pipeline


def _metric_values(y_true, probabilities, predictions):
    return {
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
    }


def _configuration_rows() -> list[dict]:
    cv = pd.read_csv(CV_PATH)
    rows = []
    for item in cv.to_dict(orient="records"):
        params = ast.literal_eval(item["best_parameters"])
        feature_set = item["feature_set"]
        rows.append({
            "configuration_id": f"{item['student'].title()}_{item['model']}_{feature_set}",
            "student": item["student"].title(),
            "model": item["model"],
            "feature_set": feature_set,
            "feature_count_onehot": int(item["selected_onehot_feature_count"])
                if feature_set == "selected" else int(item["onehot_feature_count"]),
            "parameters": params,
            "selector_config": _selector_config(item["student"], params, feature_set == "selected"),
            "source_cv_row": item,
            "source": "model_cv_comparison_all.csv",
        })

    # Keep the separate frozen threshold=mean L1 candidate visible alongside
    # the primary selected path (threshold=1e-5) without changing either record.
    frozen = pd.read_csv(FROZEN_PATH)
    candidate = frozen.loc[frozen["candidate"] == "Emre_LogisticRegression_L1_mean_selected"]
    if len(candidate) != 1:
        raise ValueError("Expected exactly one frozen threshold=mean Logistic Regression candidate.")
    item = candidate.iloc[0]
    params = json.loads(item["model_parameters_json"])
    selector_json = json.loads(item["selector_parameters_json"])
    selector_config = {
        "C": float(selector_json["C"]),
        "tol": float(selector_json["tol"]),
        "max_iter": int(selector_json["max_iter"]),
        "threshold": selector_json["threshold"],
    }
    tuning = pd.read_csv(TUNING_PATH)
    selected = tuning[(tuning["C"] == selector_config["C"])
                      & (tuning["threshold"].astype(str) == str(selector_config["threshold"]))]
    if len(selected) != 1:
        raise ValueError("Could not uniquely match the frozen threshold=mean candidate to L1 tuning.")
    tuning_row = selected.iloc[0].to_dict()
    rows.append({
        "configuration_id": item["candidate"],
        "student": "Emre",
        "model": "LogisticRegression",
        "feature_set": "selected_mean_threshold",
        "feature_count_onehot": int(item["selected_onehot_feature_count"]),
        "parameters": {
            "model__C": float(params["C"]),
            "feature_selection__estimator__C": selector_config["C"],
            "feature_selection__estimator__tol": selector_config["tol"],
            "feature_selection__estimator__max_iter": selector_config["max_iter"],
            "feature_selection__threshold": selector_config["threshold"],
        },
        "selector_config": selector_config,
        "source_cv_row": tuning_row,
        "source": "final_model_candidates_frozen.csv + emre_l1_selector_tuning.csv",
    })
    return rows


def run_training_diagnostics_and_roc() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit exactly one pipeline per saved training CV fold/configuration."""
    X_train, y_train = _training_data_only()
    with np.load(SPLIT_INDEX_PATH, allow_pickle=False) as saved:
        folds = [(saved[f"cv_{i}_train"].copy(), saved[f"cv_{i}_valid"].copy())
                 for i in range(5)]
    configurations = _configuration_rows()
    fold_rows: list[dict] = []
    oof_results: dict[str, dict] = {}

    for config in configurations:
        scores = np.full(len(y_train), np.nan, dtype=float)
        assigned = np.zeros(len(y_train), dtype=np.int8)
        fold_aucs = []
        fit_seconds = []
        warning_count = 0
        for fold_number, (fit_idx, valid_idx) in enumerate(folds, start=1):
            if np.any(assigned[valid_idx]):
                raise ValueError(f"Overlapping OOF validation positions in fold {fold_number}.")
            estimator = _build_pipeline(
                config["student"].lower(), config["model"], config["feature_set"],
                config["parameters"], y_train,
                selector_config=config["selector_config"],
            )
            started = perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                estimator.fit(X_train.iloc[fit_idx], y_train.iloc[fit_idx])
            fit_seconds.append(perf_counter() - started)
            warning_count += sum(issubclass(w.category, ConvergenceWarning) for w in caught)

            train_prob = estimator.predict_proba(X_train.iloc[fit_idx])[:, 1]
            valid_prob = estimator.predict_proba(X_train.iloc[valid_idx])[:, 1]
            train_pred = estimator.predict(X_train.iloc[fit_idx])
            valid_pred = estimator.predict(X_train.iloc[valid_idx])
            train_metrics = _metric_values(y_train.iloc[fit_idx], train_prob, train_pred)
            valid_metrics = _metric_values(y_train.iloc[valid_idx], valid_prob, valid_pred)
            scores[valid_idx] = valid_prob
            assigned[valid_idx] = 1
            fold_aucs.append(valid_metrics["roc_auc"])
            row = {
                "configuration_id": config["configuration_id"],
                "student": config["student"], "model": config["model"],
                "feature_subset": config["feature_set"],
                "feature_count_onehot": config["feature_count_onehot"],
                "fold": fold_number,
                "training_fold_rows": len(fit_idx),
                "validation_fold_rows": len(valid_idx),
                "fold_fit_seconds": fit_seconds[-1],
                "convergence_warning_count": sum(issubclass(w.category, ConvergenceWarning) for w in caught),
            }
            for metric in METRICS:
                row[f"train_{metric}"] = train_metrics[metric]
                row[f"validation_{metric}"] = valid_metrics[metric]
                row[f"gap_{metric}"] = train_metrics[metric] - valid_metrics[metric]
            fold_rows.append(row)

        if np.isnan(scores).any() or not np.all(assigned == 1):
            raise ValueError(f"OOF predictions do not cover training rows exactly once: {config['configuration_id']}")
        pooled_auc = float(roc_auc_score(y_train, scores))
        fpr, tpr, thresholds = roc_curve(y_train, scores)
        oof_results[config["configuration_id"]] = {
            **config,
            "scores": scores,
            "fpr": fpr,
            "tpr": tpr,
            "pooled_oof_roc_auc": pooled_auc,
            "fold_roc_auc_mean": float(np.mean(fold_aucs)),
            "fold_roc_auc_std": float(np.std(fold_aucs, ddof=0)),
            "fit_seconds_mean": float(np.mean(fit_seconds)),
            "fit_seconds_std": float(np.std(fit_seconds, ddof=0)),
            "convergence_warning_count": warning_count,
        }

    folds_df = pd.DataFrame(fold_rows)
    summary_rows = []
    for config_id, group in folds_df.groupby("configuration_id", sort=False):
        first = group.iloc[0]
        record = {
            "configuration_id": config_id, "student": first["student"],
            "model": first["model"], "feature_subset": first["feature_subset"],
            "feature_count_onehot": int(first["feature_count_onehot"]),
            "mean_fold_fit_seconds": float(group["fold_fit_seconds"].mean()),
            "std_fold_fit_seconds": float(group["fold_fit_seconds"].std(ddof=0)),
            "convergence_warning_count": int(group["convergence_warning_count"].sum()),
        }
        for metric in METRICS:
            record[f"training_{metric}_mean"] = float(group[f"train_{metric}"].mean())
            record[f"training_{metric}_std"] = float(group[f"train_{metric}"].std(ddof=0))
            record[f"cv_{metric}_mean"] = float(group[f"validation_{metric}"].mean())
            record[f"cv_{metric}_std"] = float(group[f"validation_{metric}"].std(ddof=0))
            record[f"gap_{metric}_mean"] = float(group[f"gap_{metric}"].mean())
            record[f"gap_{metric}_std"] = float(group[f"gap_{metric}"].std(ddof=0))
        summary_rows.append(record)
    summary_df = pd.DataFrame(summary_rows)

    # Confirm reproduced validation means/SDs against their frozen CV records.
    source_cv = pd.read_csv(CV_PATH)
    for _, row in summary_df.iterrows():
        source = source_cv[(source_cv.student.str.title() == row.student)
                           & (source_cv.model == row.model)
                           & (source_cv.feature_set == row.feature_subset)]
        if row.feature_subset == "selected_mean_threshold":
            raw = _configuration_rows()[-1]["source_cv_row"]
            source_values = raw
        elif len(source) == 1:
            source_values = source.iloc[0]
        else:
            raise ValueError(f"Expected one saved CV record for {row.configuration_id}.")
        for metric in METRICS:
            for stat in ("mean", "std"):
                observed = row[f"cv_{metric}_{stat}"]
                expected = float(source_values[f"{metric}_{stat}"])
                if not np.isclose(observed, expected, atol=1.1e-5):
                    raise ValueError(f"Reproduced CV {stat} differs from saved record: {row.configuration_id} {metric}.")

    folds_df.to_csv(FOLD_OUTPUT, index=False, float_format="%.8f")
    summary_df.to_csv(SUMMARY_OUTPUT, index=False, float_format="%.8f")
    roc_rows = []
    for result in oof_results.values():
        if result["model"] == "DummyClassifier" and result["feature_set"] == "selected":
            # One identical Dummy baseline per student is sufficient for the plot.
            continue
        if result["model"] == "DummyClassifier":
            subset = "baseline"
        elif result["feature_set"] == "selected_mean_threshold":
            subset = "selected_mean_threshold"
        else:
            subset = result["feature_set"]
        roc_rows.append({
            "configuration_id": result["configuration_id"], "student": result["student"],
            "model": result["model"], "feature_subset": subset,
            "feature_count_onehot": result["feature_count_onehot"],
            "pooled_training_oof_roc_auc": result["pooled_oof_roc_auc"],
            "fold_roc_auc_mean": result["fold_roc_auc_mean"],
            "fold_roc_auc_std": result["fold_roc_auc_std"],
            "oof_rows": len(y_train),
            "source": result["source"],
        })
    roc_df = pd.DataFrame(roc_rows).sort_values("pooled_training_oof_roc_auc", ascending=False)
    roc_df.to_csv(ROC_OUTPUT, index=False, float_format="%.8f")
    _plot_roc(oof_results)
    return folds_df, summary_df, roc_df


def run_oof_roc_only() -> pd.DataFrame:
    """Generate OOF probabilities and ROC curves without training-score work."""
    X_train, y_train = _training_data_only()
    with np.load(SPLIT_INDEX_PATH, allow_pickle=False) as saved:
        folds = [(saved[f"cv_{i}_train"].copy(), saved[f"cv_{i}_valid"].copy())
                 for i in range(5)]
    results = {}
    for config in _configuration_rows():
        scores = np.full(len(y_train), np.nan, dtype=float)
        assigned = np.zeros(len(y_train), dtype=np.int8)
        fold_aucs = []
        for fold_number, (fit_idx, valid_idx) in enumerate(folds, start=1):
            if np.any(assigned[valid_idx]):
                raise ValueError(f"Overlapping OOF validation positions in fold {fold_number}.")
            estimator = _build_pipeline(
                config["student"].lower(), config["model"], config["feature_set"],
                config["parameters"], y_train,
                selector_config=config["selector_config"],
            )
            estimator.fit(X_train.iloc[fit_idx], y_train.iloc[fit_idx])
            valid_prob = estimator.predict_proba(X_train.iloc[valid_idx])[:, 1]
            scores[valid_idx] = valid_prob
            assigned[valid_idx] = 1
            fold_aucs.append(roc_auc_score(y_train.iloc[valid_idx], valid_prob))
        if np.isnan(scores).any() or not np.all(assigned == 1):
            raise ValueError(f"OOF predictions do not cover training rows exactly once: {config['configuration_id']}")
        results[config["configuration_id"]] = {
            **config,
            "scores": scores,
            "fpr": None,
            "tpr": None,
            "pooled_oof_roc_auc": float(roc_auc_score(y_train, scores)),
            "fold_roc_auc_mean": float(np.mean(fold_aucs)),
            "fold_roc_auc_std": float(np.std(fold_aucs, ddof=0)),
        }
        results[config["configuration_id"]]["fpr"], results[config["configuration_id"]]["tpr"], _ = roc_curve(y_train, scores)

    rows = []
    for result in results.values():
        if result["model"] == "DummyClassifier" and result["feature_set"] == "selected":
            continue
        subset = ("baseline" if result["model"] == "DummyClassifier" else
                  "selected_mean_threshold" if result["feature_set"] == "selected_mean_threshold" else
                  result["feature_set"])
        rows.append({
            "configuration_id": result["configuration_id"], "student": result["student"],
            "model": result["model"], "feature_subset": subset,
            "feature_count_onehot": result["feature_count_onehot"],
            "pooled_training_oof_roc_auc": result["pooled_oof_roc_auc"],
            "fold_roc_auc_mean": result["fold_roc_auc_mean"],
            "fold_roc_auc_std": result["fold_roc_auc_std"],
            "oof_rows": len(y_train), "source": result["source"],
        })
    roc_df = pd.DataFrame(rows).sort_values("pooled_training_oof_roc_auc", ascending=False)
    roc_df.to_csv(ROC_OUTPUT, index=False, float_format="%.8f")
    _plot_roc(results)
    return roc_df


def _plot_roc(oof_results: dict[str, dict]) -> None:
    colors = {
        "DummyClassifier": "#555555", "KNN": "#2E86AB", "DecisionTree": "#E07A5F",
        "RandomForest": "#3D9970", "ExtraTrees": "#8064A2", "LogisticRegression": "#C49A00",
        "XGBoost": "#9C4F96", "HistGradientBoosting": "#1B998B",
    }
    fig, axes = plt.subplots(1, 2, figsize=(18, 8), sharex=True, sharey=True)
    for ax, student in zip(axes, ("Emre", "Hamdi")):
        ax.plot([0, 1], [0, 1], color="#202020", linestyle="--", linewidth=1.4,
                label="Random classifier (AUC = 0.500)")
        configs = [r for r in oof_results.values() if r["student"] == student]
        plotted_dummy = False
        for result in configs:
            if result["model"] == "DummyClassifier" and plotted_dummy:
                continue
            if result["model"] == "DummyClassifier":
                plotted_dummy = True
                label = f"Dummy baseline (AUC = {result['pooled_oof_roc_auc']:.3f})"
                style, width = ":", 2.2
            else:
                subset = result["feature_set"]
                subset_label = {
                    "full": "full", "selected": "selected",
                    "selected_mean_threshold": 'selected, L1 threshold="mean"',
                }[subset]
                label = f"{result['model']} — {subset_label} (AUC = {result['pooled_oof_roc_auc']:.3f})"
                style = {"full": "-", "selected": "--", "selected_mean_threshold": ":"}[subset]
                width = 1.65
            ax.plot(result["fpr"], result["tpr"], color=colors[result["model"]],
                    linestyle=style, linewidth=width, alpha=0.88, label=label)
        ax.set_title(f"{student} configurations")
        ax.set_xlabel("False Positive Rate")
        ax.grid(True, linestyle=":", alpha=0.35)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(loc="lower right", fontsize=7.2, frameon=True)
    axes[0].set_ylabel("True Positive Rate")
    fig.suptitle("ROC Curves Across All Models — Training-Only Out-of-Fold Predictions",
                 fontsize=15, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(ROC_PLOT, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--roc-only", action="store_true",
                        help="Regenerate only training-fold OOF ROC curves and their AUC table.")
    args = parser.parse_args()
    if args.roc_only:
        roc_results = run_oof_roc_only()
        print(f"Saved {len(roc_results)} training-only OOF ROC curves; no test rows were loaded.")
    else:
        fold_results, summary_results, roc_results = run_training_diagnostics_and_roc()
        print(f"Saved {len(fold_results)} fold rows for {summary_results.configuration_id.nunique()} configurations.")
        print(f"Saved {len(roc_results)} training-only OOF ROC curves; no test rows were loaded.")
