"""One-shot final test evaluation for frozen project candidates."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import SelectFromModel, SelectKBest
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    recall_score,
    average_precision_score,
    roc_auc_score,
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    CATEGORICAL_FEATURES,
    DATA_PATH,
    NUMERIC_FEATURES,
    PROJECT_ROOT,
    RANDOM_SEED,
    SPLIT_INDEX_PATH,
    TARGET_COLUMN,
)
from src.modeling import _fold_mutual_information
from src.preprocessing import make_model_pipeline, make_preprocessor
from src.splitting import load_or_create_shared_split


RESULTS_PATH = PROJECT_ROOT / "results" / "tables" / "final_test_results.csv"
FIRST_ATTEMPT_MARKER_PATH = PROJECT_ROOT / "results" / "tables" / "final_test_evaluation_once.lock"
SECOND_ATTEMPT_MARKER_PATH = PROJECT_ROOT / "results" / "tables" / "final_test_evaluation_retry_2.lock"
RUN_MARKER_PATH = PROJECT_ROOT / "results" / "tables" / "final_test_evaluation_retry_3.lock"
FROZEN_CANDIDATES_PATH = PROJECT_ROOT / "results" / "tables" / "final_model_candidates_frozen.csv"
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"
REPORT_NOTE_PATH = PROJECT_ROOT / "results" / "final_test_evaluation_attempt_3.md"
DECISION_THRESHOLD = 0.5
EXPECTED_CANDIDATE_ORDER = [
    "Emre_HistGradientBoosting_full",
    "Emre_LogisticRegression_L1_mean_selected",
    "Hamdi_DecisionTree_full",
    "Hamdi_DecisionTree_mutual_info_selected",
]
OUTPUT_COLUMNS = [
    "candidate", "student", "model", "feature_set", "decision_threshold",
    "cv_pr_auc_mean", "cv_pr_auc_std", "cv_recall_mean", "cv_recall_std",
    "cv_f1_mean", "cv_f1_std", "cv_roc_auc_mean", "cv_roc_auc_std",
    "test_pr_auc", "test_recall", "test_f1", "test_roc_auc",
    "test_balanced_accuracy", "cv_minus_test_pr_auc", "test_true_negative",
    "test_false_positive", "test_false_negative", "test_true_positive",
    "onehot_feature_count", "selected_onehot_feature_count",
    "selected_onehot_feature_names", "selected_original_feature_count",
    "selected_original_feature_names", "convergence_warning_count_training_fit",
    "evaluation_status",
]


def _candidate_specs():
    """Return the four candidates frozen from the training CV results."""
    return [
        {
            "candidate": "Emre_HistGradientBoosting_full",
            "student": "Emre",
            "model": "HistGradientBoosting",
            "feature_set": "full",
            "scale_numeric": False,
            "selector": None,
            "estimator": HistGradientBoostingClassifier(
                max_iter=100, max_leaf_nodes=15, class_weight="balanced",
                early_stopping=False, random_state=RANDOM_SEED,
            ),
        },
        {
            "candidate": "Emre_LogisticRegression_L1_mean_selected",
            "student": "Emre",
            "model": "LogisticRegression",
            "feature_set": "selected_mean_threshold",
            "scale_numeric": True,
            "selector": SelectFromModel(
                LinearSVC(
                    C=0.1, penalty="l1", dual=False, class_weight="balanced",
                    tol=0.01, max_iter=5000, random_state=RANDOM_SEED,
                ),
                threshold="mean",
            ),
            "estimator": LogisticRegression(
                C=0.1, class_weight="balanced", solver="liblinear",
                max_iter=2000, random_state=RANDOM_SEED,
            ),
        },
        {
            "candidate": "Hamdi_DecisionTree_full",
            "student": "Hamdi",
            "model": "DecisionTree",
            "feature_set": "full",
            "scale_numeric": False,
            "selector": None,
            "estimator": DecisionTreeClassifier(
                max_depth=8, min_samples_leaf=20, class_weight="balanced",
                random_state=RANDOM_SEED,
            ),
        },
        {
            "candidate": "Hamdi_DecisionTree_mutual_info_selected",
            "student": "Hamdi",
            "model": "DecisionTree",
            "feature_set": "selected_mutual_info_k12",
            "scale_numeric": True,
            "selector": SelectKBest(score_func=_fold_mutual_information, k=12),
            "estimator": DecisionTreeClassifier(
                max_depth=8, min_samples_leaf=20, class_weight="balanced",
                random_state=RANDOM_SEED,
            ),
        },
    ]


def _feature_summary(fitted_pipeline):
    all_encoded = list(fitted_pipeline.named_steps["preprocess"].get_feature_names_out())
    selector = fitted_pipeline.named_steps.get("feature_selection")
    if selector is None:
        selected_encoded = all_encoded
    else:
        selected_encoded = [
            name for name, keep in zip(all_encoded, selector.get_support()) if keep
        ]
    original_names = []
    for column in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
        if any(
            name == f"numeric__{column}"
            or name.startswith(f"categorical__{column}_")
            or name == f"categorical__{column}"
            for name in selected_encoded
        ):
            original_names.append(column)
    return all_encoded, selected_encoded, original_names


def _load_frozen_cv_rows(candidates):
    if not FROZEN_CANDIDATES_PATH.exists():
        raise FileNotFoundError("Freeze the final candidate manifest before test evaluation.")
    frozen = pd.read_csv(FROZEN_CANDIDATES_PATH)
    if len(frozen) != 4 or frozen["candidate"].duplicated().any():
        raise ValueError("Frozen candidate manifest must contain exactly four unique candidates.")
    if frozen["candidate"].tolist() != EXPECTED_CANDIDATE_ORDER:
        raise ValueError("Frozen candidate order differs from the reviewed one-shot order.")
    if [spec["candidate"] for spec in candidates] != EXPECTED_CANDIDATE_ORDER:
        raise ValueError("Code candidate order differs from the frozen manifest.")
    for row, spec in zip(frozen.to_dict("records"), candidates):
        if row["student"] != spec["student"] or row["model"] != spec["model"]:
            raise ValueError(f"Candidate identity mismatch for {spec['candidate']}.")
        if row["feature_set"] != spec["feature_set"]:
            raise ValueError(f"Candidate feature-set mismatch for {spec['candidate']}.")
        if row["frozen_decision_threshold"] != DECISION_THRESHOLD:
            raise ValueError(f"Decision threshold mismatch for {spec['candidate']}.")
        frozen_params = json.loads(row["model_parameters_json"])
        live_params = spec["estimator"].get_params()
        for name, value in frozen_params.items():
            if live_params.get(name) != value:
                raise ValueError(f"Frozen model parameter mismatch: {spec['candidate']} / {name}.")
        selector_json = row["selector_parameters_json"]
        if isinstance(spec["selector"], SelectFromModel):
            selector_params = json.loads(selector_json)
            live_selector = spec["selector"]
            expected = {
                "C": live_selector.estimator.C,
                "penalty": live_selector.estimator.penalty,
                "dual": live_selector.estimator.dual,
                "class_weight": live_selector.estimator.class_weight,
                "tol": live_selector.estimator.tol,
                "max_iter": live_selector.estimator.max_iter,
                "threshold": live_selector.threshold,
            }
            for name, value in expected.items():
                if selector_params.get(name) != value:
                    raise ValueError(f"Frozen selector parameter mismatch: {spec['candidate']} / {name}.")
        elif isinstance(spec["selector"], SelectKBest):
            selector_params = json.loads(selector_json)
            if selector_params.get("k") != spec["selector"].k:
                raise ValueError("Hamdi SelectKBest k differs from the frozen manifest.")
        elif selector_json and not pd.isna(selector_json):
            raise ValueError(f"Unexpected selector for {spec['candidate']}.")
    required_cv = [f"cv_{metric}_{stat}" for metric in ("pr_auc", "recall", "f1", "roc_auc") for stat in ("mean", "std")]
    if frozen[required_cv].isna().any().any():
        raise ValueError("Frozen manifest is missing one or more CV metric fields.")
    return frozen.set_index("candidate")


def run_final_test_evaluation():
    """Fit frozen candidates on training data and evaluate the test set once.

    The final output or marker blocks every later attempt before data loading.
    All model and transformation fitting completes before test predictions.
    """
    if not FIRST_ATTEMPT_MARKER_PATH.exists() or not SECOND_ATTEMPT_MARKER_PATH.exists():
        raise RuntimeError("Both earlier attempt markers must be preserved before the final retry.")
    if RESULTS_PATH.exists() or RUN_MARKER_PATH.exists():
        raise RuntimeError(
            "The authorized third test evaluation has already started or completed; refusing to rerun."
        )
    if matplotlib.get_backend().lower() != "agg":
        raise RuntimeError(f"Expected non-GUI Agg backend before test access; got {matplotlib.get_backend()}.")
    candidates = _candidate_specs()
    frozen_cv = _load_frozen_cv_rows(candidates)
    expected_plot_paths = [
        PLOTS_DIR / f"confusion_matrix_{spec['candidate'].lower()}.png"
        for spec in candidates
    ] + [PLOTS_DIR / "precision_recall_curves_final_candidates.png"]
    if REPORT_NOTE_PATH.exists() or any(path.exists() for path in expected_plot_paths):
        raise RuntimeError("A third-attempt report or plot already exists; refusing to overwrite it.")
    report_fields = {
        "candidate", "cv_pr_auc_mean", "cv_pr_auc_std", "test_pr_auc", "test_recall",
        "test_f1", "test_roc_auc", "test_balanced_accuracy", "cv_minus_test_pr_auc",
        "test_true_negative", "test_false_positive", "test_false_negative", "test_true_positive",
    }
    if not report_fields.issubset(set(OUTPUT_COLUMNS)):
        raise ValueError("Report-note fields do not match the final CSV schema.")
    print(f"Pre-test backend verified: {matplotlib.get_backend()}")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(DATA_PATH)
    shared = load_or_create_shared_split(frame, SPLIT_INDEX_PATH)
    X_train, y_train = shared["X_train"], shared["y_train"]
    X_test, y_test = shared["X_test"], shared["y_test"]

    fitted_candidates = []
    # Fit every frozen pipeline on the training partition before any test prediction.
    for spec in candidates:
        preprocessor = make_preprocessor(
            NUMERIC_FEATURES,
            CATEGORICAL_FEATURES,
            scale_numeric=spec["scale_numeric"],
        )
        pipeline = make_model_pipeline(
            preprocessor,
            spec["estimator"],
            selector=spec["selector"],
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pipeline.fit(X_train, y_train)
        convergence_warning_count = sum(
            "ConvergenceWarning" in item.category.__name__ for item in caught
        )
        all_encoded, selected_encoded, original_names = _feature_summary(pipeline)
        fitted_candidates.append(
            (spec, pipeline, convergence_warning_count, all_encoded, selected_encoded, original_names)
        )

    # Mark the authorized third evaluation immediately before the first test inference.
    RUN_MARKER_PATH.write_text(
        "Authorized third and final test evaluation started after all four frozen candidate pipelines were fit on training data. Earlier attempt records are preserved separately.\n",
        encoding="utf-8",
    )

    result_rows = []
    curve_rows = []
    try:
        for spec, pipeline, warning_count, all_encoded, selected_encoded, original_names in fitted_candidates:
            positive_index = int(np.flatnonzero(pipeline.classes_ == 1)[0])
            # One prediction pass per candidate. All threshold metrics use the fixed 0.5 cutoff.
            positive_scores = pipeline.predict_proba(X_test)[:, positive_index]
            predicted_labels = (positive_scores >= DECISION_THRESHOLD).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_test, predicted_labels, labels=[0, 1]).ravel()

            cv_row = frozen_cv.loc[spec["candidate"]]
            test_pr_auc = average_precision_score(y_test, positive_scores)
            row = {
                "candidate": spec["candidate"],
                "student": spec["student"],
                "model": spec["model"],
                "feature_set": spec["feature_set"],
                "decision_threshold": DECISION_THRESHOLD,
                "cv_pr_auc_mean": cv_row["cv_pr_auc_mean"],
                "cv_pr_auc_std": cv_row["cv_pr_auc_std"],
                "cv_recall_mean": cv_row["cv_recall_mean"],
                "cv_recall_std": cv_row["cv_recall_std"],
                "cv_f1_mean": cv_row["cv_f1_mean"],
                "cv_f1_std": cv_row["cv_f1_std"],
                "cv_roc_auc_mean": cv_row["cv_roc_auc_mean"],
                "cv_roc_auc_std": cv_row["cv_roc_auc_std"],
                "test_pr_auc": test_pr_auc,
                "test_recall": recall_score(y_test, predicted_labels, zero_division=0),
                "test_f1": f1_score(y_test, predicted_labels, zero_division=0),
                "test_roc_auc": roc_auc_score(y_test, positive_scores),
                "test_balanced_accuracy": balanced_accuracy_score(y_test, predicted_labels),
                "cv_minus_test_pr_auc": cv_row["cv_pr_auc_mean"] - test_pr_auc,
                "test_true_negative": int(tn),
                "test_false_positive": int(fp),
                "test_false_negative": int(fn),
                "test_true_positive": int(tp),
                "onehot_feature_count": len(all_encoded),
                "selected_onehot_feature_count": len(selected_encoded),
                "selected_onehot_feature_names": "; ".join(selected_encoded),
                "selected_original_feature_count": len(original_names),
                "selected_original_feature_names": "; ".join(original_names),
                "convergence_warning_count_training_fit": int(warning_count),
                "evaluation_status": "complete",
            }
            result_rows.append(row)
            precision, recall, _ = precision_recall_curve(y_test, positive_scores)
            curve_rows.append((spec["candidate"], precision, recall, test_pr_auc, tn, fp, fn, tp))
    except Exception as exc:
        if result_rows:
            partial = pd.DataFrame(result_rows)
            partial["evaluation_status"] = "partial"
            partial.to_csv(RESULTS_PATH, index=False, encoding="utf-8-sig", float_format="%.6f")
        _write_attempt_failure("test_metrics", exc, len(result_rows))
        raise

    results = pd.DataFrame(result_rows)
    if list(results.columns) != OUTPUT_COLUMNS:
        _write_attempt_failure("output_schema", "Final result columns differ from pre-reviewed schema", len(result_rows))
        raise ValueError("Final result columns differ from the pre-reviewed output schema.")
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False, encoding="utf-8-sig", float_format="%.6f")

    plot_errors = []
    for label, _, _, _, tn, fp, fn, tp in curve_rows:
        try:
            matrix = np.asarray([[tn, fp], [fn, tp]], dtype=int)
            fig, ax = plt.subplots(figsize=(5.2, 4.4))
            sns.heatmap(
                matrix, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["No default", "Default"],
                yticklabels=["No default", "Default"],
            )
            ax.set_title(f"Confusion matrix: {label}\nFinal test; threshold={DECISION_THRESHOLD}")
            ax.set_xlabel("Predicted class")
            ax.set_ylabel("Actual class")
            fig.tight_layout()
            fig.savefig(PLOTS_DIR / f"confusion_matrix_{label.lower()}.png", dpi=160, bbox_inches="tight")
            plt.close(fig)
        except Exception as exc:
            plt.close("all")
            plot_errors.append(f"{label} confusion matrix: {type(exc).__name__}: {exc}")

    try:
        fig, ax = plt.subplots(figsize=(8, 6))
        for label, precision, recall, test_ap, *_ in curve_rows:
            ax.plot(recall, precision, label=f"{label} (test PR-AUC={test_ap:.4f})")
        ax.set_title("Precision-Recall curves for frozen candidates (single final test evaluation)")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / "precision_recall_curves_final_candidates.png", dpi=160, bbox_inches="tight")
        plt.close(fig)
    except Exception as exc:
        plt.close("all")
        plot_errors.append(f"Precision-Recall curve: {type(exc).__name__}: {exc}")

    _write_report_note(results, plot_errors)
    return results


def _write_attempt_failure(stage, error, completed_candidates):
    REPORT_NOTE_PATH.write_text(
        "# Final test evaluation attempt 3 - failed\n\n"
        "Attempt 1 and attempt 2 records are preserved in their separate notes and marker files. "
        "This authorized third attempt did not complete.\n\n"
        f"- Stage: {stage}\n"
        f"- Completed candidate rows: {completed_candidates}\n"
        f"- Error: {type(error).__name__}: {error}\n\n"
        "No retry was started.\n",
        encoding="utf-8",
    )


def _write_report_note(results, plot_errors):
    cv_winner = results.loc[results["cv_pr_auc_mean"].idxmax()]
    test_winner = results.loc[results["test_pr_auc"].idxmax()]
    lines = [
        "# Final test evaluation note",
        "",
        "The candidate list and hyperparameters were frozen from training-only five-fold CV before test evaluation.",
        "Attempt 1 partially accessed the test set and failed on a CV-manifest field-name error. Attempt 2 partially accessed the test set and failed while plotting because Tk/Tcl was unavailable. Both notes and markers remain preserved.",
        "After explicit user authorization, attempt 3 evaluated all four frozen candidates in one Python process. No model, feature, threshold, or parameter was changed after viewing test results.",
        "Recall and F1 use the fixed 0.5 decision threshold. Test metrics are descriptive and were not used to choose a model.",
        "",
        f"- Best CV PR-AUC candidate: {cv_winner['candidate']} ({cv_winner['cv_pr_auc_mean']:.4f} +/- {cv_winner['cv_pr_auc_std']:.4f}).",
        f"- Highest observed test PR-AUC: {test_winner['candidate']} ({test_winner['test_pr_auc']:.4f}); this does not change the frozen selection.",
        f"- Confusion-matrix plot errors: {len([x for x in plot_errors if 'confusion matrix' in x])}.",
        f"- Precision-Recall plot errors: {len([x for x in plot_errors if 'Precision-Recall' in x])}.",
        "",
        "## Candidate results",
        "",
        "| Candidate | CV PR-AUC mean +/- std | Test PR-AUC | Test Recall | Test F1 | Test ROC-AUC | Balanced Accuracy | CV minus test PR-AUC | TN | FP | FN | TP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in results.iterrows():
        lines.append(
            f"| {row['candidate']} | {row['cv_pr_auc_mean']:.4f} +/- {row['cv_pr_auc_std']:.4f} "
            f"| {row['test_pr_auc']:.4f} | {row['test_recall']:.4f} | {row['test_f1']:.4f} "
            f"| {row['test_roc_auc']:.4f} | {row['test_balanced_accuracy']:.4f} "
            f"| {row['cv_minus_test_pr_auc']:.4f} | {int(row['test_true_negative'])} "
            f"| {int(row['test_false_positive'])} | {int(row['test_false_negative'])} | {int(row['test_true_positive'])} |"
        )
    lines.extend([
        "",
        "## Error types",
        "",
        "False positives are non-defaulting borrowers classified as default. False negatives are defaulting borrowers classified as non-default; these are the missed defaults. Counts are in the confusion matrix columns and plots.",
        "",
        "No SHAP analysis or post-test tuning was performed.",
    ])
    if plot_errors:
        lines.extend(["", "## Plot errors", ""])
        lines.extend(f"- {message}" for message in plot_errors)
    REPORT_NOTE_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    completed = run_final_test_evaluation()
    print(completed.to_string(index=False))
