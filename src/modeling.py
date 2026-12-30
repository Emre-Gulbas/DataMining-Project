"""Student-specific, leakage-safe model selection on shared training CV folds."""
from __future__ import annotations

import warnings
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import SelectFromModel, SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RANDOM_SEED,
    SCORING,
)
from src.preprocessing import make_model_pipeline, make_preprocessor


def _fold_mutual_information(X, y):
    """Estimate mutual information on a deterministic, stratified fold sample.

    Sampling is restricted to the selector's current training fold. It keeps
    feature ranking practical for 160k-row folds while preserving the fold's
    class balance. The selector itself is still fit separately inside each CV
    pipeline fit.
    """
    if len(y) > 20_000:
        sample_indices, _ = train_test_split(
            np.arange(len(y)), train_size=20_000, random_state=RANDOM_SEED,
            stratify=np.asarray(y),
        )
        X = X[sample_indices]
        y = np.asarray(y)[sample_indices]
    return mutual_info_classif(X, y, random_state=RANDOM_SEED)


class PriorAdjustedKNN(ClassifierMixin, BaseEstimator):
    """KNN with deterministic, fold-local majority undersampling.

    Only rows passed to ``fit`` are balanced to a 1:1 ratio. Validation rows
    are never resampled. The fitted prior correction is based on that fold's
    sampled training data.
    """

    def __init__(self, n_neighbors=15, weights="distance", p=2, n_jobs=-1,
                 max_samples_per_class=3000, random_state=RANDOM_SEED):
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.p = p
        self.n_jobs = n_jobs
        self.max_samples_per_class = max_samples_per_class
        self.random_state = random_state

    def fit(self, X, y):
        labels = np.asarray(y)
        classes, counts = np.unique(labels, return_counts=True)
        if len(classes) != 2:
            raise ValueError("PriorAdjustedKNN requires two target classes.")
        minority_label = classes[np.argmin(counts)]
        majority_label = classes[np.argmax(counts)]
        minority_indices = np.flatnonzero(labels == minority_label)
        majority_indices = np.flatnonzero(labels == majority_label)
        rng = np.random.RandomState(self.random_state)
        sample_count = min(len(minority_indices), self.max_samples_per_class)
        sampled_minority = rng.choice(minority_indices, size=sample_count, replace=False)
        sampled_majority = rng.choice(majority_indices, size=sample_count, replace=False)
        fit_indices = np.sort(np.concatenate([sampled_minority, sampled_majority]))
        X_fit = X[fit_indices]
        y_fit = labels[fit_indices]
        self.classifier_ = KNeighborsClassifier(
            n_neighbors=self.n_neighbors,
            weights=self.weights,
            p=self.p,
            n_jobs=self.n_jobs,
        ).fit(X_fit, y_fit)
        self.classes_ = self.classifier_.classes_
        fit_counts = np.asarray([(y_fit == label).sum() for label in self.classes_], dtype=float)
        self.class_prior_ = fit_counts / fit_counts.sum()
        self.n_features_in_ = self.classifier_.n_features_in_
        self.n_training_rows_ = len(fit_indices)
        return self

    def predict_proba(self, X):
        if getattr(self, "_cached_X", None) is X:
            return self._cached_probability
        posterior = self.classifier_.predict_proba(X)
        adjusted = posterior / self.class_prior_
        self._cached_X = X
        self._cached_probability = adjusted / adjusted.sum(axis=1, keepdims=True)
        return self._cached_probability

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class FoldBalancedXGBClassifier(XGBClassifier):
    """Set XGBoost's positive-class weight from the current fit labels only."""

    def fit(self, X, y, **kwargs):
        labels = np.asarray(y)
        positive_count = int((labels == 1).sum())
        negative_count = int((labels == 0).sum())
        if positive_count == 0 or negative_count == 0:
            raise ValueError("XGBoost fold fit requires both target classes.")
        self.set_params(scale_pos_weight=negative_count / positive_count)
        self.fold_scale_pos_weight_ = negative_count / positive_count
        return super().fit(X, y, **kwargs)


def _pipeline(estimator, selector=None, scale_numeric=True):
    preprocessor = make_preprocessor(
        NUMERIC_FEATURES, CATEGORICAL_FEATURES, scale_numeric=scale_numeric
    )
    return make_model_pipeline(preprocessor, estimator, selector=selector)


def tune_emre_l1_selector(X_train, y_train, cv_splits, results_path=None):
    """Tune L1 selector C/threshold on shared CV folds using PR-AUC only.

    Tolerance and iteration budget are fixed at a more forgiving convergence
    setting for this diagnostic grid. The downstream estimator is a fixed,
    balanced Logistic Regression so this step isolates selector settings.
    """
    candidates = [
        {"C": C, "tol": 1e-2, "max_iter": 5000, "threshold": threshold}
        for C in (0.1, 1.0)
        for threshold in (1e-5, "mean")
    ]
    rows = []
    for candidate in candidates:
        selector = SelectFromModel(
            LinearSVC(
                C=candidate["C"], penalty="l1", dual=False,
                class_weight="balanced", tol=candidate["tol"],
                max_iter=candidate["max_iter"], random_state=RANDOM_SEED,
            ),
            threshold=candidate["threshold"],
        )
        pipeline = _pipeline(
            LogisticRegression(
                C=0.1, class_weight="balanced", solver="liblinear",
                max_iter=2000, random_state=RANDOM_SEED,
            ),
            selector=selector,
            scale_numeric=True,
        )
        search = GridSearchCV(
            pipeline, param_grid={}, scoring=SCORING, refit="pr_auc",
            cv=cv_splits, n_jobs=1, return_train_score=False, error_score="raise",
        )
        started = perf_counter()
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always", ConvergenceWarning)
            search.fit(X_train, y_train)
        elapsed = perf_counter() - started
        warning_count = sum(
            issubclass(item.category, ConvergenceWarning) for item in caught_warnings
        )
        best = search.best_index_
        metric_values = {}
        for metric in SCORING:
            scores = np.asarray(
                [search.cv_results_[f"split{fold}_test_{metric}"][best] for fold in range(5)],
                dtype=float,
            )
            metric_values[f"{metric}_mean"] = float(scores.mean())
            metric_values[f"{metric}_std"] = float(scores.std(ddof=0))
        _, selected, originals = _feature_names(search.best_estimator_)
        rows.append({
            **candidate,
            **metric_values,
            "selected_onehot_feature_count": len(selected),
            "selected_original_feature_count": len(originals),
            "selected_original_feature_names": "; ".join(originals),
            "cv_search_seconds": float(elapsed),
            "convergence_warning_count": int(warning_count),
        })
        print(
            "Emre L1 selector candidate "
            f"C={candidate['C']}, threshold={candidate['threshold']}: "
            f"PR-AUC={metric_values['pr_auc_mean']:.4f} +/- "
            f"{metric_values['pr_auc_std']:.4f}; warnings={warning_count}; "
            f"selected={len(selected)} one-hot/{len(originals)} original"
        )

    results = pd.DataFrame(rows)
    eligible = results[results["convergence_warning_count"] == 0]
    if eligible.empty:
        best_row = results.sort_values("pr_auc_mean", ascending=False).iloc[0]
        print("No L1 selector candidate converged in every fit; best PR-AUC candidate retained with warning.")
    else:
        best_row = eligible.sort_values("pr_auc_mean", ascending=False).iloc[0]
    config = {
        "C": float(best_row["C"]),
        "tol": float(best_row["tol"]),
        "max_iter": int(best_row["max_iter"]),
        "threshold": best_row["threshold"],
    }
    results["selected_for_followup"] = (
        (results["C"] == config["C"])
        & (results["tol"] == config["tol"])
        & (results["max_iter"] == config["max_iter"])
        & (results["threshold"].astype(str) == str(config["threshold"]))
    )
    if results_path is not None:
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(results_path, index=False, encoding="utf-8-sig", float_format="%.5f")
    return config, results


def _student_specs(student, y_train, selector_config=None):
    """Return baseline, full-feature, and selected-feature estimator grids."""
    if student == "hamdi":
        models = {
            "KNN": (PriorAdjustedKNN(), {"model__n_neighbors": [15]}),
            "DecisionTree": (
                DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_SEED),
                {"model__max_depth": [8, None], "model__min_samples_leaf": [20]},
            ),
            "RandomForest": (
                RandomForestClassifier(
                    n_estimators=20, class_weight="balanced_subsample",
                    random_state=RANDOM_SEED, n_jobs=-1,
                ),
                {"model__max_features": ["sqrt"]},
            ),
            "ExtraTrees": (
                ExtraTreesClassifier(
                    n_estimators=20, class_weight="balanced",
                    random_state=RANDOM_SEED, n_jobs=-1,
                ),
                {"model__max_features": ["sqrt"]},
            ),
        }
        selector = SelectKBest(score_func=_fold_mutual_information)
        selector_grid = {"feature_selection__k": [12]}
    elif student == "emre":
        models = {
            "LogisticRegression": (
                LogisticRegression(
                    class_weight="balanced", solver="liblinear",
                    max_iter=2000, random_state=RANDOM_SEED,
                ),
                {"model__C": [0.1, 1.0, 10.0]},
            ),
            "DecisionTree": (
                DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_SEED),
                {"model__max_depth": [8, None], "model__min_samples_leaf": [20]},
            ),
            "XGBoost": (
                FoldBalancedXGBClassifier(
                    objective="binary:logistic", eval_metric="logloss",
                    scale_pos_weight=1.0,
                    n_estimators=60,
                    learning_rate=0.05, subsample=0.85, colsample_bytree=0.85,
                    random_state=RANDOM_SEED, n_jobs=-1,
                ),
                {"model__max_depth": [3, 5]},
            ),
            "HistGradientBoosting": (
                HistGradientBoostingClassifier(
                    class_weight="balanced", early_stopping=False,
                    random_state=RANDOM_SEED,
                ),
                {"model__max_iter": [60, 100], "model__max_leaf_nodes": [15]},
            ),
        }
        selector_config = selector_config or {
            "C": 0.1, "tol": 1e-2, "max_iter": 5000, "threshold": 1e-5
        }
        selector_estimator = LinearSVC(
            C=selector_config["C"], penalty="l1", dual=False,
            class_weight="balanced", tol=selector_config["tol"],
            max_iter=selector_config["max_iter"], random_state=RANDOM_SEED,
        )
        selector = SelectFromModel(selector_estimator, threshold=selector_config["threshold"])
        selector_grid = {
            "feature_selection__estimator__C": [selector_config["C"]],
            "feature_selection__estimator__tol": [selector_config["tol"]],
            "feature_selection__estimator__max_iter": [selector_config["max_iter"]],
            "feature_selection__threshold": [selector_config["threshold"]],
        }
    else:
        raise ValueError("student must be 'hamdi' or 'emre'")

    return models, selector, selector_grid


def _feature_names(fitted_pipeline):
    transformed = list(fitted_pipeline.named_steps["preprocess"].get_feature_names_out())
    selector = fitted_pipeline.named_steps.get("feature_selection")
    if selector is None:
        chosen = transformed
    else:
        chosen = [name for name, keep in zip(transformed, selector.get_support()) if keep]

    originals = []
    for column in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
        if any(
            name == f"numeric__{column}"
            or name.startswith(f"categorical__{column}_")
            or name == f"categorical__{column}"
            for name in chosen
        ):
            originals.append(column)
    return transformed, chosen, originals


def _summarize_best(search, student, model_name, feature_set, search_seconds, convergence_warnings=0):
    best = search.best_index_
    cv_results = search.cv_results_
    metric_rows = {}
    for metric in SCORING:
        values = np.asarray(
            [cv_results[f"split{fold}_test_{metric}"][best] for fold in range(5)],
            dtype=float,
        )
        metric_rows[f"{metric}_mean"] = float(values.mean())
        metric_rows[f"{metric}_std"] = float(values.std(ddof=0))

    transformed, selected, originals = _feature_names(search.best_estimator_)
    if model_name == "DummyClassifier":
        transformed, selected, originals = [], [], []
    return {
        "student": student,
        "model": model_name,
        "feature_set": feature_set,
        **metric_rows,
        "cv_search_seconds": float(search_seconds),
        "best_candidate_mean_fold_fit_seconds": float(cv_results["mean_fit_time"][best]),
        "best_candidate_std_fold_fit_seconds": float(cv_results["std_fit_time"][best]),
        "onehot_feature_count": len(transformed),
        "selected_onehot_feature_count": len(selected),
        "selected_onehot_feature_names": "; ".join(chosen for chosen in selected),
        "selected_original_feature_count": len(originals),
        "selected_original_feature_names": "; ".join(originals),
        "feature_selection_method": (
            "SelectKBest(mutual_info_classif; stratified maximum 20,000 rows per CV training fold; k=12)"
            if student == "hamdi" and feature_set == "selected"
            else (
                "SelectFromModel(LinearSVC L1; "
                f"C={search.best_params_.get('feature_selection__estimator__C')}; "
                f"tol={search.best_params_.get('feature_selection__estimator__tol')}; "
                f"max_iter={search.best_params_.get('feature_selection__estimator__max_iter')}; "
                f"threshold={search.best_params_.get('feature_selection__threshold')})"
            )
            if student == "emre" and feature_set == "selected"
            else "not applied"
        ),
        "convergence_warning_count": int(convergence_warnings),
        "best_parameters": repr(search.best_params_),
        "imbalance_handling": (
            "fold-local random 1:1 sample, capped at 3,000 rows per class; validation unchanged"
            if model_name == "KNN"
            else "estimator class_weight or scale_pos_weight"
            if model_name != "DummyClassifier"
            else "reference baseline; no balancing"
        ),
        "knn_fold_fit_rows": (
            int(search.best_estimator_.named_steps["model"].n_training_rows_)
            if model_name == "KNN" else np.nan
        ),
    }


def run_student_experiments(
    student, X_train, y_train, cv_splits, results_path=None,
    selector_config=None, model_names=None, feature_sets=None,
):
    """Tune and evaluate one student's pipelines on the saved training CV folds.

    No test set is accepted by this function. Each selector and transformer is
    part of the estimator pipeline and is refit separately in every CV fold.
    """
    if len(cv_splits) != 5:
        raise ValueError("Exactly five shared CV folds are required.")
    if set(pd.unique(y_train)) != {0, 1}:
        raise ValueError("Training target must contain exactly the classes 0 and 1.")

    models, selector, selector_grid = _student_specs(student, y_train, selector_config)
    baseline = DummyClassifier(strategy="prior")
    experiments = [
        ("DummyClassifier", "full", baseline, {}),
        ("DummyClassifier", "selected", baseline, {**selector_grid}),
    ]
    for model_name, (estimator, model_grid) in models.items():
        if model_names is not None and model_name not in model_names:
            continue
        if feature_sets is None or "full" in feature_sets:
            experiments.append((model_name, "full", estimator, model_grid))
        if feature_sets is None or "selected" in feature_sets:
            experiments.append((model_name, "selected", estimator, {**model_grid, **selector_grid}))

    if feature_sets is not None and "baseline" not in feature_sets:
        experiments = [item for item in experiments if item[0] != "DummyClassifier"]

    rows = []
    for model_name, feature_set, estimator, param_grid in experiments:
        pipeline = _pipeline(
            estimator,
            selector=selector if feature_set == "selected" else None,
            scale_numeric=(
                model_name in {"KNN", "LogisticRegression"}
                or feature_set == "selected"
            ),
        )
        search = GridSearchCV(
            pipeline,
            param_grid=param_grid or {},
            scoring=SCORING,
            refit="pr_auc",
            cv=cv_splits,
            n_jobs=1,
            return_train_score=False,
            error_score="raise",
        )
        started = perf_counter()
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always", ConvergenceWarning)
            search.fit(X_train, y_train)
        convergence_warnings = sum(
            issubclass(item.category, ConvergenceWarning) for item in caught_warnings
        )
        elapsed = perf_counter() - started
        rows.append(_summarize_best(
            search, student, model_name, feature_set, elapsed, convergence_warnings
        ))
        print(
            f"{student} | {model_name} | {feature_set}: "
            f"PR-AUC={rows[-1]['pr_auc_mean']:.4f} +/- {rows[-1]['pr_auc_std']:.4f}; "
            f"search={elapsed:.1f}s; convergence_warnings={convergence_warnings}"
        )

    results = pd.DataFrame(rows).sort_values(
        ["pr_auc_mean", "recall_mean"], ascending=False
    ).reset_index(drop=True)
    if results_path is not None:
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(results_path, index=False, encoding="utf-8-sig", float_format="%.5f")
    return results
