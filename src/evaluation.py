"""Shared CV evaluation utilities. Does not touch the final test set."""
import pandas as pd
from sklearn.model_selection import cross_validate
from src.config import SCORING


def cross_validate_models(models, X_train, y_train, cv_splits):
    """Evaluate named pipelines using the saved shared CV indices."""
    rows = []
    for name, pipeline in models.items():
        scores = cross_validate(pipeline, X_train, y_train, cv=cv_splits, scoring=SCORING,
                                return_train_score=False, n_jobs=-1)
        row = {"model": name}
        for metric in SCORING:
            vals = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = vals.mean()
            row[f"{metric}_std"] = vals.std()
        rows.append(row)
    return pd.DataFrame(rows).sort_values("pr_auc_mean", ascending=False)
