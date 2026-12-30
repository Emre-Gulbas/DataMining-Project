"""Shared preprocessing helpers. Fit every transformer inside a Pipeline."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def make_preprocessor(numeric_features, categorical_features, scale_numeric=True):
    """Return a train-fold-fitted transformer for numeric and categorical columns."""
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipe = Pipeline(numeric_steps)
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric_features),
        ("categorical", categorical_pipe, categorical_features),
    ], remainder="drop")


def make_model_pipeline(preprocessor, estimator, selector=None):
    """Keep preprocessing and optional feature selection in the estimator pipeline."""
    steps = [("preprocess", preprocessor)]
    if selector is not None:
        steps.append(("feature_selection", selector))
    steps.append(("model", estimator))
    return Pipeline(steps)
