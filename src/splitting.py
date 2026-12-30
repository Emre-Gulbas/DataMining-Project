"""Create and load the shared split and training CV indices."""
import hashlib
import math

import numpy as np

from src.config import (
    CATEGORICAL_FEATURES,
    CV_SPLITS,
    DATA_PATH,
    ID_COLUMNS,
    NUMERIC_FEATURES,
    RANDOM_SEED,
    SPLIT_INDEX_PATH,
    TARGET_COLUMN,
    TEST_SIZE,
)

SPLIT_ALGORITHM = "sha256_stratified_v1"


def _seeded_key(seed, purpose, row_position):
    """Create a stable pseudo-random ordering key for a source row position."""
    payload = f"{seed}:{purpose}:{row_position}".encode("utf-8")
    return hashlib.sha256(payload).digest()


def _dataset_fingerprint(path):
    """Return a content hash so saved row positions cannot silently drift."""
    digest = hashlib.sha256()
    with path.open("rb") as data_file:
        for chunk in iter(lambda: data_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_frame(frame):
    """Check the common schema and binary target before making a split."""
    required = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES + ID_COLUMNS + [TARGET_COLUMN])
    missing_columns = required - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Required columns are missing: {sorted(missing_columns)}")

    model_features = [column for column in frame.columns
                      if column not in ID_COLUMNS + [TARGET_COLUMN]]
    configured_features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    if set(model_features) != set(configured_features):
        raise ValueError("Configured numeric/categorical features do not match the CSV columns.")
    if set(NUMERIC_FEATURES) & set(CATEGORICAL_FEATURES):
        raise ValueError("Numeric and categorical feature lists must not overlap.")

    target_values = set(frame[TARGET_COLUMN].dropna().unique().tolist())
    if frame[TARGET_COLUMN].isna().any() or target_values != {0, 1}:
        raise ValueError("Default must be non-missing and contain only 0 and 1.")


def _create_indices(y):
    """Create deterministic stratified indices without fitting or inspecting features."""
    labels = y.to_numpy()
    row_positions = np.arange(len(labels))
    test_size = math.ceil(len(labels) * TEST_SIZE)
    class_values, class_counts = np.unique(labels, return_counts=True)

    # Allocate the exact global test size proportionally across target classes.
    exact_counts = class_counts * TEST_SIZE
    test_counts = np.floor(exact_counts).astype(int)
    remaining = test_size - int(test_counts.sum())
    remainders = exact_counts - test_counts
    class_order = sorted(
        range(len(class_values)),
        key=lambda class_index: (
            -remainders[class_index],
            _seeded_key(RANDOM_SEED, f"test-class:{class_values[class_index]}", 0),
        ),
    )
    for class_index in class_order[:remaining]:
        test_counts[class_index] += 1

    test_positions = []
    for class_index, class_value in enumerate(class_values):
        class_positions = row_positions[labels == class_value].tolist()
        class_positions.sort(key=lambda position: _seeded_key(RANDOM_SEED, "test-row", position))
        test_positions.extend(class_positions[:test_counts[class_index]])

    test_indices = np.asarray(sorted(test_positions), dtype=np.int64)
    test_mask = np.zeros(len(labels), dtype=bool)
    test_mask[test_indices] = True
    train_indices = row_positions[~test_mask]
    train_labels = labels[train_indices]

    # Assign each class evenly across the same five deterministic CV folds.
    fold_assignment = np.full(len(train_indices), -1, dtype=np.int64)
    for class_value in class_values:
        relative_positions = np.flatnonzero(train_labels == class_value).tolist()
        relative_positions.sort(
            key=lambda relative: _seeded_key(
                RANDOM_SEED, f"cv-row:{class_value}", int(train_indices[relative])
            )
        )
        for order, relative in enumerate(relative_positions):
            fold_assignment[relative] = order % CV_SPLITS

    cv_pairs = []
    all_train_relative = np.arange(len(train_indices))
    for fold in range(CV_SPLITS):
        valid_indices = all_train_relative[fold_assignment == fold]
        fold_train_indices = all_train_relative[fold_assignment != fold]
        cv_pairs.append((fold_train_indices, valid_indices))

    return train_indices, test_indices, fold_assignment, cv_pairs


def load_or_create_shared_split(frame, split_path=SPLIT_INDEX_PATH):
    """Load the shared 80/20 split and five stratified training folds.

    LoanID stays in ``frame`` but is excluded from returned model features.
    Saved CV indices are relative to X_train, as expected by scikit-learn.
    """
    _validate_frame(frame)
    model_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = frame[model_columns]
    y = frame[TARGET_COLUMN]
    fingerprint = _dataset_fingerprint(DATA_PATH)
    expected_columns = "\x1f".join(frame.columns)

    if split_path.exists():
        with np.load(split_path, allow_pickle=False) as saved:
            metadata_matches = (
                str(saved["dataset_sha256"]) == fingerprint
                and int(saved["row_count"]) == len(frame)
                and str(saved["columns"]) == expected_columns
                and int(saved["random_seed"]) == RANDOM_SEED
                and float(saved["test_size"]) == TEST_SIZE
                and int(saved["cv_splits"]) == CV_SPLITS
                and str(saved["split_algorithm"]) == SPLIT_ALGORITHM
            )
            if not metadata_matches:
                raise ValueError(
                    "Saved split metadata does not match this dataset/configuration. "
                    "Review the split artifact before regenerating it."
                )
            train_indices = saved["train_indices"].copy()
            test_indices = saved["test_indices"].copy()
            cv_pairs = [
                (saved[f"cv_{fold}_train"].copy(), saved[f"cv_{fold}_valid"].copy())
                for fold in range(CV_SPLITS)
            ]
    else:
        train_indices, test_indices, fold_assignment, cv_pairs = _create_indices(y)
        split_path.parent.mkdir(parents=True, exist_ok=True)
        artifact = {
            "train_indices": train_indices,
            "test_indices": test_indices,
            "dataset_sha256": np.asarray(fingerprint),
            "row_count": np.asarray(len(frame)),
            "columns": np.asarray(expected_columns),
            "random_seed": np.asarray(RANDOM_SEED),
            "test_size": np.asarray(TEST_SIZE),
            "cv_splits": np.asarray(CV_SPLITS),
            "split_algorithm": np.asarray(SPLIT_ALGORITHM),
            "cv_fold_assignment": fold_assignment,
        }
        for fold, (fold_train, fold_valid) in enumerate(cv_pairs):
            artifact[f"cv_{fold}_train"] = fold_train
            artifact[f"cv_{fold}_valid"] = fold_valid
        np.savez_compressed(split_path, **artifact)

    return {
        "X_train": X.iloc[train_indices].copy(),
        "X_test": X.iloc[test_indices].copy(),
        "y_train": y.iloc[train_indices].copy(),
        "y_test": y.iloc[test_indices].copy(),
        "cv_splits": cv_pairs,
        "train_indices": train_indices,
        "test_indices": test_indices,
    }
