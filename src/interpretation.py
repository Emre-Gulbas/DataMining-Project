"""Training-only SHAP and saved-confusion-count error analysis."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import HistGradientBoostingClassifier

from src.config import (
    CATEGORICAL_FEATURES, DATA_PATH, NUMERIC_FEATURES, PROJECT_ROOT,
    RANDOM_SEED, SPLIT_INDEX_PATH, TARGET_COLUMN,
)
from src.preprocessing import make_preprocessor


PLOTS = PROJECT_ROOT / "results" / "plots"
TABLES = PROJECT_ROOT / "results" / "tables"
FINAL_RESULTS = TABLES / "final_test_results.csv"
FROZEN = TABLES / "final_model_candidates_frozen.csv"
TOP10_PATH = TABLES / "shap_top10_features.csv"
ERROR_SUMMARY_PATH = TABLES / "error_analysis_summary.csv"
ERROR_COMPARISON_PATH = TABLES / "false_positive_false_negative_comparison.csv"
ERROR_NOTE_PATH = PROJECT_ROOT / "results" / "error_analysis_notes.md"


def _training_data_only():
    """Read only saved training row positions into a DataFrame."""
    with np.load(SPLIT_INDEX_PATH, allow_pickle=False) as split:
        train_indices = split["train_indices"].copy()
        expected_columns = str(split["columns"]).split("\x1f")
    train_positions = set(map(int, train_indices))
    if len(train_positions) != len(train_indices):
        raise ValueError("Saved training indices contain duplicates.")
    # CSV header is physical line 0; data row position p is physical line p + 1.
    # Rows outside the saved training positions are skipped by the parser.
    frame = pd.read_csv(
        DATA_PATH,
        skiprows=lambda line_number: line_number > 0 and (line_number - 1) not in train_positions,
    )
    if list(frame.columns) != expected_columns or len(frame) != len(train_indices):
        raise ValueError("Training-only CSV rows do not match the saved split schema/indices.")
    X_train = frame[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    y_train = frame[TARGET_COLUMN].copy()
    return X_train, y_train


def run_shap_analysis():
    """Fit the frozen HGB on training data and explain a seeded train sample."""
    if matplotlib.get_backend().lower() != "agg":
        raise RuntimeError(f"Expected Agg backend, found {matplotlib.get_backend()}.")
    frozen = pd.read_csv(FROZEN).set_index("candidate")
    candidate = "Emre_HistGradientBoosting_full"
    row = frozen.loc[candidate]
    params = json.loads(row["model_parameters_json"])
    model = HistGradientBoostingClassifier(**params)
    X_train, y_train = _training_data_only()
    preprocessor = make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES, scale_numeric=False)
    Z_train = preprocessor.fit_transform(X_train)
    model.fit(Z_train, y_train)
    encoded_names = list(preprocessor.get_feature_names_out())

    rng = np.random.default_rng(RANDOM_SEED)
    sample_n = min(300, len(X_train))
    picked = rng.choice(len(X_train), size=sample_n, replace=False)
    # Distinct deterministic training-only rows: background first, explanation remainder.
    background_count = min(60, max(20, sample_n // 4))
    if sample_n <= background_count:
        raise ValueError("Training sample is too small for separate SHAP background and explanation rows.")
    background = Z_train[picked[:background_count]]
    explain = Z_train[picked[background_count:]]

    positive_index = int(np.flatnonzero(model.classes_ == 1)[0])
    if model.classes_.tolist() != [0, 1]:
        raise ValueError(f"Expected binary model classes [0, 1], got {model.classes_.tolist()}.")

    def positive_probability(values):
        return model.predict_proba(np.asarray(values, dtype=float))[:, positive_index]

    np.random.seed(RANDOM_SEED)
    explainer = shap.Explainer(
        positive_probability,
        masker=shap.maskers.Independent(background, max_samples=background_count),
        algorithm="permutation",
        feature_names=encoded_names,
    )
    explanation = explainer(explain, max_evals=2 * len(encoded_names) + 1)
    values = np.asarray(explanation.values)
    mean_abs = np.mean(np.abs(values), axis=0)
    mean_signed = np.mean(values, axis=0)

    PLOTS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(10, 8))
    shap.summary_plot(values, explain, feature_names=encoded_names, show=False, max_display=20)
    plt.title("SHAP summary: frozen HistGradientBoosting (training sample)")
    plt.tight_layout()
    plt.savefig(PLOTS / "shap_summary.png", dpi=170, bbox_inches="tight")
    plt.close("all")

    encoded_rows = []
    original_signed = {name: 0.0 for name in NUMERIC_FEATURES + CATEGORICAL_FEATURES}
    grouped_values = {name: np.zeros(values.shape[0], dtype=float) for name in NUMERIC_FEATURES + CATEGORICAL_FEATURES}
    original_encoded = {name: [] for name in NUMERIC_FEATURES + CATEGORICAL_FEATURES}
    for name, abs_value, signed_value in zip(encoded_names, mean_abs, mean_signed):
        cleaned = name.split("__", 1)[-1]
        source = next((col for col in NUMERIC_FEATURES if cleaned == col), None)
        if source is None:
            source = next((col for col in CATEGORICAL_FEATURES if cleaned == col or cleaned.startswith(col + "_")), None)
        if source is None:
            source = cleaned
        encoded_rows.append({"encoded_feature": name, "original_feature": source,
                             "mean_absolute_shap": abs_value, "mean_signed_shap": signed_value})
        if source in grouped_values:
            grouped_values[source] += values[:, len(encoded_rows) - 1]
            original_signed[source] += float(signed_value)
            original_encoded[source].append(name)
    encoded_table = pd.DataFrame(encoded_rows).sort_values("mean_absolute_shap", ascending=False)
    encoded_table.to_csv(TABLES / "shap_encoded_feature_importance.csv", index=False, encoding="utf-8-sig")
    original_table = pd.DataFrame([
        {"original_feature": name, "mean_absolute_grouped_shap": float(np.mean(np.abs(grouped_values[name]))),
         "mean_signed_shap_sum_of_encoded_columns": original_signed[name],
         "encoded_column_count": len(original_encoded[name]),
         "encoded_columns": "; ".join(original_encoded[name])}
        for name in grouped_values
    ]).sort_values("mean_absolute_grouped_shap", ascending=False)
    original_table.head(10).to_csv(TOP10_PATH, index=False, encoding="utf-8-sig")

    top = original_table.sort_values("mean_absolute_grouped_shap")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top["original_feature"], top["mean_absolute_grouped_shap"], color="#3977a8")
    ax.set_title("Global SHAP importance by original variable")
    ax.set_xlabel("Mean absolute grouped SHAP value (probability scale)")
    ax.set_ylabel("Original variable")
    fig.tight_layout()
    fig.savefig(PLOTS / "shap_feature_importance.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    return original_table, encoded_table, len(explain), background_count


def run_aggregate_error_analysis():
    """Summarize existing confusion counts; never create new test predictions."""
    results = pd.read_csv(FINAL_RESULTS)
    required = {"candidate", "test_true_negative", "test_false_positive", "test_false_negative", "test_true_positive"}
    if not required.issubset(results.columns):
        raise ValueError("Saved final results lack confusion-count columns.")
    rows = []
    for _, item in results.iterrows():
        tn, fp, fn, tp = [int(item[c]) for c in ("test_true_negative", "test_false_positive", "test_false_negative", "test_true_positive")]
        rows.append({"candidate": item["candidate"], "true_negative": tn, "false_positive": fp,
                     "false_negative": fn, "true_positive": tp,
                     "false_positive_rate_among_actual_nondefaults": fp / (tn + fp),
                     "false_negative_rate_among_actual_defaults": fn / (fn + tp),
                     "source": "Previously saved final_test_results.csv confusion counts; no row-level predictions available"})
    summary = pd.DataFrame(rows)
    summary.to_csv(ERROR_SUMMARY_PATH, index=False, encoding="utf-8-sig", float_format="%.6f")
    summary[["candidate", "false_positive", "false_negative"]].to_csv(ERROR_COMPARISON_PATH, index=False, encoding="utf-8-sig")

    x = np.arange(len(summary))
    width = 0.36
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.bar(x - width / 2, summary["false_positive"], width, label="False Positive")
    ax.bar(x + width / 2, summary["false_negative"], width, label="False Negative")
    ax.set_xticks(x, summary["candidate"], rotation=20, ha="right")
    ax.set_ylabel("Saved test error count (rows)")
    ax.set_title("False Positive and False Negative counts from saved confusion matrices")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "false_positive_false_negative_comparison.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    best = summary.loc[summary["candidate"] == "Emre_HistGradientBoosting_full"].iloc[0]
    ERROR_NOTE_PATH.write_text(
        "# Hata analizi notu\n\n"
        "Bu özet, daha önce kaydedilmiş `final_test_results.csv` içindeki toplu confusion matrix sayımlarından üretildi. "
        "Dosyada satır bazında test tahminleri, olasılıklar veya test satırı indeksleri bulunmadığından FP/FN örneklerini anonim indekslerle listelemek ve hataların özelliklerde yoğunlaşıp yoğunlaşmadığını incelemek mümkün değildir. "
        "Bu aşamada test için yeni tahmin üretilmedi.\n\n"
        f"Dondurulmuş HistGradientBoosting full modelinde eşik 0.5 iken FP={int(best['false_positive'])}, FN={int(best['false_negative'])}. "
        "FP, gerçekte temerrüde düşmeyen bir kişinin modelce temerrütlü sınıflanmasıdır; kredi reddi veya ek inceleme gibi gereksiz maliyetler doğurabilir. "
        "FN, temerrüde düşen kişinin güvenli sınıflanmasıdır; kredi kaybı ve riskin düşük tahminiyle sonuçlanabilir. Bu olası etkiler bağlama bağlıdır ve sayımlar tek başına bireysel sonuçları göstermez.\n\n"
        "## SHAP yorum sınırı\n\n"
        "SHAP değerleri bu modelin tahminini açıklamaya yardımcı olur; nedensellik veya gerçek dünyadaki kredi riskinin kanıtı değildir. "
        "Sonuçlar veri örneklemi, kodlama, bağımlı özellikler ve seçilen modelden etkilenir. Veri setinin temsil gücü, zaman içindeki değişim, ölçülmeyen değişkenler ve olası tarihsel/toplumsal yanlılıklar ayrıca değerlendirilmelidir. Finansal kararlarda bu model tek başına karar verici olarak kullanılmamalıdır.\n",
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    original, encoded, explained_n, background_n = run_shap_analysis()
    errors = run_aggregate_error_analysis()
    print(f"Training-only SHAP complete: background={background_n}, explained={explained_n}")
    print("Top original variables:")
    print(original.head(10).to_string(index=False))
    print("Saved confusion-count error analysis:")
    print(errors.to_string(index=False))
