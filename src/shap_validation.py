"""Training-only SHAP stability and descriptive relationship checks."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, PROJECT_ROOT, RANDOM_SEED
from src.interpretation import _training_data_only
from src.preprocessing import make_preprocessor


TABLES = PROJECT_ROOT / "results" / "tables"
PLOTS = PROJECT_ROOT / "results" / "plots"
FROZEN = TABLES / "final_model_candidates_frozen.csv"


def original_feature(encoded_name: str) -> str:
    name = encoded_name.split("__", 1)[-1]
    for feature in NUMERIC_FEATURES:
        if name == feature:
            return feature
    for feature in CATEGORICAL_FEATURES:
        if name == feature or name.startswith(feature + "_"):
            return feature
    raise ValueError(f"Could not map encoded feature to source variable: {encoded_name}")


def grouped_shap(values: np.ndarray, encoded_names: list[str]) -> dict[str, float]:
    grouped = {name: np.zeros(values.shape[0], dtype=float) for name in NUMERIC_FEATURES + CATEGORICAL_FEATURES}
    for column_index, encoded_name in enumerate(encoded_names):
        grouped[original_feature(encoded_name)] += values[:, column_index]
    return {name: float(np.mean(np.abs(column_values))) for name, column_values in grouped.items()}


def run_stability():
    if matplotlib.get_backend().lower() != "agg":
        raise RuntimeError(f"Expected Agg backend, found {matplotlib.get_backend()}.")
    frozen = pd.read_csv(FROZEN).set_index("candidate")
    params = json.loads(frozen.loc["Emre_HistGradientBoosting_full", "model_parameters_json"])
    X_train, y_train = _training_data_only()
    prep = make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES, scale_numeric=False)
    Z = prep.fit_transform(X_train)
    model = HistGradientBoostingClassifier(**params).fit(Z, y_train)
    if model.classes_.tolist() != [0, 1]:
        raise ValueError(f"Expected classes [0, 1], got {model.classes_.tolist()}.")
    names = list(prep.get_feature_names_out())
    positive_index = int(np.flatnonzero(model.classes_ == 1)[0])

    # Keep a fixed, training-only 60-row background across all stability runs.
    bg_rng = np.random.default_rng(42)
    background_positions = bg_rng.choice(len(X_train), size=60, replace=False)
    background = Z[background_positions]
    eligible = np.setdiff1d(np.arange(len(X_train)), background_positions, assume_unique=False)
    scores = model.predict_proba  # model remains frozen; only explanation samples vary.

    records = []
    run_ranks = {}
    run_sizes = {}
    for seed in (42, 123, 2025):
        rng = np.random.default_rng(seed)
        permutation = rng.permutation(eligible)
        for sample_size in (240, 500, 1000):
            selected = permutation[:sample_size]
            def positive_probability(values):
                return scores(np.asarray(values, dtype=float))[:, positive_index]
            np.random.seed(seed)
            explainer = shap.Explainer(
                positive_probability,
                masker=shap.maskers.Independent(background, max_samples=len(background)),
                algorithm="permutation",
                feature_names=names,
            )
            explanation = explainer(Z[selected], max_evals=2 * len(names) + 1)
            importance = grouped_shap(np.asarray(explanation.values), names)
            ranked = sorted(importance, key=importance.get, reverse=True)
            run_id = f"seed{seed}_n{sample_size}"
            run_ranks[run_id] = {feature: rank for rank, feature in enumerate(ranked, start=1)}
            run_sizes[run_id] = sample_size
            for rank, feature in enumerate(ranked, start=1):
                records.append({"run_id": run_id, "seed": seed, "explanation_sample_size": sample_size,
                                "rank": rank, "original_feature": feature,
                                "mean_absolute_grouped_shap": importance[feature]})

    comparison = pd.DataFrame(records)
    comparison.to_csv(TABLES / "shap_stability_comparison.csv", index=False, encoding="utf-8-sig", float_format="%.8f")
    corr_rows = []
    run_ids = list(run_ranks)
    for i, first in enumerate(run_ids):
        for second in run_ids[i:]:
            left = [run_ranks[first][feature] for feature in NUMERIC_FEATURES + CATEGORICAL_FEATURES]
            right = [run_ranks[second][feature] for feature in NUMERIC_FEATURES + CATEGORICAL_FEATURES]
            rho = float(spearmanr(left, right).statistic)
            top_a = set(sorted(run_ranks[first], key=run_ranks[first].get)[:10])
            top_b = set(sorted(run_ranks[second], key=run_ranks[second].get)[:10])
            corr_rows.append({"run_a": first, "run_b": second, "sample_size_a": run_sizes[first],
                              "sample_size_b": run_sizes[second], "spearman_rank_correlation": rho,
                              "top10_overlap_count": len(top_a & top_b),
                              "top10_jaccard": len(top_a & top_b) / len(top_a | top_b)})
    corr = pd.DataFrame(corr_rows)
    corr.to_csv(TABLES / "shap_rank_correlation.csv", index=False, encoding="utf-8-sig", float_format="%.6f")

    summary = comparison.groupby(["explanation_sample_size", "original_feature"])["mean_absolute_grouped_shap"].agg(["mean", "std"]).reset_index()
    global_order = summary.groupby("original_feature")["mean"].mean().sort_values(ascending=False)
    selected_features = global_order.head(10).index.tolist()
    plot_data = summary[summary["original_feature"].isin(selected_features)]
    fig, ax = plt.subplots(figsize=(11, 7))
    for size in (240, 500, 1000):
        subset = plot_data[plot_data["explanation_sample_size"] == size].set_index("original_feature").loc[selected_features]
        ax.plot(subset["mean"].to_numpy(), np.arange(len(selected_features)), marker="o", label=f"n={size}")
    ax.set_yticks(np.arange(len(selected_features)), selected_features)
    ax.invert_yaxis()
    ax.set_xlabel("Mean absolute grouped SHAP value (probability scale)")
    ax.set_ylabel("Original variable (ordered by overall mean importance)")
    ax.set_title("SHAP ranking stability across training explanation sample sizes and seeds")
    ax.legend(title="Explanation sample")
    fig.tight_layout()
    fig.savefig(PLOTS / "shap_stability_comparison.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    return comparison, corr


def plot_training_relationships():
    X_train, y_train = _training_data_only()
    numeric_focus = ["Age", "InterestRate", "MonthsEmployed", "Income", "LoanAmount"]
    units = {"Age": "years", "InterestRate": "recorded value (unit not documented)", "MonthsEmployed": "months", "Income": "dataset units (currency not documented)", "LoanAmount": "dataset units (currency not documented)"}
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, feature in zip(axes.flat, numeric_focus):
        for label, color in ((0, "#4c78a8"), (1, "#e45756")):
            values = X_train.loc[y_train.to_numpy() == label, feature]
            ax.hist(values, bins=35, density=True, alpha=0.48, color=color, label=f"Default={label}")
        ax.set_title(f"{feature} distribution by target")
        ax.set_xlabel(f"{feature} ({units[feature]})")
        ax.set_ylabel("Density")
        ax.legend()
    axes.flat[-1].axis("off")
    fig.suptitle("Training data: numeric distributions by Default class", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOTS / "top_features_training_distribution.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    categorical_rows = []
    for feature in CATEGORICAL_FEATURES:
        grouped = pd.DataFrame({feature: X_train[feature], "Default": y_train.to_numpy()}).groupby(feature, dropna=False)["Default"].agg(["mean", "size"]).reset_index()
        grouped["feature"] = feature
        grouped = grouped.rename(columns={feature: "category", "mean": "default_rate", "size": "training_rows"})
        categorical_rows.append(grouped[["feature", "category", "default_rate", "training_rows"]])
    categorical = pd.concat(categorical_rows, ignore_index=True)
    categorical.to_csv(TABLES / "shap_validation_categorical_default_rates.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    fig, axes = plt.subplots(4, 2, figsize=(14, 15))
    for ax, feature in zip(axes.flat, CATEGORICAL_FEATURES):
        part = categorical[categorical["feature"] == feature]
        ax.bar(part["category"].astype(str), part["default_rate"], color="#4c78a8")
        ax.set_title(f"Training Default rate by {feature}")
        ax.set_xlabel(feature)
        ax.set_ylabel("Default rate")
        ax.set_ylim(0, max(0.2, float(part["default_rate"].max()) * 1.15))
        ax.tick_params(axis="x", rotation=25)
    axes.flat[-1].axis("off")
    fig.tight_layout()
    fig.savefig(PLOTS / "categorical_default_rates_training.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    return categorical


def write_notes(comparison: pd.DataFrame, corr: pd.DataFrame, categorical: pd.DataFrame):
    run_top = comparison[comparison["rank"] <= 10]
    top_frequency = run_top.groupby("original_feature").size().sort_values(ascending=False)
    diagonal_free = corr[corr["run_a"] != corr["run_b"]]
    min_rho = float(diagonal_free["spearman_rank_correlation"].min())
    median_rho = float(diagonal_free["spearman_rank_correlation"].median())
    max_rho = float(diagonal_free["spearman_rank_correlation"].max())
    top = comparison[comparison["run_id"] == "seed42_n1000"].sort_values("rank").head(10)
    class_counts = _training_data_only()[1].value_counts().sort_index()
    pos_rate = float(class_counts.get(1, 0) / class_counts.sum())
    corr_map = pd.read_csv(TABLES / "hamdi_eda_numeric_target_correlations.csv").set_index("feature")["pearson_correlation_with_Default"]
    top_lines = "\n".join(f"- {row.original_feature}: {row.mean_absolute_grouped_shap:.5f}" for row in top.itertuples())
    freq_lines = "\n".join(f"- {feature}: top 10 içinde {count}/9 koşu" for feature, count in top_frequency.items())
    relationship_lines = "\n".join(
        f"- {feature}: eğitim Pearson korelasyonu {corr_map[feature]:+.4f}; dağılımlar sınıfa göre karşılaştırıldı."
        for feature in ("Age", "InterestRate", "MonthsEmployed", "Income", "LoanAmount")
    )
    cat_range = categorical.groupby("feature")["default_rate"].agg(["min", "max"])
    cat_lines = "\n".join(f"- {feature}: kategoriler arası eğitim default oranı %{row['min']*100:.2f}–%{row['max']*100:.2f}" for feature, row in cat_range.iterrows())
    text = f"""# SHAP doğrulama ve model sağlamlığı notu

## Uygulama denetimi

- Frozen manifestteki `Emre_HistGradientBoosting_full` kimliği ve parametre JSON'u kullanıldı; model hiperparametreleri değiştirilmedi.
- Açıklanan çıktı `predict_proba` içindeki sınıf 1 sütunudur. `classes_ == [0, 1]` doğrulandı. Dolayısıyla açıklamalar Default=1 olasılık ölçeğindedir.
- SHAP background 60, explanation sample ise ayrı ve çakışmayan satırlardan seçildi. Her iki küme de yalnızca kayıtlı eğitim indekslerinden yüklendi.
- One-hot parçaları önce aynı orijinal değişken altında satır bazında SHAP katkısı olarak toplandı. Grup önem sırası bu toplu katkının ortalama mutlak değeriyle hesaplandı. Bu, kategorik düzey parçalarını değişken öneminde bir araya getirir; farklı kategoriler arasındaki işaret iptali olabileceğinden tek tek one-hot önemlerinin toplamıyla aynı değildir.
- Bu denetimde önceki Aşama 5 değişken grafiği/tablosundaki toplama yöntemi düzeltildi: önceki sürüm one-hot sütunların ayrı mean-absolute değerlerini topluyordu; bu sürüm her satırda aynı orijinal değişkenin SHAP değerlerini önce topluyor, sonra mutlak değer ortalamasını alıyor. Bu yüzden kategorik değişkenlerin önemleri ve ilk 10 sırası önceki dosyalardan farklı olabilir. Model tahmini veya parametresi değişmedi.
- Pozitif SHAP katkısı ilgili örnekte Default=1 olasılığını background taban değerine göre yükseltir; negatif katkı düşürür. Bu bir nedensellik ifadesi değildir.

## Örneklem sağlamlığı

Seed 42, 123 ve 2025; her biri için 240, 500 ve 1.000 açıklama satırı kullanıldı. Aynı 60 eğitim satırlık background tüm koşullarda sabit tutuldu. Tüm koşullarda aynı dondurulmuş model kullanıldı.

- Farklı koşullar arasındaki Spearman sıra korelasyonu: minimum {min_rho:.4f}, medyan {median_rho:.4f}, maksimum {max_rho:.4f}.
- Aşağıdaki değişkenlerin kaç koşuda ilk 10'da yer aldığı:
{freq_lines}
- `seed42_n1000` koşusunun ilk 10'u:
{top_lines}

Spearman değerleri tüm 16 orijinal değişkenin sıralamasını karşılaştırır. Örneklem arttıkça rankların daha kararlı olması beklenebilir, fakat farklı seed'ler ve sabit background da etkili olabilir; bulgular bu SHAP tasarımı ve eğitim dağılımıyla sınırlıdır.

## Eğitim verisinde değişken ilişkileri

Eğitim Default=1 oranı %{pos_rate*100:.2f}; sınıf dengesizliği göz ardı edilmemelidir.

Sayısal değişkenlerin dağılımları sınıfa göre `top_features_training_distribution.png` içinde karşılaştırılmıştır. Önceki EDA Pearson korelasyonlarıyla işaret karşılaştırması:
{relationship_lines}

Korelasyon doğrusal ve marjinal ilişkidir; SHAP ise eğitilmiş, doğrusal olmayan modelin koşullu tahmin katkılarını özetler. Örneğin Income için SHAP ortalama işaretinin Pearson korelasyonuyla farklı olması tek başına hata kanıtı değildir; nonlinear eşikler, etkileşimler ve diğer özelliklere koşullama bunu açıklayabilir. Bu nedenle yönleri evrensel veya nedensel etki olarak yorumlamayın.

Kategorik eğitim oranları:
{cat_lines}

Önceki EDA tablosunda da oranlar aynı eğitim kapsamındaydı; bu analiz onları farklı biçimde görselleştirir. Bu oranlar kategoriler arası ham karşılaştırmalardır, diğer değişkenlere göre ayarlanmış etkiler değildir.

## Model ve veri sınırlamaları

- **Sınıf dengesizliği:** Eğitimde Default=1 oranı yaklaşık %{pos_rate*100:.2f}. PR-AUC bu nedenle ana metrik olarak anlamlıdır; eşik 0.5 ve sınıf ağırlıkları hata maliyetlerini bütünüyle çözmez.
- **FP/FN maliyetleri:** FP, yanlış ret veya gereksiz inceleme gibi borçluya dönük maliyetler taşıyabilir. FN, temerrüt riskinin kaçırılması nedeniyle kredi verene zarar verebilir. Kurum, mevzuat ve başvuru süreci olmadan parasal maliyetleri nicelleştirmek mümkün değildir.
- **Kaynak/toplama belirsizliği:** CSV ve Kaggle tanımı tek başına örnekleme çerçevesini, veri toplama tarihlerini, dahil edilme/dışlanma kurallarını ve hedef etiket doğrulamasını yeterince belgelemiyor. Bu nedenle temsil gücü hakkında güçlü iddia kurulamaz.
- **Zaman ve güncellik:** Mevcut özelliklerde açık bir başvuru/loan vintage zamanı yok. Zaman bazlı drift veya güncellik doğrulaması bu veriyle yapılamadı.
- **Yanlılık:** Demografik ve sosyoekonomik özellikler bulunuyor. Gruplar arası hata oranı/fairness analizi bu aşamanın kapsamına alınmadı; vekil değişkenler ve tarihsel eşitsizlik ihtimali vardır.
- **Genellenebilirlik:** Tek Kaggle CSV'sinin dağılımı gerçek bir kurumun başvuru akışını, başka dönemleri veya başka nüfusları temsil etmeyebilir. Harici doğrulama ve dağılım kayması değerlendirmesi yoktur.
- **SHAP:** SHAP model tahminlerini açıklama yöntemidir; nedensel etki, adalet sertifikası veya bireysel finansal karar gerekçesi değildir.

## Test verisi sınırı

Bu aşamadaki SHAP, sayısal/kategorik ilişki görselleri ve sağlamlık hesapları yalnızca eğitim indeksleriyle üretildi. Final test değerlendirmesi çalıştırılmadı ve yeni test tahmini üretilmedi.
"""
    (PROJECT_ROOT / "results" / "shap_validation_notes.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    comparison, correlations = run_stability()
    categorical_rates = plot_training_relationships()
    write_notes(comparison, correlations, categorical_rates)
    print("Runs:", comparison["run_id"].nunique(), "rank pairs:", len(correlations))
    print("Spearman range:", correlations.loc[correlations.run_a != correlations.run_b, "spearman_rank_correlation"].agg(["min", "median", "max"]).to_dict())
