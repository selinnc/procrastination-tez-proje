# -*- coding: utf-8 -*-
"""HistGradientBoosting_MAE için katılımcı bazlı hiperparametre araması yapar."""

import json
from pathlib import Path
from time import perf_counter

import pandas as pd
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from threadpoolctl import threadpool_limits

from preprocess import FEATURE_COLUMNS, TARGET_COLUMN, GROUP_COLUMN
from train_boosting import build_pipeline, N_SPLITS, N_THREADS


PROJECT_DIR = Path(__file__).resolve().parent
TRAIN_PATH = PROJECT_DIR / "data" / "processed" / "train.csv"
RESULTS_DIR = PROJECT_DIR / "results"

RANDOM_STATE = 42
N_ITER = 12
SCORING = "neg_mean_absolute_error"

PARAM_DISTRIBUTIONS = {
    "model__learning_rate": [0.03, 0.05, 0.1],
    "model__max_iter": [100, 200, 300],
    "model__max_leaf_nodes": [15, 31, 63],
    "model__min_samples_leaf": [20, 50, 100],
    "model__l2_regularization": [0.0, 1.0, 5.0],
}


def main():
    if not TRAIN_PATH.is_file():
        raise FileNotFoundError(
            f"Eğitim verisi bulunamadı: {TRAIN_PATH}\n"
            "Önce preprocess.py dosyasını çalıştırın."
        )

    # Nihai test kümesi hiperparametre aramasında kullanılmaz.
    df = pd.read_csv(
        TRAIN_PATH,
        usecols=FEATURE_COLUMNS + [TARGET_COLUMN, GROUP_COLUMN],
        dtype={GROUP_COLUMN: "string"},
    )

    if df.isna().any().any():
        raise ValueError("Eğitim verisinde eksik değer var.")

    X = df[FEATURE_COLUMNS]
    y = pd.to_numeric(df[TARGET_COLUMN], errors="raise")
    groups = df[GROUP_COLUMN]

    if groups.nunique() < N_SPLITS:
        raise ValueError(
            f"{N_SPLITS} katlı doğrulama için katılımcı sayısı yetersiz."
        )

    cv = GroupKFold(n_splits=N_SPLITS)
    pipeline = build_pipeline(loss="absolute_error")

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=PARAM_DISTRIBUTIONS,
        n_iter=N_ITER,
        scoring=SCORING,
        cv=cv,
        refit=True,
        random_state=RANDOM_STATE,
        n_jobs=1,
        return_train_score=True,
        error_score="raise",
    )

    start = perf_counter()
    with threadpool_limits(limits=N_THREADS):
        search.fit(X, y, groups=groups)
    elapsed = perf_counter() - start

    cv_results = pd.DataFrame(search.cv_results_)
    cv_results["mean_test_MAE"] = -cv_results["mean_test_score"]
    cv_results["std_test_MAE"] = cv_results["std_test_score"]
    cv_results["mean_train_MAE"] = -cv_results["mean_train_score"]

    parameter_columns = [
        column
        for column in cv_results.columns
        if column.startswith("param_model__")
    ]
    output_columns = [
        "rank_test_score",
        "mean_test_MAE",
        "std_test_MAE",
        "mean_train_MAE",
        "mean_fit_time",
        "std_fit_time",
        *parameter_columns,
    ]
    ranked = (
        cv_results[output_columns]
        .sort_values("mean_test_MAE", ascending=True)
        .reset_index(drop=True)
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_path = RESULTS_DIR / "tuning_results.csv"
    best_path = RESULTS_DIR / "best_params.json"
    ranked.to_csv(results_path, index=False)

    best_params = {
        key.replace("model__", ""): value
        for key, value in search.best_params_.items()
    }
    with best_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "model": "HistGradientBoostingRegressor",
                "loss": "absolute_error",
                "best_cv_mae_minutes": float(-search.best_score_),
                "best_params": best_params,
                "n_splits": N_SPLITS,
                "n_iter": N_ITER,
                "random_state": RANDOM_STATE,
            },
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("--- EN İYİ PARAMETRELER ---")
    for key, value in best_params.items():
        print(f"{key}: {value}")

    print(f"En iyi çapraz doğrulama MAE'si: {-search.best_score_:.4f} dakika")
    print(f"Toplam süre: {elapsed / 60:.1f} dakika")
    print("\n--- EN İYİ 5 DENEME ---")
    print(ranked.head(5).to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSonuç dosyaları: {results_path} ve {best_path}")
    print("Skor çapraz doğrulama sonucudur; nihai test kümesi kullanılmadı.")


if __name__ == "__main__":
    main()