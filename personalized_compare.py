# -*- coding: utf-8 -*-
"""Ortak modeli, kullanıcıya özel modeli ve kullanıcı medyanı tahminini karşılaştırır."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from preprocess import (
    FEATURE_COLUMNS,
    CATEGORICAL_COLUMNS,
    NUMERIC_COLUMNS,
    TARGET_COLUMN,
    GROUP_COLUMN,
)


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
TRAIN_PATH = DATA_DIR / "temporal_train.csv"
TEST_PATH = DATA_DIR / "temporal_test.csv"
RESULTS_DIR = PROJECT_DIR / "results"

BEST_PARAMS = {
    "learning_rate": 0.03,
    "max_iter": 200,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 20,
    "l2_regularization": 0.0,
}
RANDOM_STATE = 42
N_THREADS = 4
MIN_PERSONAL_TRAIN_RECORDS = 30


def build_pipeline():
    transformer = ColumnTransformer(
        [
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS),
            ("numeric", "passthrough", NUMERIC_COLUMNS),
        ],
        sparse_threshold=0.0,
    )

    estimator = HistGradientBoostingRegressor(
        loss="absolute_error",
        **BEST_PARAMS,
        early_stopping=False,
        random_state=RANDOM_STATE,
    )

    return Pipeline([
        ("preprocessor", transformer),
        ("model", estimator),
    ])


def main():
    for path in (TRAIN_PATH, TEST_PATH):
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} bulunamadı. Önce temporal_preprocess.py çalıştırın."
            )

    columns = FEATURE_COLUMNS + [GROUP_COLUMN, TARGET_COLUMN]
    train = pd.read_csv(
        TRAIN_PATH,
        usecols=columns,
        dtype={GROUP_COLUMN: "string"},
    )
    test = pd.read_csv(
        TEST_PATH,
        usecols=columns,
        dtype={GROUP_COLUMN: "string"},
    )

    if train.isna().any().any() or test.isna().any().any():
        raise ValueError("Eğitim veya test verisinde eksik değer var.")

    if set(train[GROUP_COLUMN]) != set(test[GROUP_COLUMN]):
        raise ValueError("Bu senaryoda her katılımcı her iki kümede bulunmalı.")

    X_train = train[FEATURE_COLUMNS]
    y_train = train[TARGET_COLUMN].to_numpy(float)
    X_test = test[FEATURE_COLUMNS]
    y_test = test[TARGET_COLUMN].to_numpy(float)

    # Ortak model tüm kullanıcıların geçmiş görevlerinden öğrenir.
    start = perf_counter()
    with threadpool_limits(limits=N_THREADS):
        global_model = build_pipeline()
        global_model.fit(X_train, y_train)
        global_predictions = global_model.predict(X_test)
    global_seconds = perf_counter() - start

    # Kişisel modeller yalnızca ilgili kullanıcının geçmiş görevleriyle eğitilir.
    personal_predictions = np.full(len(test), np.nan)
    median_predictions = np.full(len(test), np.nan)
    personal_start = perf_counter()

    train_groups = {
        key: indices
        for key, indices in train.groupby(GROUP_COLUMN).groups.items()
    }
    test_groups = {
        key: indices
        for key, indices in test.groupby(GROUP_COLUMN).groups.items()
    }

    for participant in sorted(test_groups):
        train_idx = train_groups[participant]
        test_idx = test_groups[participant]
        local_train = train.loc[train_idx]
        local_test = test.loc[test_idx]

        local_model = build_pipeline()
        with threadpool_limits(limits=N_THREADS):
            local_model.fit(
                local_train[FEATURE_COLUMNS],
                local_train[TARGET_COLUMN].to_numpy(float),
            )
            personal_predictions[test_idx] = local_model.predict(
                local_test[FEATURE_COLUMNS]
            )

        median_predictions[test_idx] = local_train[TARGET_COLUMN].median()

    personal_seconds = perf_counter() - personal_start

    if not np.isfinite(personal_predictions).all():
        raise RuntimeError("Kişisel model tahminleri eksik kaldı.")

    predictions = {
        "Global_HistGradientBoosting": global_predictions,
        "Personal_HistGradientBoosting": personal_predictions,
        "Personal_History_Median": median_predictions,
    }

    summary_rows = []
    for name, pred in predictions.items():
        summary_rows.append({
            "Model": name,
            "Test_Records": len(y_test),
            "Test_Participants": len(test_groups),
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
            "R2": r2_score(y_test, pred),
        })

    summary = (
        pd.DataFrame(summary_rows)
        .sort_values("MAE")
        .reset_index(drop=True)
    )

    # Kullanıcı bazındaki hata, kişiselleştirmenin kimlere yardımcı olduğunu gösterir.
    participant_rows = []
    for participant, indices in test.groupby(GROUP_COLUMN).groups.items():
        idx = np.asarray(list(indices), dtype=int)
        y_part = y_test[idx]

        participant_rows.append({
            GROUP_COLUMN: participant,
            "Train_Records": len(train_groups[participant]),
            "Test_Records": len(idx),
            "MAE_Global": mean_absolute_error(y_part, global_predictions[idx]),
            "MAE_Personal": mean_absolute_error(y_part, personal_predictions[idx]),
            "MAE_Personal_Median": mean_absolute_error(
                y_part,
                median_predictions[idx],
            ),
        })

    per_participant = pd.DataFrame(participant_rows)

    win_rate = {
        "Personal_Better_Than_Global_Pct": 100 * (
            per_participant["MAE_Personal"] < per_participant["MAE_Global"]
        ).mean(),
        "Personal_Median_Better_Than_Global_Pct": 100 * (
            per_participant["MAE_Personal_Median"]
            < per_participant["MAE_Global"]
        ).mean(),
        "Personal_Model_Eligible_Users": int(
            (
                per_participant["Train_Records"]
                >= MIN_PERSONAL_TRAIN_RECORDS
            ).sum()
        ),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(RESULTS_DIR / "personalized_summary.csv", index=False)
    per_participant.to_csv(
        RESULTS_DIR / "personalized_by_user.csv",
        index=False,
    )
    pd.DataFrame([win_rate]).to_csv(
        RESULTS_DIR / "personalized_win_rates.csv",
        index=False,
    )

    print("--- AYNI GELECEK GÖREVLERİNDE MODEL KARŞILAŞTIRMASI ---")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    print("\n--- KULLANICI BAZLI SONUÇ ---")
    for key, value in win_rate.items():
        formatted_value = f"{value:.2f}" if isinstance(value, float) else value
        print(f"{key}: {formatted_value}")

    print(f"\nOrtak model eğitim süresi: {global_seconds:.1f} sn")
    print(f"Kişisel modeller toplam eğitim süresi: {personal_seconds / 60:.1f} dk")
    print("Test, aynı kullanıcıların daha sonraki tarihli görevlerini içerir.")
    print("Bu sonuçlar yeni kullanıcı başarısını ölçmez.")

    print(f"\nSonuçlar kaydedildi: {RESULTS_DIR}")


if __name__ == "__main__":
    main()