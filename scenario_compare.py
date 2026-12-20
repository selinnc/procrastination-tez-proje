# -*- coding: utf-8 -*-
"""Girdi senaryolarını katılımcı bazlı çapraz doğrulamayla karşılaştırır."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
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
from train_boosting import N_SPLITS, N_THREADS


PROJECT_DIR = Path(__file__).resolve().parent
TRAIN_PATH = PROJECT_DIR / "data" / "processed" / "train.csv"
RESULTS_DIR = PROJECT_DIR / "results"

BEST_PARAMS = {
    "learning_rate": 0.03,
    "max_iter": 200,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 20,
    "l2_regularization": 0.0,
}
RANDOM_STATE = 42

SCENARIOS = {
    "Full_17": FEATURE_COLUMNS,
    "Without_Focus": [c for c in FEATURE_COLUMNS if c != "Focus_Level"],
    "Without_Profile": [c for c in FEATURE_COLUMNS if c != "Profile"],
    "Task_and_Context": [
        "Profile",
        "Day_Of_Week",
        "Life_Event_Context",
        "Task_Type",
        "Task_Difficulty",
        "Deadline_Urgency",
        "Est_Duration_Mins",
    ],
    "Without_All_Categorical": NUMERIC_COLUMNS,
    "Without_All_Numeric": CATEGORICAL_COLUMNS,
    "Focus_Only": ["Focus_Level"],
}


def build_pipeline(features):
    categorical = [c for c in CATEGORICAL_COLUMNS if c in features]
    numeric = [c for c in NUMERIC_COLUMNS if c in features]

    transformers = []
    if categorical:
        transformers.append(
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical)
        )
    if numeric:
        transformers.append(("numeric", "passthrough", numeric))

    preprocessor = ColumnTransformer(transformers, sparse_threshold=0.0)
    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        learning_rate=BEST_PARAMS["learning_rate"],
        max_iter=BEST_PARAMS["max_iter"],
        max_leaf_nodes=BEST_PARAMS["max_leaf_nodes"],
        min_samples_leaf=BEST_PARAMS["min_samples_leaf"],
        l2_regularization=BEST_PARAMS["l2_regularization"],
        early_stopping=False,
        random_state=RANDOM_STATE,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


def main():
    if not TRAIN_PATH.is_file():
        raise FileNotFoundError(
            f"Eğitim verisi bulunamadı: {TRAIN_PATH}\n"
            "Önce preprocess.py dosyasını çalıştırın."
        )

    df = pd.read_csv(
        TRAIN_PATH,
        usecols=FEATURE_COLUMNS + [TARGET_COLUMN, GROUP_COLUMN],
        dtype={GROUP_COLUMN: "string"},
    )

    if df.isna().any().any():
        raise ValueError("Eğitim verisinde eksik değer var.")

    y = pd.to_numeric(df[TARGET_COLUMN], errors="raise").to_numpy(dtype=float)
    groups = df[GROUP_COLUMN].to_numpy()
    X = df[FEATURE_COLUMNS]

    cv = GroupKFold(n_splits=N_SPLITS)
    splits = list(cv.split(X, y, groups))
    fold_rows = []
    oof = {
        name: np.full(len(df), np.nan)
        for name in SCENARIOS
    }

    start_all = perf_counter()

    for fold, (train_idx, val_idx) in enumerate(splits, start=1):
        if set(groups[train_idx]) & set(groups[val_idx]):
            raise RuntimeError(
                "Eğitim ve doğrulama kümelerinde ortak katılımcı var."
            )

        for name, features in SCENARIOS.items():
            model = build_pipeline(features)

            with threadpool_limits(limits=N_THREADS):
                start = perf_counter()
                model.fit(X.iloc[train_idx][features], y[train_idx])
                fit_time = perf_counter() - start

                train_pred = model.predict(X.iloc[train_idx][features])
                val_pred = model.predict(X.iloc[val_idx][features])

            oof[name][val_idx] = val_pred
            train_mae = mean_absolute_error(y[train_idx], train_pred)
            val_mae = mean_absolute_error(y[val_idx], val_pred)

            fold_rows.append({
                "Scenario": name,
                "Fold": fold,
                "Feature_Count": len(features),
                "Validation_MAE": val_mae,
                "Validation_RMSE": np.sqrt(
                    mean_squared_error(y[val_idx], val_pred)
                ),
                "Validation_R2": r2_score(y[val_idx], val_pred),
                "Train_MAE": train_mae,
                "MAE_Gap": val_mae - train_mae,
                "Fit_Time_Seconds": fit_time,
            })

    if any(not np.isfinite(values).all() for values in oof.values()):
        raise RuntimeError("OOF tahminlerinde eksik veya geçersiz değer var.")

    base_mae = mean_absolute_error(y, oof["Full_17"])
    rows = []

    for name, predictions in oof.items():
        fold_maes = [
            mean_absolute_error(y[val_idx], predictions[val_idx])
            for _, val_idx in splits
        ]
        mae = mean_absolute_error(y, predictions)

        rows.append({
            "Scenario": name,
            "Feature_Count": len(SCENARIOS[name]),
            "OOF_MAE": mae,
            "OOF_RMSE": np.sqrt(mean_squared_error(y, predictions)),
            "OOF_R2": r2_score(y, predictions),
            "MAE_Delta_vs_Full": mae - base_mae,
            "Fold_MAE_Mean": np.mean(fold_maes),
            "Fold_MAE_Std": np.std(fold_maes, ddof=1),
        })

    summary = (
        pd.DataFrame(rows)
        .sort_values("OOF_MAE")
        .reset_index(drop=True)
    )
    folds = pd.DataFrame(fold_rows)

    print("--- SENARYO KARŞILAŞTIRMASI: OOF SONUÇLARI ---")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nMAE_Delta_vs_Full pozitifse tam modelden daha kötü, negatifse daha iyi.")
    print(f"Toplam süre: {(perf_counter() - start_all) / 60:.1f} dakika")
    print("Nihai test kümesi kullanılmadı.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS_DIR / "scenario_summary.csv"
    folds_path = RESULTS_DIR / "scenario_folds.csv"

    summary.to_csv(summary_path, index=False)
    folds.to_csv(folds_path, index=False)

    print(f"\nSonuç dosyaları: {summary_path} ve {folds_path}")


if __name__ == "__main__":
    main()