# -*- coding: utf-8 -*-
"""HistGradientBoosting modellerinin MAE ve MSE kayıplarını karşılaştırır."""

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


PROJECT_DIR = Path(__file__).resolve().parent
TRAIN_PATH = PROJECT_DIR / "data" / "processed" / "train.csv"
RESULTS_DIR = PROJECT_DIR / "results"

N_SPLITS = 5
RANDOM_STATE = 42
MAX_ITER = 100
LEARNING_RATE = 0.1
MAX_LEAF_NODES = 31
MIN_SAMPLES_LEAF = 50
L2_REGULARIZATION = 1.0
N_THREADS = 4

LOSS_FUNCTIONS = {
    "HistGradientBoosting_MSE": "squared_error",
    "HistGradientBoosting_MAE": "absolute_error",
}


def build_pipeline(loss):
    preprocessor = ColumnTransformer(
        [
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_COLUMNS,
            ),
            ("numeric", "passthrough", NUMERIC_COLUMNS),
        ],
        sparse_threshold=0.0,
    )

    regressor = HistGradientBoostingRegressor(
        loss=loss,
        max_iter=MAX_ITER,
        learning_rate=LEARNING_RATE,
        max_leaf_nodes=MAX_LEAF_NODES,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        l2_regularization=L2_REGULARIZATION,
        # Grup bazlı doğrulamayla tutarlı olması için otomatik erken durdurma kapalıdır.
        early_stopping=False,
        random_state=RANDOM_STATE,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", regressor),
    ])


def calculate_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
    }


def main():
    if not TRAIN_PATH.is_file():
        raise FileNotFoundError(
            f"Eğitim dosyası bulunamadı: {TRAIN_PATH}\n"
            "Önce preprocess.py dosyasını çalıştırın."
        )

    df = pd.read_csv(
        TRAIN_PATH,
        usecols=FEATURE_COLUMNS + [TARGET_COLUMN, GROUP_COLUMN],
        dtype={GROUP_COLUMN: "string"},
    )

    if df.isna().any().any():
        raise ValueError("Eğitim verisinde eksik değer tespit edildi.")

    X = df[FEATURE_COLUMNS]
    y = pd.to_numeric(df[TARGET_COLUMN], errors="raise").to_numpy(dtype=float)
    groups = df[GROUP_COLUMN].to_numpy()

    if not np.isfinite(y).all():
        raise ValueError("Hedef değişkende geçersiz sayısal değer var.")

    if df[GROUP_COLUMN].nunique() < N_SPLITS:
        raise ValueError("Çapraz doğrulama için katılımcı sayısı yetersiz.")

    cv = GroupKFold(n_splits=N_SPLITS)
    records = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y, groups=groups), start=1
    ):
        train_users = set(groups[train_idx])
        val_users = set(groups[val_idx])

        if train_users & val_users:
            raise RuntimeError("Eğitim ve doğrulamada ortak katılımcı var.")

        for model_name, loss in LOSS_FUNCTIONS.items():
            model = build_pipeline(loss)

            with threadpool_limits(limits=N_THREADS):
                start = perf_counter()
                model.fit(X.iloc[train_idx], y[train_idx])
                fit_time = perf_counter() - start

                train_pred = model.predict(X.iloc[train_idx])
                val_pred = model.predict(X.iloc[val_idx])

            train_metrics = calculate_metrics(y[train_idx], train_pred)
            val_metrics = calculate_metrics(y[val_idx], val_pred)
            gap = val_metrics["MAE"] - train_metrics["MAE"]
            negative_count = int(np.sum(val_pred < 0))

            records.append({
                "Model": model_name,
                "Loss": loss,
                "Fold": fold,
                "Train_Records": len(train_idx),
                "Validation_Records": len(val_idx),
                "Train_Participants": len(train_users),
                "Validation_Participants": len(val_users),
                **val_metrics,
                "Train_MAE": train_metrics["MAE"],
                "Train_RMSE": train_metrics["RMSE"],
                "Train_R2": train_metrics["R2"],
                "MAE_Gap": gap,
                "Negative_Predictions": negative_count,
                "Fit_Time_Seconds": fit_time,
            })

    fold_results = pd.DataFrame(records)
    summary = (
        fold_results.groupby("Model", sort=False)
        .agg(
            MAE_mean=("MAE", "mean"),
            MAE_std=("MAE", "std"),
            RMSE_mean=("RMSE", "mean"),
            RMSE_std=("RMSE", "std"),
            R2_mean=("R2", "mean"),
            R2_std=("R2", "std"),
            Train_MAE_mean=("Train_MAE", "mean"),
            Train_RMSE_mean=("Train_RMSE", "mean"),
            Train_R2_mean=("Train_R2", "mean"),
            MAE_Gap_mean=("MAE_Gap", "mean"),
            Negative_Predictions=("Negative_Predictions", "sum"),
            Fit_Time_mean=("Fit_Time_Seconds", "mean"),
        )
        .reset_index()
    )
    summary["Negative_Pct"] = (
        100 * summary["Negative_Predictions"] / len(df)
    )

    print("--- BOOSTING ÇAPRAZ DOĞRULAMA SONUÇLARI ---")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nKullanılan eğitim kaydı: {len(df):,}")
    print(f"Kullanılan katılımcı: {df[GROUP_COLUMN].nunique()}")
    print(f"Girdi sayısı: {len(FEATURE_COLUMNS)}")
    print("Nihai test kümesi kullanılmadı.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fold_path = RESULTS_DIR / "boosting_cv_folds.csv"
    summary_path = RESULTS_DIR / "boosting_cv_summary.csv"

    fold_results.to_csv(fold_path, index=False)
    summary.to_csv(summary_path, index=False)

    fields = ["Model", "MAE_mean", "RMSE_mean", "R2_mean"]
    comparisons = []

    for filename in [
        "baseline_cv_summary.csv",
        "linear_cv_summary.csv",
        "tree_cv_summary.csv",
        "forest_cv_summary.csv",
    ]:
        path = RESULTS_DIR / filename
        if path.is_file():
            comparisons.append(pd.read_csv(path)[fields])

    comparisons.append(summary[fields])
    comparison = (
        pd.concat(comparisons, ignore_index=True)
        .sort_values("MAE_mean", ignore_index=True)
    )

    print("\n--- MODEL KARŞILAŞTIRMASI (MAE'YE GÖRE SIRALI) ---")
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    for _, row in summary.iterrows():
        for name in ["median", "RandomForestRegressor"]:
            reference_mae = comparison.loc[
                comparison["Model"] == name,
                "MAE_mean",
            ]

            if len(reference_mae) == 1 and reference_mae.iloc[0] > 0:
                improvement = (
                    100 * (reference_mae.iloc[0] - row["MAE_mean"])
                    / reference_mae.iloc[0]
                )
                print(
                    f"{row['Model']} | {name} modeline göre "
                    f"MAE iyileşmesi: %{improvement:.2f}"
                )

    print(f"\nSonuç dosyaları: {fold_path} ve {summary_path}")


if __name__ == "__main__":
    main()