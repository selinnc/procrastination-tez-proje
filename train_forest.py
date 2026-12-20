# -*- coding: utf-8 -*-
"""Random Forest modelini katılımcı bazlı çapraz doğrulamayla değerlendirir."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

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
N_ESTIMATORS = 50
MAX_DEPTH = 12
MIN_SAMPLES_LEAF = 50
MAX_FEATURES = 0.5
N_JOBS = 4


def build_pipeline():
    preprocessor = ColumnTransformer(
        [
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_COLUMNS,
            ),
            ("numeric", "passthrough", NUMERIC_COLUMNS),
        ]
    )

    regressor = RandomForestRegressor(
        n_estimators=N_ESTIMATORS,
        criterion="squared_error",
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        max_features=MAX_FEATURES,
        bootstrap=True,
        n_jobs=N_JOBS,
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

        # Her katın encoder'ı yalnızca o katın eğitim verisinde öğrenilir.
        model = build_pipeline()
        start_time = perf_counter()
        model.fit(X.iloc[train_idx], y[train_idx])
        fit_time = perf_counter() - start_time

        train_pred = model.predict(X.iloc[train_idx])
        val_pred = model.predict(X.iloc[val_idx])

        train_metrics = calculate_metrics(y[train_idx], train_pred)
        val_metrics = calculate_metrics(y[val_idx], val_pred)
        mae_gap = val_metrics["MAE"] - train_metrics["MAE"]

        forest = model.named_steps["model"]
        average_depth = float(
            np.mean([tree.get_depth() for tree in forest.estimators_])
        )
        average_leaves = float(
            np.mean([tree.get_n_leaves() for tree in forest.estimators_])
        )

        records.append({
            "Model": "RandomForestRegressor",
            "Fold": fold,
            "Train_Records": len(train_idx),
            "Validation_Records": len(val_idx),
            "Train_Participants": len(train_users),
            "Validation_Participants": len(val_users),
            **val_metrics,
            "Train_MAE": train_metrics["MAE"],
            "Train_RMSE": train_metrics["RMSE"],
            "Train_R2": train_metrics["R2"],
            "MAE_Gap": mae_gap,
            "Average_Tree_Depth": average_depth,
            "Average_Tree_Leaves": average_leaves,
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
            Fit_Time_mean=("Fit_Time_Seconds", "mean"),
        )
        .reset_index()
    )

    print("--- RANDOM FOREST ÇAPRAZ DOĞRULAMA SONUÇLARI ---")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nKullanılan eğitim kaydı: {len(df):,}")
    print(f"Kullanılan katılımcı: {df[GROUP_COLUMN].nunique()}")
    print(f"Girdi sayısı: {len(FEATURE_COLUMNS)}")
    print("Nihai test kümesi kullanılmadı.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fold_path = RESULTS_DIR / "forest_cv_folds.csv"
    summary_path = RESULTS_DIR / "forest_cv_summary.csv"

    fold_results.to_csv(fold_path, index=False)
    summary.to_csv(summary_path, index=False)

    fields = ["Model", "MAE_mean", "RMSE_mean", "R2_mean"]
    comparisons = []

    for filename in [
        "baseline_cv_summary.csv",
        "linear_cv_summary.csv",
        "tree_cv_summary.csv",
    ]:
        path = RESULTS_DIR / filename
        if path.is_file():
            comparisons.append(pd.read_csv(path)[fields])

    comparisons.append(summary[fields])
    comparison = pd.concat(comparisons, ignore_index=True)

    print("\n--- MODEL KARŞILAŞTIRMASI ---")
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    for name in ["median", "LinearRegression", "DecisionTreeRegressor"]:
        reference_mae = comparison.loc[
            comparison["Model"] == name,
            "MAE_mean",
        ]

        if len(reference_mae) == 1 and reference_mae.iloc[0] > 0:
            improvement = (
                100 * (reference_mae.iloc[0] - summary.loc[0, "MAE_mean"])
                / reference_mae.iloc[0]
            )
            print(f"{name} modeline göre MAE iyileşmesi: %{improvement:.2f}")

    print(f"\nSonuç dosyaları: {fold_path} ve {summary_path}")


if __name__ == "__main__":
    main()