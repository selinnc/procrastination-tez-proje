# -*- coding: utf-8 -*-
"""Doğrusal regresyonu katılımcı bazlı çapraz doğrulamayla değerlendirir."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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


def build_pipeline():
    """Ön işleme adımlarını ve regresyon modelini tek işlem hattında birleştir."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", drop="first"),
                CATEGORICAL_COLUMNS,
            ),
            ("numeric", StandardScaler(), NUMERIC_COLUMNS),
        ],
        remainder="drop",
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", LinearRegression()),
    ])


def main():
    if not TRAIN_PATH.is_file():
        raise FileNotFoundError(
            f"Eğitim dosyası bulunamadı: {TRAIN_PATH}\n"
            "Önce preprocess.py dosyasını çalıştırın."
        )

    df = pd.read_csv(
        TRAIN_PATH,
        dtype={GROUP_COLUMN: "string"},
        usecols=FEATURE_COLUMNS + [GROUP_COLUMN, TARGET_COLUMN],
    )

    if df.isna().any().any():
        raise ValueError("Eğitim verisinde eksik değer tespit edildi.")

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN].to_numpy(dtype=float)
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

        # Her kat için yeni model kurulur; ön işleme yalnızca eğitim verisinde öğrenilir.
        model = build_pipeline()
        model.fit(X.iloc[train_idx], y[train_idx])
        predictions = model.predict(X.iloc[val_idx])

        mae = mean_absolute_error(y[val_idx], predictions)
        rmse = np.sqrt(mean_squared_error(y[val_idx], predictions))
        r2 = r2_score(y[val_idx], predictions)
        negative_count = int(np.sum(predictions < 0))
        negative_pct = 100 * negative_count / len(val_idx)

        records.append({
            "Model": "LinearRegression",
            "Fold": fold,
            "Train_Records": len(train_idx),
            "Validation_Records": len(val_idx),
            "Train_Participants": len(train_users),
            "Validation_Participants": len(val_users),
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "Negative_Predictions": negative_count,
            "Negative_Pct": negative_pct,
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
            Negative_Predictions=("Negative_Predictions", "sum"),
        )
        .reset_index()
    )
    summary["Negative_Pct"] = (
        100 * summary["Negative_Predictions"] / len(df)
    )

    print("--- DOĞRUSAL REGRESYON ÇAPRAZ DOĞRULAMA SONUÇLARI ---")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nKullanılan eğitim kaydı: {len(df):,}")
    print(f"Kullanılan katılımcı: {df[GROUP_COLUMN].nunique()}")
    print(f"Girdi sayısı: {len(FEATURE_COLUMNS)}")
    print("Nihai test kümesi kullanılmadı.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fold_path = RESULTS_DIR / "linear_cv_folds.csv"
    summary_path = RESULTS_DIR / "linear_cv_summary.csv"

    fold_results.to_csv(fold_path, index=False)
    summary.to_csv(summary_path, index=False)

    baseline_path = RESULTS_DIR / "baseline_cv_summary.csv"
    if baseline_path.is_file():
        baseline = pd.read_csv(baseline_path)
        fields = ["Model", "MAE_mean", "RMSE_mean", "R2_mean"]
        comparison = pd.concat(
            [baseline[fields], summary[fields]],
            ignore_index=True,
        )

        print("\n--- BASELINE İLE KARŞILAŞTIRMA ---")
        print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

        median_mae = baseline.loc[
            baseline["Model"] == "median",
            "MAE_mean",
        ]
        if len(median_mae) == 1 and median_mae.iloc[0] > 0:
            improvement = (
                100 * (median_mae.iloc[0] - summary.loc[0, "MAE_mean"])
                / median_mae.iloc[0]
            )
            print(f"Medyan baseline'a göre MAE iyileşmesi: %{improvement:.2f}")

    print(f"\nSonuç dosyaları: {fold_path} ve {summary_path}")


if __name__ == "__main__":
    main()