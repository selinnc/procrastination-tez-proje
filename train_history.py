# -*- coding: utf-8 -*-
"""17 ve 21 girdili Boosting modellerini aynı doğrulama katlarında karşılaştırır."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from preprocess import (
    FEATURE_COLUMNS,
    CATEGORICAL_COLUMNS,
    NUMERIC_COLUMNS,
    TARGET_COLUMN,
    GROUP_COLUMN,
)
from feature_engineering import HISTORY_COLUMNS, EXTENDED_FEATURE_COLUMNS
from train_boosting import build_pipeline, N_SPLITS, N_THREADS


PROJECT_DIR = Path(__file__).resolve().parent
TRAIN_PATH = PROJECT_DIR / "data" / "processed" / "train_history.csv"
RESULTS_DIR = PROJECT_DIR / "results"

EXPERIMENTS = {
    "Original_17": FEATURE_COLUMNS,
    "History_21": EXTENDED_FEATURE_COLUMNS,
}
BUCKET_LABELS = ["0", "1-4", "5-19", "20-49", "50+"]


def make_model(use_history):
    """Luo aiemman Boosting-mallin samoilla asetuksilla."""
    model = build_pipeline(loss="absolute_error")

    if use_history:
        model.set_params(
            preprocessor__transformers=[
                (
                    "categorical",
                    OneHotEncoder(handle_unknown="ignore"),
                    CATEGORICAL_COLUMNS,
                ),
                (
                    "numeric",
                    "passthrough",
                    NUMERIC_COLUMNS + HISTORY_COLUMNS,
                ),
            ]
        )

    return model


def calculate_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred) if len(y_true) > 1 else np.nan,
    }


def main():
    if not TRAIN_PATH.is_file():
        raise FileNotFoundError(
            f"Dosya bulunamadı: {TRAIN_PATH}\n"
            "Önce feature_engineering.py dosyasını çalıştırın."
        )

    df = pd.read_csv(
        TRAIN_PATH,
        usecols=EXTENDED_FEATURE_COLUMNS + [TARGET_COLUMN, GROUP_COLUMN],
        dtype={GROUP_COLUMN: "string"},
    )

    required = FEATURE_COLUMNS + [
        TARGET_COLUMN,
        GROUP_COLUMN,
        "Past_Task_Count",
        "Past_7D_Task_Count",
    ]
    if df[required].isna().any().any():
        raise ValueError(
            "Mevcut özelliklerde, hedefte veya geçmiş sayılarında eksik değer var."
        )

    for count, average in [
        ("Past_Task_Count", "Past_Avg_Procrastination"),
        ("Past_7D_Task_Count", "Past_7D_Avg_Procrastination"),
    ]:
        if (df[count] < 0).any() or not (
            df[count].eq(0) == df[average].isna()
        ).all():
            raise ValueError(f"Geçmiş özelliğinde tutarsızlık: {average}")

    y = pd.to_numeric(df[TARGET_COLUMN], errors="raise").to_numpy(dtype=float)
    groups = df[GROUP_COLUMN].to_numpy()

    if not np.isfinite(y).all():
        raise ValueError("Hedef değişkende geçersiz sayısal değer var.")

    # Her doğrulama katında tüm katılımcılar eğitimden ayrı tutulur.
    # Geçmiş özellikleri tahmin anında bilinen önceki günlerin sonuçlarını kullanır.
    cv = GroupKFold(n_splits=N_SPLITS)
    fold_records = []
    oof = {
        name: np.full(len(df), np.nan)
        for name in EXPERIMENTS
    }

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(df, y, groups=groups), start=1
    ):
        train_users = set(groups[train_idx])
        val_users = set(groups[val_idx])

        if train_users & val_users:
            raise RuntimeError("Eğitim ve doğrulamada ortak katılımcı var.")

        for name, features in EXPERIMENTS.items():
            X = df[features]
            model = make_model(use_history=(name == "History_21"))

            with threadpool_limits(limits=N_THREADS):
                start = perf_counter()
                model.fit(X.iloc[train_idx], y[train_idx])
                fit_time = perf_counter() - start

                train_pred = model.predict(X.iloc[train_idx])
                val_pred = model.predict(X.iloc[val_idx])

            oof[name][val_idx] = val_pred
            train_metrics = calculate_metrics(y[train_idx], train_pred)
            val_metrics = calculate_metrics(y[val_idx], val_pred)

            fold_records.append({
                "Model": name,
                "Fold": fold,
                "Feature_Count": len(features),
                "Train_Records": len(train_idx),
                "Validation_Records": len(val_idx),
                **val_metrics,
                "Train_MAE": train_metrics["MAE"],
                "MAE_Gap": val_metrics["MAE"] - train_metrics["MAE"],
                "Negative_Predictions": int(np.sum(val_pred < 0)),
                "Fit_Time_Seconds": fit_time,
            })

    folds = pd.DataFrame(fold_records)
    summary = (
        folds.groupby("Model", sort=False)
        .agg(
            Feature_Count=("Feature_Count", "first"),
            MAE_mean=("MAE", "mean"),
            MAE_std=("MAE", "std"),
            RMSE_mean=("RMSE", "mean"),
            RMSE_std=("RMSE", "std"),
            R2_mean=("R2", "mean"),
            R2_std=("R2", "std"),
            Train_MAE_mean=("Train_MAE", "mean"),
            MAE_Gap_mean=("MAE_Gap", "mean"),
            Negative_Predictions=("Negative_Predictions", "sum"),
            Fit_Time_mean=("Fit_Time_Seconds", "mean"),
        )
        .reset_index()
    )

    mae_17 = summary.loc[summary["Model"] == "Original_17", "MAE_mean"].iloc[0]
    mae_21 = summary.loc[summary["Model"] == "History_21", "MAE_mean"].iloc[0]

    print("--- 17 / 21 GİRDİLİ MODEL KARŞILAŞTIRMASI ---")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"MAE farkı (17 - 21): {mae_17 - mae_21:.4f} dakika")
    if mae_17 > 0:
        print(f"MAE iyileşmesi: %{100 * (mae_17 - mae_21) / mae_17:.2f}")

    if any(not np.isfinite(predictions).all() for predictions in oof.values()):
        raise RuntimeError(
            "Doğrulama tahminlerinde eksik veya geçersiz değer var."
        )

    # Aynı görevlerdeki OOF tahminlerini geçmiş görev sayısına göre karşılaştır.
    buckets = pd.cut(
        df["Past_Task_Count"],
        bins=[-1, 0, 4, 19, 49, np.inf],
        labels=BUCKET_LABELS,
    )
    bucket_records = []

    for label in BUCKET_LABELS:
        mask = buckets.eq(label).to_numpy()
        record_count = int(mask.sum())

        if record_count == 0:
            continue

        mae_17 = mean_absolute_error(y[mask], oof["Original_17"][mask])
        mae_21 = mean_absolute_error(y[mask], oof["History_21"][mask])

        bucket_records.append({
            "Past_Tasks": label,
            "Records": record_count,
            "Participants": len(set(groups[mask])),
            "MAE_17": mae_17,
            "MAE_21": mae_21,
            "MAE_Improvement_Mins": mae_17 - mae_21,
            "MAE_Improvement_Pct": (
                100 * (mae_17 - mae_21) / mae_17
                if mae_17 > 0
                else np.nan
            ),
        })

    by_history = pd.DataFrame(bucket_records)

    print("\n--- GEÇMİŞ GÖREV SAYISINA GÖRE MAE ---")
    print(by_history.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("Kategori MAE'leri tüm doğrulama tahminlerinden hesaplanmıştır.")
    print("Nihai test kümesi kullanılmadı.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    folds_path = RESULTS_DIR / "history_cv_folds.csv"
    summary_path = RESULTS_DIR / "history_cv_summary.csv"
    history_path = RESULTS_DIR / "history_cv_by_task_count.csv"

    folds.to_csv(folds_path, index=False)
    summary.to_csv(summary_path, index=False)
    by_history.to_csv(history_path, index=False)

    print(f"\nSonuç dosyaları: {folds_path}, {summary_path}, {history_path}")


if __name__ == "__main__":
    main()