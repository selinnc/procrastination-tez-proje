# -*- coding: utf-8 -*-
"""Ortalama ve medyan tahminlerini katılımcı bazlı çapraz doğrulamayla karşılaştırır."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold


PROJECT_DIR = Path(__file__).resolve().parent
TRAIN_PATH = PROJECT_DIR / "data" / "processed" / "train.csv"
RESULTS_DIR = PROJECT_DIR / "results"

TARGET_COLUMN = "Procrastination_Mins"
GROUP_COLUMN = "Participant_ID"
N_SPLITS = 5


def main():
    if not TRAIN_PATH.is_file():
        raise FileNotFoundError(
            f"Eğitim dosyası bulunamadı: {TRAIN_PATH}\n"
            "Önce preprocess.py dosyasını çalıştırın."
        )

    df = pd.read_csv(
        TRAIN_PATH,
        usecols=[GROUP_COLUMN, TARGET_COLUMN],
        dtype={GROUP_COLUMN: "string"},
    )

    if df.isna().any().any():
        raise ValueError("Eğitim verisinde eksik katılımcı veya hedef değeri var.")

    y = pd.to_numeric(df[TARGET_COLUMN], errors="raise").to_numpy(dtype=float)
    groups = df[GROUP_COLUMN].to_numpy()

    if not np.isfinite(y).all():
        raise ValueError("Hedef değişkende geçersiz sayısal değer var.")

    if df[GROUP_COLUMN].nunique() < N_SPLITS:
        raise ValueError("5 katlı çapraz doğrulama için katılımcı sayısı yetersiz.")

    # DummyRegressor girdi özelliklerini kullanmadığı için sıfırlardan oluşan X yeterlidir.
    X = np.zeros((len(df), 1))

    cv = GroupKFold(n_splits=N_SPLITS)
    records = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y, groups=groups), start=1
    ):
        train_users = set(groups[train_idx])
        val_users = set(groups[val_idx])

        if train_users & val_users:
            raise RuntimeError("Çapraz doğrulamada ortak katılımcı bulundu.")

        for strategy in ["mean", "median"]:
            model = DummyRegressor(strategy=strategy)
            model.fit(X[train_idx], y[train_idx])
            predictions = model.predict(X[val_idx])

            records.append({
                "Model": strategy,
                "Fold": fold,
                "Train_Records": len(train_idx),
                "Validation_Records": len(val_idx),
                "Train_Participants": len(train_users),
                "Validation_Participants": len(val_users),
                "Constant_Prediction": float(model.constant_.ravel()[0]),
                "MAE": mean_absolute_error(y[val_idx], predictions),
                "RMSE": np.sqrt(mean_squared_error(y[val_idx], predictions)),
                "R2": r2_score(y[val_idx], predictions),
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
        )
        .reset_index()
    )

    print("--- BASELINE ÇAPRAZ DOĞRULAMA SONUÇLARI ---")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nKullanılan eğitim kaydı: {len(df):,}")
    print(f"Kullanılan katılımcı: {df[GROUP_COLUMN].nunique()}")
    print(f"Eğitim kümesinin ortalaması: {np.mean(y):.2f} dakika")
    print(f"Eğitim kümesinin medyanı: {np.median(y):.2f} dakika")
    print("Nihai test kümesi kullanılmadı.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fold_results.to_csv(RESULTS_DIR / "baseline_cv_folds.csv", index=False)
    summary.to_csv(RESULTS_DIR / "baseline_cv_summary.csv", index=False)

    print(f"\nSonuçlar kaydedildi: {RESULTS_DIR}")


if __name__ == "__main__":
    main()