# -*- coding: utf-8 -*-
"""Özellik gruplarını çıkararak HistGradientBoosting_MAE modelinin başarısını karşılaştırır."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from preprocess import (
    FEATURE_COLUMNS,
    CATEGORICAL_COLUMNS,
    NUMERIC_COLUMNS,
    TARGET_COLUMN,
    GROUP_COLUMN,
)
from train_boosting import build_pipeline, N_SPLITS, N_THREADS


PROJECT_DIR = Path(__file__).resolve().parent
TRAIN_PATH = PROJECT_DIR / "data" / "processed" / "train.csv"
RESULTS_DIR = PROJECT_DIR / "results"

EXPERIMENTS = {
    f"Without_{feature}": [column for column in FEATURE_COLUMNS if column != feature]
    for feature in FEATURE_COLUMNS
}
EXPERIMENTS["Without_All_Categorical"] = NUMERIC_COLUMNS.copy()
EXPERIMENTS["Without_All_Numeric"] = CATEGORICAL_COLUMNS.copy()


def build_ablation_pipeline(features):
    """Seçili özelliklere göre ön işleme adımlarını kur."""
    categorical = [column for column in CATEGORICAL_COLUMNS if column in features]
    numeric = [column for column in NUMERIC_COLUMNS if column in features]

    pipeline = build_pipeline(loss="absolute_error")
    pipeline.set_params(
        preprocessor__transformers=[
            (
                "categorical",
                pipeline.named_steps["preprocessor"].transformers[0][1],
                categorical,
            ),
            ("numeric", "passthrough", numeric),
        ]
    )
    return pipeline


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
        raise ValueError("Eğitim verisinde eksik değer bulundu.")

    X = df[FEATURE_COLUMNS]
    y = pd.to_numeric(df[TARGET_COLUMN], errors="raise").to_numpy(dtype=float)
    groups = df[GROUP_COLUMN].to_numpy()

    cv = GroupKFold(n_splits=N_SPLITS)
    splits = list(cv.split(X, y, groups=groups))

    models = {"Full_17": FEATURE_COLUMNS}
    models.update(EXPERIMENTS)

    oof_predictions = {
        name: np.full(len(df), np.nan)
        for name in models
    }
    fold_records = []
    total_start = perf_counter()

    for fold, (train_idx, val_idx) in enumerate(splits, start=1):
        train_users = set(groups[train_idx])
        val_users = set(groups[val_idx])

        if train_users & val_users:
            raise RuntimeError("Eğitim ve doğrulama kümelerinde ortak katılımcı var.")

        for name, features in models.items():
            model = build_ablation_pipeline(features)

            with threadpool_limits(limits=N_THREADS):
                fit_start = perf_counter()
                model.fit(X.iloc[train_idx][features], y[train_idx])
                fit_seconds = perf_counter() - fit_start
                predictions = model.predict(X.iloc[val_idx][features])

            oof_predictions[name][val_idx] = predictions
            fold_records.append({
                "Experiment": name,
                "Fold": fold,
                "Feature_Count": len(features),
                "Validation_Records": len(val_idx),
                "Validation_Participants": len(val_users),
                "MAE": mean_absolute_error(y[val_idx], predictions),
                "Fit_Time_Seconds": fit_seconds,
            })

    if any(not np.isfinite(predictions).all() for predictions in oof_predictions.values()):
        raise RuntimeError("OOF tahminlerinde eksik veya geçersiz değer bulundu.")

    base_mae = mean_absolute_error(y, oof_predictions["Full_17"])
    summary_rows = []

    for name, features in models.items():
        predictions = oof_predictions[name]
        mae = mean_absolute_error(y, predictions)
        delta = mae - base_mae

        summary_rows.append({
            "Experiment": name,
            "Feature_Count": len(features),
            "OOF_MAE": mae,
            "MAE_Delta_vs_Full": delta,
            "MAE_Change_Pct": 100 * delta / base_mae,
            "Fold_MAE_Mean": np.mean([
                mean_absolute_error(y[val_idx], predictions[val_idx])
                for _, val_idx in splits
            ]),
            "Fit_Time_Total_Seconds": sum(
                record["Fit_Time_Seconds"]
                for record in fold_records
                if record["Experiment"] == name
            ),
        })

    summary = pd.DataFrame(summary_rows).sort_values("OOF_MAE").reset_index(drop=True)
    elapsed = perf_counter() - total_start

    print("--- ABLATION SONUÇLARI (OOF MAE'YE GÖRE SIRALI) ---")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nTam model OOF MAE: {base_mae:.4f} dakika")
    print("Pozitif MAE farkı, çıkarılan özelliğin yararlı olabileceğini gösterir.")
    print("Nihai test kümesi kullanılmadı.")
    print(f"Toplam süre: {elapsed / 60:.1f} dakika")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(RESULTS_DIR / "ablation_summary.csv", index=False)
    pd.DataFrame(fold_records).to_csv(RESULTS_DIR / "ablation_folds.csv", index=False)

    print(f"\nSonuçlar kaydedildi: {RESULTS_DIR}")


if __name__ == "__main__":
    main()