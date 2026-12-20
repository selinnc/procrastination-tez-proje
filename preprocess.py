# -*- coding: utf-8 -*-
"""Model girdilerini hazırlar ve veriyi katılımcı bazında eğitim/test kümelerine ayırır."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


PROJECT_DIR = Path(__file__).resolve().parent
INPUT_PATH = PROJECT_DIR / "data" / "original_dataset.csv"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"

TEST_SIZE = 0.20
RANDOM_STATE = 42

TARGET_COLUMN = "Procrastination_Mins"
GROUP_COLUMN = "Participant_ID"

# Grup kimliği ve tarih model girdisi değildir; veri ayrımı ve analiz için saklanır.
METADATA_COLUMNS = [GROUP_COLUMN, "Date"]

CATEGORICAL_COLUMNS = [
    "Profile",
    "Day_Of_Week",
    "Life_Event_Context",
    "Task_Type",
    "Mood_Label",
]

NUMERIC_COLUMNS = [
    "Sleep_Hours",
    "Fatigue_Level",
    "Energy_Level",
    "Task_Difficulty",
    "Deadline_Urgency",
    "Est_Duration_Mins",
    "Stress_Level",
    "Mood_Score",
    "Motivation",
    "Focus_Level",
    "State_Burnout",
    "State_Sleep_Debt",
]

FEATURE_COLUMNS = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS
REQUIRED_COLUMNS = METADATA_COLUMNS + FEATURE_COLUMNS + [TARGET_COLUMN]


def load_dataset(path):
    """CSV'yi oku, gerekli sütunları seç ve veri tiplerini kontrol et."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Veri seti bulunamadı: {path}\n"
            "preprocess.py dosyasını proje ana klasörüne yerleştirin."
        )

    df = pd.read_csv(
        path,
        usecols=REQUIRED_COLUMNS,
        dtype={
            col: "string"
            for col in METADATA_COLUMNS + CATEGORICAL_COLUMNS
        },
        encoding="utf-8-sig",
    )

    # Yalnızca seçilen sütunları belirlenen sırada tut.
    df = df[REQUIRED_COLUMNS].copy()

    for col in NUMERIC_COLUMNS + [TARGET_COLUMN]:
        df[col] = pd.to_numeric(df[col], errors="raise")

    if df.empty:
        raise ValueError("Veri seti boş.")

    missing = df.isna().sum()
    if missing.any():
        raise ValueError(f"Eksik değer tespit edildi:\n{missing[missing > 0]}")

    if not np.isfinite(df[NUMERIC_COLUMNS + [TARGET_COLUMN]].to_numpy()).all():
        raise ValueError("Sayısal sütunlarda sonsuz değer tespit edildi.")

    if (df[TARGET_COLUMN] < 0).any():
        raise ValueError("Erteleme süresi negatif olamaz.")

    if df[GROUP_COLUMN].nunique() < 2:
        raise ValueError("Veri ayrımı için en az iki katılımcı gerekir.")

    return df


def split_dataset(df):
    """Katılımcıları eğitim ve test kümelerine ayır."""
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    train_idx, test_idx = next(
        splitter.split(df, groups=df[GROUP_COLUMN])
    )

    train_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()

    train_users = set(train_df[GROUP_COLUMN])
    test_users = set(test_df[GROUP_COLUMN])

    if train_users & test_users:
        raise RuntimeError("Eğitim ve test kümelerinde ortak katılımcı var.")

    if len(train_df) + len(test_df) != len(df):
        raise RuntimeError("Veri ayrımı sırasında kayıt sayısı değişti.")

    return train_df, test_df


def main():
    df = load_dataset(INPUT_PATH)
    train_df, test_df = split_dataset(df)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_path = OUTPUT_DIR / "train.csv"
    test_path = OUTPUT_DIR / "test.csv"

    # Ölçeklendirme veya özellik öğrenme bu aşamada yapılmaz.
    train_df.to_csv(train_path, index=False, encoding="utf-8")
    test_df.to_csv(test_path, index=False, encoding="utf-8")

    print("Veri ön işleme tamamlandı.")
    print(f"Eğitim kümesi: {len(train_df):,} kayıt, "
          f"{train_df[GROUP_COLUMN].nunique()} katılımcı")
    print(f"Test kümesi: {len(test_df):,} kayıt, "
          f"{test_df[GROUP_COLUMN].nunique()} katılımcı")
    print(f"Model girdisi: {len(FEATURE_COLUMNS)} sütun")
    print(f"Sonuç dosyaları: {train_path} ve {test_path}")


if __name__ == "__main__":
    main()