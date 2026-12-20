# -*- coding: utf-8 -*-
"""Her kullanıcının görevlerini kronolojik olarak eğitim ve test kümelerine ayırır."""

from pathlib import Path

import numpy as np
import pandas as pd

from preprocess import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    GROUP_COLUMN,
    NUMERIC_COLUMNS,
)


PROJECT_DIR = Path(__file__).resolve().parent
INPUT_PATH = PROJECT_DIR / "data" / "original_dataset.csv"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
TRAIN_PATH = OUTPUT_DIR / "temporal_train.csv"
TEST_PATH = OUTPUT_DIR / "temporal_test.csv"
SPLIT_INFO_PATH = OUTPUT_DIR / "temporal_split_info.csv"

TEST_DATE_FRACTION = 0.20
MIN_TRAIN_DATES = 5
MIN_TEST_DATES = 1


def parse_dates(values):
    """ISO ve dd.mm.yyyy biçimindeki tarihleri çözümle."""
    values = values.astype("string").str.strip()

    if values.isna().any():
        raise ValueError("Date sütununda eksik tarih bulundu.")

    if values.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        fmt = "%Y-%m-%d"
    elif values.str.fullmatch(r"\d{2}\.\d{2}\.\d{4}").all():
        fmt = "%d.%m.%Y"
    else:
        raise ValueError(
            f"Tarih biçimi tanınmadı (örnek: {values.iloc[0]!r}). "
            "Tarih biçimini parse_dates fonksiyonuna ekleyin."
        )

    return pd.to_datetime(values, format=fmt, errors="raise").dt.normalize()


def main():
    if not INPUT_PATH.is_file():
        raise FileNotFoundError(f"Orijinal veri seti bulunamadı: {INPUT_PATH}")

    required = [GROUP_COLUMN, "Date"] + FEATURE_COLUMNS + [TARGET_COLUMN]
    df = pd.read_csv(
        INPUT_PATH,
        usecols=required,
        dtype={GROUP_COLUMN: "string", "Date": "string"},
    )

    if df[required].isna().any().any():
        raise ValueError("Seçilen sütunlarda eksik değer bulundu.")

    for column in NUMERIC_COLUMNS + [TARGET_COLUMN]:
        df[column] = pd.to_numeric(df[column], errors="raise")

    if not np.isfinite(df[NUMERIC_COLUMNS + [TARGET_COLUMN]].to_numpy()).all():
        raise ValueError("Sayısal alanlarda geçersiz değer bulundu.")

    df["_Date"] = parse_dates(df["Date"])
    train_parts, test_parts, metadata = [], [], []

    # Her kullanıcı ayrı bölünür; aynı gündeki görevler aynı kümede kalır.
    for participant, part in df.groupby(GROUP_COLUMN, sort=False):
        dates = np.array(sorted(part["_Date"].unique()))
        n_dates = len(dates)

        if n_dates < MIN_TRAIN_DATES + MIN_TEST_DATES:
            continue

        n_test_dates = max(
            MIN_TEST_DATES,
            int(np.ceil(n_dates * TEST_DATE_FRACTION)),
        )
        n_test_dates = min(n_test_dates, n_dates - MIN_TRAIN_DATES)
        cutoff = dates[-n_test_dates]

        train_part = part[part["_Date"] < cutoff].copy()
        test_part = part[part["_Date"] >= cutoff].copy()

        if train_part.empty or test_part.empty:
            continue

        if train_part["_Date"].max() >= test_part["_Date"].min():
            raise RuntimeError(f"{participant}: zaman sırası bozuldu.")

        train_parts.append(train_part)
        test_parts.append(test_part)
        metadata.append({
            GROUP_COLUMN: participant,
            "Train_Dates": train_part["_Date"].nunique(),
            "Test_Dates": test_part["_Date"].nunique(),
            "Train_Records": len(train_part),
            "Test_Records": len(test_part),
            "Cutoff_Date": pd.Timestamp(cutoff).strftime("%Y-%m-%d"),
        })

    train = pd.concat(train_parts, ignore_index=True)
    test = pd.concat(test_parts, ignore_index=True)
    split_info = pd.DataFrame(metadata)

    # Bu deneyde kullanıcılar iki kümede de bulunur; görev tarihleri ayrıdır.
    if set(train[GROUP_COLUMN]) != set(test[GROUP_COLUMN]):
        raise RuntimeError("Beklenmeyen biçimde train/test katılımcıları farklı.")

    train_test_days = set(zip(train[GROUP_COLUMN], train["_Date"])) & set(
        zip(test[GROUP_COLUMN], test["_Date"])
    )
    if train_test_days:
        raise RuntimeError("Aynı kullanıcı-gün train ve testte birlikte bulundu.")

    train = train.drop(columns="_Date")
    test = test.drop(columns="_Date")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN_PATH, index=False, encoding="utf-8")
    test.to_csv(TEST_PATH, index=False, encoding="utf-8")
    split_info.to_csv(SPLIT_INFO_PATH, index=False, encoding="utf-8")

    print("Kronolojik kullanıcı içi ayrım tamamlandı.")
    print(f"Eğitim kümesi: {len(train):,} kayıt")
    print(f"Test kümesi: {len(test):,} kayıt")
    print(f"Her iki kümede bulunan katılımcı: {len(split_info)}")
    print(f"Sonuç dosyaları: {TRAIN_PATH}, {TEST_PATH}, {SPLIT_INFO_PATH}")


if __name__ == "__main__":
    main()