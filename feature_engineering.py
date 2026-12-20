# -*- coding: utf-8 -*-
"""Her görev için yalnızca geçmiş verilerden katılımcı bazlı özellikler üretir."""

from pathlib import Path

import numpy as np
import pandas as pd

from preprocess import FEATURE_COLUMNS, TARGET_COLUMN, GROUP_COLUMN


PROJECT_DIR = Path(__file__).resolve().parent
INPUT_PATH = PROJECT_DIR / "data" / "processed" / "train.csv"
OUTPUT_PATH = PROJECT_DIR / "data" / "processed" / "train_history.csv"

HISTORY_COLUMNS = [
    "Past_Task_Count",
    "Past_Avg_Procrastination",
    "Past_7D_Task_Count",
    "Past_7D_Avg_Procrastination",
]
EXTENDED_FEATURE_COLUMNS = FEATURE_COLUMNS + HISTORY_COLUMNS

# None iken yalnızca ISO (yyyy-mm-dd) ve dd.mm.yyyy biçimleri tanınır.
DATE_FORMAT = None


def parse_dates(s):
    """Belirsiz gün/ay sıralamalarını tahmin etmeden tarihleri çözümle."""
    s = s.astype("string").str.strip()

    if s.isna().any():
        raise ValueError("Date sütununda eksik tarih var.")

    fmt = DATE_FORMAT
    if fmt is None:
        if s.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
            fmt = "%Y-%m-%d"
        elif s.str.fullmatch(r"\d{2}\.\d{2}\.\d{4}").all():
            fmt = "%d.%m.%Y"
        else:
            raise ValueError(
                f"Tarih biçimi otomatik tanınamadı. Örnek: {s.iloc[0]!r}. "
                "DATE_FORMAT ayarını CSV'ye uygun olarak belirleyin."
            )

    return pd.to_datetime(s, format=fmt, errors="raise").dt.normalize()


def add_history_features(df):
    """Her görev için önceki günlerden geçmiş sayıları ve ortalamaları üret."""
    if df.empty:
        raise ValueError("Veri kümesi boş.")

    if df[[GROUP_COLUMN, "Date", TARGET_COLUMN]].isna().any().any():
        raise ValueError("Katılımcı, tarih veya hedef sütununda eksik değer var.")

    result = df.copy()
    result["_History_Date"] = parse_dates(result["Date"])
    result["_Original_Row"] = np.arange(len(result))

    # Aynı günün görev sırası bilinmediğinden kişi-gün seviyesinde özetle.
    daily = (
        result.groupby([GROUP_COLUMN, "_History_Date"], as_index=False)
        .agg(
            Day_Count=(TARGET_COLUMN, "count"),
            Day_Sum=(TARGET_COLUMN, "sum"),
        )
        .sort_values([GROUP_COLUMN, "_History_Date"])
        .reset_index(drop=True)
    )

    # Geçmiş toplamından bugünün görevlerini çıkararak geçmiş ortalamasını hesapla.
    grouped = daily.groupby(GROUP_COLUMN, sort=False)
    daily["Past_Task_Count"] = grouped["Day_Count"].cumsum() - daily["Day_Count"]
    past_sum = grouped["Day_Sum"].cumsum() - daily["Day_Sum"]
    daily["Past_Avg_Procrastination"] = (
        past_sum / daily["Past_Task_Count"].replace(0, np.nan)
    )

    # Son 7 takvim günü aralığı bugünü içermez: [bugün-7 gün, bugün).
    previous_week = (
        daily.groupby(GROUP_COLUMN, sort=False)
        .rolling("7D", on="_History_Date", closed="left")[["Day_Count", "Day_Sum"]]
        .sum()
        .reset_index()
        .rename(columns={
            "Day_Count": "Past_7D_Task_Count",
            "Day_Sum": "Past_7D_Sum",
        })
    )

    daily = daily.merge(
        previous_week,
        on=[GROUP_COLUMN, "_History_Date"],
        how="left",
        validate="one_to_one",
    )

    daily["Past_7D_Task_Count"] = (
        daily["Past_7D_Task_Count"].fillna(0).astype(int)
    )
    daily["Past_7D_Avg_Procrastination"] = (
        daily["Past_7D_Sum"]
        / daily["Past_7D_Task_Count"].replace(0, np.nan)
    )

    # Aynı kullanıcı ve tarihteki görevler aynı geçmiş özelliklerini alır.
    result = result.merge(
        daily[[GROUP_COLUMN, "_History_Date"] + HISTORY_COLUMNS],
        on=[GROUP_COLUMN, "_History_Date"],
        how="left",
        validate="many_to_one",
        sort=False,
    )
    result = (
        result.sort_values("_Original_Row")
        .drop(columns=["_Original_Row", "_History_Date"])
        .reset_index(drop=True)
    )

    if len(result) != len(df):
        raise RuntimeError("Özellik üretiminde kayıt sayısı değişti.")

    if result[["Past_Task_Count", "Past_7D_Task_Count"]].isna().any().any():
        raise RuntimeError("Geçmiş görev sayısı eksik kaldı.")

    if (result["Past_7D_Task_Count"] > result["Past_Task_Count"]).any():
        raise RuntimeError("7 günlük görev sayısı toplam geçmişten büyük.")

    for count_col, mean_col in [
        ("Past_Task_Count", "Past_Avg_Procrastination"),
        ("Past_7D_Task_Count", "Past_7D_Avg_Procrastination"),
    ]:
        if not (result[count_col].eq(0) == result[mean_col].isna()).all():
            raise RuntimeError(f"Geçmiş ortalaması tutarsız: {mean_col}")

    return result


def main():
    if not INPUT_PATH.is_file():
        raise FileNotFoundError(f"Eğitim dosyası bulunamadı: {INPUT_PATH}")

    df = pd.read_csv(
        INPUT_PATH,
        dtype={GROUP_COLUMN: "string", "Date": "string"},
    )
    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="raise")

    if not np.isfinite(df[TARGET_COLUMN]).all():
        raise ValueError("Hedef değişkende geçersiz sayısal değer var.")

    enriched = add_history_features(df)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

    print(f"Geçmiş özellikleri eklendi: {len(HISTORY_COLUMNS)}")
    print(f"Toplam girdi sayısı: {len(EXTENDED_FEATURE_COLUMNS)}")
    print(f"Sonuç dosyası: {OUTPUT_PATH}")
    print("Nihai test kümesi kullanılmadı.")


if __name__ == "__main__":
    main()