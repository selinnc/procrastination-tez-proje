# -*- coding: utf-8 -*-
"""Veri setinin yapısını, dağılımlarını ve değişkenler arasındaki ilişkileri inceler."""

import numpy as np
import pandas as pd


df = pd.read_csv("original_dataset.csv")

pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", None)

print("\n--- Veri Seti Boyutu ---")
print(df.shape)

print("\n--- Sütun İsimleri ---")
print(df.columns.tolist())

print("\n--- İlk 10 Satır ---")
print(df.head(10).to_string(index=False))

print("\n--- Veri Tipleri ve Genel Bilgiler ---")
df.info()

print("\n--- Sütunlardaki Benzersiz Değer Sayıları ---")
print(df.nunique())

print("\n--- Eksik Değer Sayıları ---")
print(df.isnull().sum())

print("\n--- Tekrarlanan Satır Sayısı ---")
print(df.duplicated().sum())


categorical_cols = [
    "Profile",
    "Day_Of_Week",
    "Life_Event_Context",
    "Task_Type",
    "Mood_Label",
    "Distraction_Type",
    "Is_Completed",
]

for col in categorical_cols:
    print(f"\n--- {col} ---")

    distribution = pd.DataFrame({
        "Count": df[col].value_counts(),
        "Percentage": df[col].value_counts(normalize=True) * 100,
    })

    print(distribution.round(2).to_string())


print("\n--- Sayısal Değişkenlerin İstatistikleri ---")
numeric_summary = df.describe().T
print(numeric_summary.round(3).to_string())

dates = pd.to_datetime(df["Date"])

print("\n--- Tarih Aralığı ---")
print("Başlangıç:", dates.min())
print("Bitiş:", dates.max())

print("\n--- Katılımcı Başına Görev Sayısı ---")
print(df.groupby("Participant_ID").size().describe())

print("\n--- Profil Başına Katılımcı Sayısı ---")
print(df.groupby("Profile")["Participant_ID"].nunique())

print("\n--- Katılımcı Başına Farklı Profil Sayısı ---")
print(
    df.groupby("Participant_ID")["Profile"]
    .nunique()
    .value_counts()
)

print("\n--- Katılımcı Başına Günlük Görev Sayısı ---")
print(
    df.groupby(["Participant_ID", "Date"])
    .size()
    .describe()
)


profile_analysis = df.groupby("Profile").agg(
    Task_Count=("Participant_ID", "count"),
    Avg_Sleep=("Sleep_Hours", "mean"),
    Avg_Motivation=("Motivation", "mean"),
    Avg_Stress=("Stress_Level", "mean"),
    Avg_Focus=("Focus_Level", "mean"),
    Avg_Procrastination=("Procrastination_Mins", "mean"),
    Avg_Distraction=("Distraction_Duration_Mins", "mean"),
    Completion_Rate=("Is_Completed", "mean"),
    Avg_Satisfaction=("Satisfaction", "mean"),
)

profile_analysis["Completion_Rate"] *= 100
print(profile_analysis.round(2).to_string())


task_analysis = df.groupby("Task_Type").agg(
    Task_Count=("Task_Type", "count"),
    Avg_Difficulty=("Task_Difficulty", "mean"),
    Avg_Motivation=("Motivation", "mean"),
    Avg_Est_Duration=("Est_Duration_Mins", "mean"),
    Avg_Actual_Duration=("Actual_Duration_Mins", "mean"),
    Avg_Procrastination=("Procrastination_Mins", "mean"),
    Completion_Rate=("Is_Completed", "mean"),
)

task_analysis["Completion_Rate"] *= 100
print(task_analysis.round(2).to_string())


numeric_df = df.select_dtypes(include="number")
correlation = numeric_df.corr()

target_cols = [
    "Procrastination_Mins",
    "Is_Completed",
    "Actual_Duration_Mins",
]

for target in target_cols:
    print(f"\n--- {target} Korelasyonları ---")
    print(
        correlation[target]
        .drop(target)
        .sort_values(key=lambda x: x.abs(), ascending=False)
        .round(4)
        .to_string()
    )


comparison_cols = [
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
    "Procrastination_Mins",
    "Distraction_Duration_Mins",
    "State_Burnout",
    "State_Sleep_Debt",
]

completion_analysis = (
    df.groupby("Is_Completed")[comparison_cols]
    .mean()
    .T
)

completion_analysis.columns = ["Not_Completed", "Completed"]
completion_analysis["Difference"] = (
    completion_analysis["Completed"]
    - completion_analysis["Not_Completed"]
)

print(completion_analysis.round(3).to_string())


duration_analysis = df["Actual_Duration_Mins"] - (
    df["Est_Duration_Mins"]
    + df["Distraction_Duration_Mins"]
    + df["Procrastination_Mins"]
)

print("\n--- Süre Farkı İstatistikleri ---")
print(duration_analysis.describe())

print("\n--- Tam Eşleşen Kayıt Oranı (%) ---")
print(np.isclose(duration_analysis, 0).mean() * 100)