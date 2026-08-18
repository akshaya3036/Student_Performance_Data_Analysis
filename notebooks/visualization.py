# ============================================================
# TASK 3: DATA VISUALIZATION
# ============================================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# 1. FOLDER SETUP
# ============================================================

CHARTS_FOLDER = "outputs/charts"

os.makedirs(CHARTS_FOLDER, exist_ok=True)


# ============================================================
# 2. LOAD DATASET
# ============================================================

df = pd.read_csv("data/dataset.csv")

print("=" * 60)
print("TASK 3: DATA VISUALIZATION")
print("=" * 60)

print("\nDataset loaded successfully!")

print("\nDataset shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())


# ============================================================
# 3. VISUALIZATION STYLE
# ============================================================

sns.set_theme(style="whitegrid")

plt.rcParams["figure.figsize"] = (10, 6)


# ============================================================
# 4. GENDER DISTRIBUTION
# ============================================================

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Gender"
)

plt.title("Student Gender Distribution")
plt.xlabel("Gender")
plt.ylabel("Number of Students")

plt.tight_layout()

plt.savefig(
    f"{CHARTS_FOLDER}/01_gender_distribution.png",
    dpi=300
)

plt.show()
plt.close()


# ============================================================
# 5. COURSE DISTRIBUTION
# ============================================================

plt.figure(figsize=(9, 5))

sns.countplot(
    data=df,
    x="Course",
    order=df["Course"].value_counts().index
)

plt.title("Students by Course")
plt.xlabel("Course")
plt.ylabel("Number of Students")

plt.tight_layout()

plt.savefig(
    f"{CHARTS_FOLDER}/02_course_distribution.png",
    dpi=300
)

plt.show()
plt.close()


# ============================================================
# 6. CITY DISTRIBUTION
# ============================================================

plt.figure(figsize=(9, 5))

sns.countplot(
    data=df,
    x="City",
    order=df["City"].value_counts().index
)

plt.title("Students by City")
plt.xlabel("City")
plt.ylabel("Number of Students")

plt.xticks(rotation=30)

plt.tight_layout()

plt.savefig(
    f"{CHARTS_FOLDER}/03_city_distribution.png",
    dpi=300
)

plt.show()
plt.close()


# ============================================================
# 7. STUDY HOURS DISTRIBUTION
# ============================================================

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="Study_Hours",
    bins=15,
    kde=True
)

plt.title("Distribution of Study Hours")
plt.xlabel("Study Hours")
plt.ylabel("Number of Students")

plt.tight_layout()

plt.savefig(
    f"{CHARTS_FOLDER}/04_study_hours.png",
    dpi=300
)

plt.show()
plt.close()


# ============================================================
# 8. ATTENDANCE DISTRIBUTION
# ============================================================

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="Attendance",
    bins=15,
    kde=True
)

plt.title("Distribution of Attendance")
plt.xlabel("Attendance (%)")
plt.ylabel("Number of Students")

plt.tight_layout()

plt.savefig(
    f"{CHARTS_FOLDER}/05_attendance.png",
    dpi=300
)

plt.show()
plt.close()


# ============================================================
# 9. FINAL SCORE DISTRIBUTION
# ============================================================

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="Final_Score",
    bins=15,
    kde=True
)

plt.title("Distribution of Final Scores")
plt.xlabel("Final Score")
plt.ylabel("Number of Students")

plt.tight_layout()

plt.savefig(
    f"{CHARTS_FOLDER}/06_final_score.png",
    dpi=300
)

plt.show()
plt.close()


# ============================================================
# 10. STUDY HOURS VS FINAL SCORE
# ============================================================

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=df,
    x="Study_Hours",
    y="Final_Score"
)

sns.regplot(
    data=df,
    x="Study_Hours",
    y="Final_Score",
    scatter=False
)

plt.title("Study Hours vs Final Score")
plt.xlabel("Study Hours")
plt.ylabel("Final Score")

plt.tight_layout()

plt.savefig(
    f"{CHARTS_FOLDER}/07_study_vs_score.png",
    dpi=300
)

plt.show()
plt.close()


# ============================================================
# 11. ATTENDANCE VS FINAL SCORE
# ============================================================

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=df,
    x="Attendance",
    y="Final_Score"
)

sns.regplot(
    data=df,
    x="Attendance",
    y="Final_Score",
    scatter=False
)

plt.title("Attendance vs Final Score")
plt.xlabel("Attendance (%)")
plt.ylabel("Final Score")

plt.tight_layout()

plt.savefig(
    f"{CHARTS_FOLDER}/08_attendance_vs_score.png",
    dpi=300
)

plt.show()
plt.close()


# ============================================================
# 12. COURSE VS FINAL SCORE
# ============================================================

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=df,
    x="Course",
    y="Final_Score"
)

plt.title("Final Score Distribution by Course")
plt.xlabel("Course")
plt.ylabel("Final Score")

plt.tight_layout()

plt.savefig(
    f"{CHARTS_FOLDER}/09_course_score.png",
    dpi=300
)

plt.show()
plt.close()


# ============================================================
# 13. CORRELATION HEATMAP
# ============================================================

numerical_columns = df.select_dtypes(
    include=np.number
).columns

correlation = df[numerical_columns].corr()

plt.figure(figsize=(11, 8))

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    linewidths=0.5
)

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.savefig(
    f"{CHARTS_FOLDER}/10_correlation_heatmap.png",
    dpi=300
)

plt.show()
plt.close()


# ============================================================
# 14. AVERAGE FINAL SCORE BY COURSE
# ============================================================

course_scores = (
    df.groupby("Course")["Final_Score"]
    .mean()
    .sort_values(ascending=False)
)

plt.figure(figsize=(9, 5))

course_scores.plot(
    kind="bar"
)

plt.title("Average Final Score by Course")
plt.xlabel("Course")
plt.ylabel("Average Final Score")

plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig(
    f"{CHARTS_FOLDER}/11_average_score_course.png",
    dpi=300
)

plt.show()
plt.close()


# ============================================================
# 15. AVERAGE FINAL SCORE BY CITY
# ============================================================

city_scores = (
    df.groupby("City")["Final_Score"]
    .mean()
    .sort_values(ascending=False)
)

plt.figure(figsize=(9, 5))

city_scores.plot(
    kind="bar"
)

plt.title("Average Final Score by City")
plt.xlabel("City")
plt.ylabel("Average Final Score")

plt.xticks(rotation=30)

plt.tight_layout()

plt.savefig(
    f"{CHARTS_FOLDER}/12_average_score_city.png",
    dpi=300
)

plt.show()
plt.close()


# ============================================================
# 16. STUDY HOURS BY GENDER
# ============================================================

plt.figure(figsize=(9, 6))

sns.boxplot(
    data=df,
    x="Gender",
    y="Study_Hours"
)

plt.title("Study Hours by Gender")
plt.xlabel("Gender")
plt.ylabel("Study Hours")

plt.tight_layout()

plt.savefig(
    f"{CHARTS_FOLDER}/13_study_hours_gender.png",
    dpi=300
)

plt.show()
plt.close()


# ============================================================
# 17. ATTENDANCE BY COURSE
# ============================================================

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=df,
    x="Course",
    y="Attendance"
)

plt.title("Attendance Distribution by Course")
plt.xlabel("Course")
plt.ylabel("Attendance (%)")

plt.tight_layout()

plt.savefig(
    f"{CHARTS_FOLDER}/14_attendance_course.png",
    dpi=300
)

plt.show()
plt.close()


# ============================================================
# 18. FINAL SCORE BY GENDER
# ============================================================

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Gender",
    y="Final_Score"
)

plt.title("Final Score by Gender")
plt.xlabel("Gender")
plt.ylabel("Final Score")

plt.tight_layout()

plt.savefig(
    f"{CHARTS_FOLDER}/15_final_score_gender.png",
    dpi=300
)

plt.show()
plt.close()


# ============================================================
# 19. PRINT KEY INSIGHTS
# ============================================================

print("\n" + "=" * 60)
print("KEY VISUALIZATION INSIGHTS")
print("=" * 60)

print("\nAverage Final Score by Course:")
print(course_scores)

print("\nAverage Final Score by City:")
print(city_scores)

print("\nCorrelation with Final Score:")

print(
    correlation["Final_Score"]
    .sort_values(ascending=False)
)

print("\nAll visualizations have been saved to:")
print(CHARTS_FOLDER)

print("\nTASK 3 COMPLETED SUCCESSFULLY!")