import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("student-mat.csv")

print("=== Dataset Shape ===")
print(df.shape)
print("\n=== First 5 Rows ===")
print(df.head())
print("\n=== Missing Values ===")
print(df.isnull().sum())
print("\n=== Basic Statistics ===")
print(df.describe())

# Pass/Fail based on G3
df['result'] = df['G3'].apply(lambda x: 'Pass' if x >= 10 else 'Fail')

print("\n=== Pass/Fail Distribution ===")
print(df['result'].value_counts())

# 1. Final Grade Distribution
plt.figure(figsize=(8,5))
sns.histplot(df['G3'], bins=20, kde=True, color='steelblue')
plt.title('Final Grade (G3) Distribution')
plt.xlabel('Grade'); plt.ylabel('Count')
plt.tight_layout(); plt.savefig('grade_distribution.png'); plt.show()

# 2. Pass vs Fail
plt.figure(figsize=(6,4))
sns.countplot(x='result', data=df, hue='result', palette='Set2', legend=False)
plt.title('Pass vs Fail Count')
plt.tight_layout(); plt.savefig('pass_fail.png'); plt.show()

# 3. Attendance (absences) vs Grade
plt.figure(figsize=(8,5))
sns.scatterplot(x='absences', y='G3', hue='result', data=df, palette='Set1')
plt.title('Attendance (Absences) vs Final Grade')
plt.tight_layout(); plt.savefig('attendance_vs_grade.png'); plt.show()

# 4. Study Time vs Grade
plt.figure(figsize=(8,5))
sns.boxplot(x='studytime', y='G3', data=df, hue='studytime', palette='coolwarm', legend=False)
plt.title('Study Habits vs Final Grade')
plt.xlabel('Study Time (1=low to 4=high)')
plt.tight_layout(); plt.savefig('studytime_vs_grade.png'); plt.show()

# 5. Previous Marks vs Final Grade
plt.figure(figsize=(8,5))
sns.scatterplot(x='G1', y='G3', data=df, hue='result', palette='Set2')
plt.title('Previous Marks (G1) vs Final Grade')
plt.tight_layout(); plt.savefig('previous_marks_vs_grade.png'); plt.show()

# 6. Correlation Heatmap
plt.figure(figsize=(12,8))
numeric_df = df.select_dtypes(include=[np.number])
sns.heatmap(numeric_df.corr(), annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.tight_layout(); plt.savefig('correlation_heatmap.png'); plt.show()

print("\n✅ EDA Complete! All charts saved.")
