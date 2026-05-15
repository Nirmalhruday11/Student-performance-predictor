import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

# Load dataset
df = pd.read_csv("student-mat.csv")

# Target variable - based on final grade G3
df['result'] = df['G3'].apply(lambda x: 1 if x >= 10 else 0)

# Keep G1 and G2 as features (previous performance/marks)
# Only drop G3 to avoid leakage
df = df.drop(columns=['G3'])

# Encode categorical columns
le = LabelEncoder()
for col in df.select_dtypes(include='object').columns:
    df[col] = le.fit_transform(df[col])

# Features and target
X = df.drop('result', axis=1)
y = df['result']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

print(f"Training samples: {X_train.shape[0]}")
print(f"Testing samples:  {X_test.shape[0]}")

# Model Comparison
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree":       DecisionTreeClassifier(random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost":             XGBClassifier(eval_metric='logloss', random_state=42)
}

results = {}
print("\n=== Model Accuracies ===")
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    results[name] = acc
    print(f"{name}: {acc*100:.2f}%")

# Best model
best_name = max(results, key=results.get)
best_model = models[best_name]
print(f"\n🏆 Best Model: {best_name} ({results[best_name]*100:.2f}%)")

# Detailed Report
best_preds = best_model.predict(X_test)
print(f"\n=== Classification Report ({best_name}) ===")
print(classification_report(y_test, best_preds, target_names=["Fail", "Pass"]))

# Confusion Matrix
cm = confusion_matrix(y_test, best_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Fail", "Pass"])
disp.plot(cmap='Blues')
plt.title(f'Confusion Matrix - {best_name}')
plt.tight_layout(); plt.savefig('confusion_matrix.png'); plt.show()

# Accuracy Comparison
plt.figure(figsize=(8,5))
plt.bar(results.keys(), [v*100 for v in results.values()], color='steelblue')
plt.title('Model Accuracy Comparison')
plt.ylabel('Accuracy (%)'); plt.ylim(50, 100)
plt.xticks(rotation=15)
plt.tight_layout(); plt.savefig('model_comparison.png'); plt.show()

# Feature Importance
rf = models["Random Forest"]
importances = pd.Series(rf.feature_importances_, index=X.columns)
importances.nlargest(10).plot(kind='barh', color='teal')
plt.title('Top 10 Feature Importances')
plt.tight_layout(); plt.savefig('feature_importance.png'); plt.show()

# Save model and feature names
with open('best_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)
with open('feature_names.pkl', 'wb') as f:
    pickle.dump(list(X.columns), f)

print("\n✅ Model saved as best_model.pkl")
print("✅ Feature names saved as feature_names.pkl")
