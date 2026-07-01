"""
TASK 1: Iris Flower Classification
------------------------------------
Goal: Use measurements of Iris flowers (setosa, versicolor, virginica) to
train a machine learning model that classifies the species, evaluate its
accuracy, and understand basic classification concepts.

Library used: scikit-learn (comes with the Iris dataset built in, so no
external download is required).
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
)

sns.set_theme(style="whitegrid")
OUT = "/home/claude/task1"

# -------------------------------------------------------------------
# 1. LOAD THE DATA
# -------------------------------------------------------------------
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["species"] = pd.Categorical.from_codes(iris.target, iris.target_names)

print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(df.head(), "\n")
print(df.describe(), "\n")
print("Class balance:")
print(df["species"].value_counts(), "\n")

# -------------------------------------------------------------------
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# -------------------------------------------------------------------
pair = sns.pairplot(df, hue="species", diag_kind="hist", palette="viridis")
pair.fig.suptitle("Iris Feature Relationships by Species", y=1.02)
pair.savefig(f"{OUT}/01_pairplot.png", dpi=130, bbox_inches="tight")
plt.close("all")

plt.figure(figsize=(6, 5))
sns.heatmap(df.drop(columns="species").corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(f"{OUT}/02_correlation_heatmap.png", dpi=130)
plt.close("all")

fig, axes = plt.subplots(1, 4, figsize=(18, 4))
for ax, col in zip(axes, iris.feature_names):
    sns.boxplot(data=df, x="species", y=col, ax=ax, palette="viridis")
    ax.set_title(col)
plt.suptitle("Feature Distributions by Species")
plt.tight_layout()
plt.savefig(f"{OUT}/03_boxplots.png", dpi=130)
plt.close("all")

# -------------------------------------------------------------------
# 3. TRAIN / TEST SPLIT
# -------------------------------------------------------------------
X = df[iris.feature_names]
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("=" * 60)
print(f"Train size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")
print("=" * 60, "\n")

# -------------------------------------------------------------------
# 4. TRAIN & COMPARE SEVERAL CLASSIFICATION MODELS
# -------------------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=200),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "SVM (RBF kernel)": SVC(kernel="rbf", probability=True),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
}

results = []
best_model_name, best_model, best_acc = None, None, -1

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, preds)
    cv_scores = cross_val_score(model, scaler.transform(X), y, cv=5)
    results.append({
        "Model": name,
        "Test Accuracy": round(acc, 4),
        "5-Fold CV Mean Accuracy": round(cv_scores.mean(), 4),
        "5-Fold CV Std": round(cv_scores.std(), 4),
    })
    if acc > best_acc:
        best_acc, best_model_name, best_model = acc, name, model

results_df = pd.DataFrame(results).sort_values("Test Accuracy", ascending=False)
print("=" * 60)
print("MODEL COMPARISON")
print("=" * 60)
print(results_df.to_string(index=False), "\n")

results_df.to_csv(f"{OUT}/model_comparison.csv", index=False)

plt.figure(figsize=(7, 4.5))
sns.barplot(data=results_df, x="Test Accuracy", y="Model", palette="viridis")
plt.xlim(0.8, 1.02)
plt.title("Test Accuracy by Model")
plt.tight_layout()
plt.savefig(f"{OUT}/04_model_comparison.png", dpi=130)
plt.close("all")

# -------------------------------------------------------------------
# 5. DETAILED EVALUATION OF THE BEST MODEL
# -------------------------------------------------------------------
print("=" * 60)
print(f"BEST MODEL: {best_model_name}  (Test Accuracy = {best_acc:.4f})")
print("=" * 60)

best_preds = best_model.predict(X_test_scaled)
print("\nClassification Report:\n")
print(classification_report(y_test, best_preds, target_names=iris.target_names))

cm = confusion_matrix(y_test, best_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=iris.target_names)
fig, ax = plt.subplots(figsize=(5.5, 5))
disp.plot(ax=ax, cmap="Blues", colorbar=False)
plt.title(f"Confusion Matrix — {best_model_name}")
plt.tight_layout()
plt.savefig(f"{OUT}/05_confusion_matrix.png", dpi=130)
plt.close("all")

# Feature importance (Random Forest specifically, since it's interpretable)
rf = models["Random Forest"]
importances = pd.Series(rf.feature_importances_, index=iris.feature_names).sort_values()
plt.figure(figsize=(6, 4))
importances.plot(kind="barh", color="teal")
plt.title("Feature Importance (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(f"{OUT}/06_feature_importance.png", dpi=130)
plt.close("all")

print("\nFeature importances (Random Forest):")
print(importances.sort_values(ascending=False))

print("\nAll figures + model_comparison.csv saved to:", OUT)
