# Run KNN Classification Pipeline on Bank Marketing Dataset
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score, 
    roc_curve, 
    auc
)

import warnings
warnings.filterwarnings('ignore')

# Set aesthetic style
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12

print("=== 1. Memuat Dataset ===")
df = pd.read_csv('archive/bank.csv')
print(f"Shape: {df.shape}")
print(df.head(2))

print("\n=== 2. Preprocessing & Outlier Handling ===")
df_clean = df.copy()

# Outlier Capping via IQR
outlier_cols = ['balance', 'duration', 'campaign', 'pdays', 'previous']
for col in outlier_cols:
    Q1 = df_clean[col].quantile(0.25)
    Q3 = df_clean[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df_clean[col] = np.where(df_clean[col] < lower_bound, lower_bound, df_clean[col])
    df_clean[col] = np.where(df_clean[col] > upper_bound, upper_bound, df_clean[col])

# Encoding target
df_clean['deposit'] = df_clean['deposit'].map({'yes': 1, 'no': 0})

# Encode binary categorical features
binary_cols = ['default', 'housing', 'loan']
le = LabelEncoder()
for col in binary_cols:
    df_clean[col] = le.fit_transform(df_clean[col])

# One-Hot Encoding multi-class
nominal_cols = ['job', 'marital', 'education', 'contact', 'month', 'poutcome']
df_preprocessed = pd.get_dummies(df_clean, columns=nominal_cols, drop_first=True)

# Convert boolean to int
bool_cols = df_preprocessed.select_dtypes(include=['bool']).columns
df_preprocessed[bool_cols] = df_preprocessed[bool_cols].astype(int)

# Split features & target
X = df_preprocessed.drop('deposit', axis=1)
y = df_preprocessed['deposit']

# Train-Test Split (80:20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Standard Scaling
scaler = StandardScaler()
numerical_features = ['age', 'balance', 'day', 'duration', 'campaign', 'pdays', 'previous']
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[numerical_features] = scaler.fit_transform(X_train[numerical_features])
X_test_scaled[numerical_features] = scaler.transform(X_test[numerical_features])

print(f"X_train shape: {X_train_scaled.shape}")
print(f"X_test shape: {X_test_scaled.shape}")

print("\n=== 3. Pemodelan KNN ===")
# Baseline KNN (K=5)
knn_baseline = KNeighborsClassifier(n_neighbors=5)
knn_baseline.fit(X_train_scaled, y_train)
y_test_pred_base = knn_baseline.predict(X_test_scaled)
print(f"Baseline Test Accuracy: {accuracy_score(y_test, y_test_pred_base) * 100:.2f}%")

# GridSearchCV for Tuning
param_grid = {
    'n_neighbors': [3, 5, 7, 9, 11, 13, 15, 17, 19, 21],
    'weights': ['uniform', 'distance'],
    'metric': ['euclidean', 'manhattan']
}
grid_search = GridSearchCV(
    estimator=KNeighborsClassifier(),
    param_grid=param_grid,
    cv=5,
    scoring='accuracy',
    verbose=1,
    n_jobs=-1
)
grid_search.fit(X_train_scaled, y_train)
best_knn = grid_search.best_estimator_
print(f"Best Params: {grid_search.best_params_}")
print(f"Best CV Accuracy: {grid_search.best_score_ * 100:.2f}%")

print("\n=== 4. Evaluasi Akhir ===")
y_pred_best = best_knn.predict(X_test_scaled)
y_pred_proba_best = best_knn.predict_proba(X_test_scaled)[:, 1]

acc = accuracy_score(y_test, y_pred_best)
prec = precision_score(y_test, y_pred_best)
rec = recall_score(y_test, y_pred_best)
f1 = f1_score(y_test, y_pred_best)

print(f"Test Accuracy: {acc * 100:.2f}%")
print(f"Precision: {prec * 100:.2f}%")
print(f"Recall: {rec * 100:.2f}%")
print(f"F1-Score: {f1 * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_best))

# Create output dir if not exist
os.makedirs('plots', exist_ok=True)

# Save confusion matrix plot
cm = confusion_matrix(y_test, y_pred_best)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['No Deposit', 'Deposit'], 
            yticklabels=['No Deposit', 'Deposit'])
plt.title('Confusion Matrix - KNN Terbaik')
plt.xlabel('Prediksi')
plt.ylabel('Sebenarnya')
plt.tight_layout()
plt.savefig('plots/confusion_matrix.png')
plt.close()

# Save ROC Curve plot
fpr, tpr, _ = roc_curve(y_test, y_pred_proba_best)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('FPR')
plt.ylabel('TPR')
plt.title('ROC Curve')
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
plt.savefig('plots/roc_curve.png')
plt.close()

print("Confusion Matrix plot saved to plots/confusion_matrix.png")
print("ROC Curve plot saved to plots/roc_curve.png")

# Save model pickle files
joblib.dump(best_knn, 'knn_bank_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(list(X.columns), 'feature_columns.pkl')
print("\nPickle files saved successfully:")
print("- knn_bank_model.pkl")
print("- scaler.pkl")
print("- feature_columns.pkl")
