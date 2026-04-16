print("PROJECT STARTED")

import matplotlib
matplotlib.use('Agg')

import warnings
warnings.filterwarnings("ignore")

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

try:
    from xgboost import XGBClassifier
    xgb_available = True
except:
    xgb_available = False

# Create folders if not present
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# Load dataset
df = pd.read_csv("data/Telco-Customer-Churn.csv")

print("First 5 rows:")
print(df.head())

print("\nDataset shape:", df.shape)

# Drop customerID if present
if "customerID" in df.columns:
    df.drop("customerID", axis=1, inplace=True)

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Fill missing values in TotalCharges
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

# Convert target
df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})

# Replace service labels
service_cols = [
    "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"
]

for col in service_cols:
    if col in df.columns:
        df[col] = df[col].replace({
            "No internet service": "No",
            "No phone service": "No"
        })

# Feature engineering
df["TenureGroup"] = pd.cut(
    df["tenure"],
    bins=[0, 12, 24, 48, 72],
    labels=["0-12", "13-24", "25-48", "49-72"],
    include_lowest=True
)

df["ChargeRatio"] = df["TotalCharges"] / (df["tenure"] + 1)

def count_services(row):
    count = 0
    for col in service_cols:
        if col in row.index and row[col] == "Yes":
            count += 1
    return count

df["TotalServices"] = df.apply(count_services, axis=1)

# EDA plots
plt.figure(figsize=(6, 4))
sns.countplot(x="Churn", data=df)
plt.title("Churn Distribution")
plt.savefig("outputs/churn_distribution.png")
plt.close()

plt.figure(figsize=(8, 4))
sns.boxplot(x="Churn", y="MonthlyCharges", data=df)
plt.title("Monthly Charges vs Churn")
plt.savefig("outputs/monthlycharges_vs_churn.png")
plt.close()

plt.figure(figsize=(8, 4))
sns.boxplot(x="Churn", y="tenure", data=df)
plt.title("Tenure vs Churn")
plt.savefig("outputs/tenure_vs_churn.png")
plt.close()

# Split features and target
X = df.drop("Churn", axis=1)
y = df["Churn"]

categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

print("\nCategorical columns:", categorical_cols)
print("\nNumerical columns:", numerical_cols)

# Preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numerical_cols),
    ("cat", categorical_transformer, categorical_cols)
])

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "SVM": SVC(probability=True, random_state=42)
}

if xgb_available:
    models["XGBoost"] = XGBClassifier(eval_metric="logloss", random_state=42)

results = []
trained_pipelines = {}

# Train and evaluate
for name, model in models.items():
    print(f"\nTraining {name} ...")

    pipe = ImbPipeline(steps=[
        ("preprocessor", preprocessor),
        ("smote", SMOTE(random_state=42)),
        ("classifier", model)
    ])

    pipe.fit(X_train, y_train)
    trained_pipelines[name] = pipe

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    cv_auc = cross_val_score(pipe, X_train, y_train, cv=3, scoring="roc_auc").mean()

    results.append([name, acc, prec, rec, f1, auc, cv_auc])

    print(classification_report(y_test, y_pred))

# Save comparison
results_df = pd.DataFrame(
    results,
    columns=["Model", "Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC", "CV ROC-AUC"]
)

results_df = results_df.sort_values(by="ROC-AUC", ascending=False)

print("\nModel Comparison:")
print(results_df)

results_df.to_csv("outputs/model_comparison.csv", index=False)

plt.figure(figsize=(10, 5))
sns.barplot(x="ROC-AUC", y="Model", data=results_df)
plt.title("Model Comparison by ROC-AUC")
plt.savefig("outputs/model_comparison.png")
plt.close()

# Tune Random Forest
print("\nTuning Random Forest...")

rf_pipe = ImbPipeline(steps=[
    ("preprocessor", preprocessor),
    ("smote", SMOTE(random_state=42)),
    ("classifier", RandomForestClassifier(random_state=42))
])

param_grid = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [5, 10, None],
    "classifier__min_samples_split": [2, 5]
}

grid = GridSearchCV(
    rf_pipe,
    param_grid,
    cv=3,
    scoring="roc_auc",
    n_jobs=-1
)

grid.fit(X_train, y_train)
best_rf = grid.best_estimator_

print("Best RF Parameters:", grid.best_params_)

y_pred_best = best_rf.predict(X_test)
y_prob_best = best_rf.predict_proba(X_test)[:, 1]

print("\nFinal Tuned Random Forest Report:")
print(classification_report(y_test, y_pred_best))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred_best)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix - Tuned Random Forest")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("outputs/confusion_matrix.png")
plt.close()

# ROC curve
fpr, tpr, _ = roc_curve(y_test, y_prob_best)
plt.figure(figsize=(6, 4))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_test, y_prob_best):.3f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Tuned Random Forest")
plt.legend()
plt.savefig("outputs/roc_curve.png")
plt.close()

# Save model
joblib.dump(best_rf, "models/churn_model.pkl")

print("\nModel saved successfully: models/churn_model.pkl")

# Save sample predictions
def risk_level(prob):
    if prob < 0.35:
        return "Low"
    elif prob < 0.70:
        return "Medium"
    else:
        return "High"

sample_probs = y_prob_best[:10]
sample_risks = [risk_level(p) for p in sample_probs]

sample_output = pd.DataFrame({
    "Actual": y_test.iloc[:10].values,
    "Predicted Probability": sample_probs,
    "Risk Level": sample_risks
})

sample_output.to_csv("outputs/sample_predictions.csv", index=False)
print("Sample predictions saved: outputs/sample_predictions.csv")