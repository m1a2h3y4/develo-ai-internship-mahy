
import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Load dataset
df = pd.read_csv("data/hr_employee_attrition.csv")

print("Dataset shape:", df.shape)
print("Missing values:", df.isnull().sum().sum())

# 2. Separate features and target
X = df.drop(columns=["Attrition", "EmployeeNumber"])
y = df["Attrition"].map({"No": 0, "Yes": 1})

# 3. Split data into training, validation, and test sets
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y,
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp,
)

print("\nDataset split:")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)

# 4. Identify numerical and categorical columns
numerical_columns = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_columns = X_train.select_dtypes(
    include=["object"]
).columns.tolist()

# 5. Create preprocessing steps
numerical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_pipeline, numerical_columns),
        ("cat", categorical_pipeline, categorical_columns),
    ]
)

# Fit preprocessing only on training data
X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

print("\nProcessed data shapes:")
print("Training:", X_train_processed.shape)
print("Validation:", X_val_processed.shape)
print("Test:", X_test_processed.shape)


# 6. Evaluation function
def evaluate_model(name, model, X_data, y_data):
    predictions = model.predict(X_data)

    accuracy = accuracy_score(y_data, predictions)
    precision = precision_score(
        y_data, predictions, zero_division=0
    )
    recall = recall_score(
        y_data, predictions, zero_division=0
    )
    f1 = f1_score(
        y_data, predictions, zero_division=0
    )

    print(f"\n{name} Results")
    print(f"Accuracy: {accuracy:.4f} ({accuracy:.2%})")
    print(f"Precision: {precision:.4f} ({precision:.2%})")
    print(f"Recall: {recall:.4f} ({recall:.2%})")
    print(f"F1-score: {f1:.4f} ({f1:.2%})")

    return f1


# 7. Train baseline model
baseline_model = DummyClassifier(strategy="most_frequent")
baseline_model.fit(X_train_processed, y_train)

baseline_f1 = evaluate_model(
    "Baseline Model",
    baseline_model,
    X_val_processed,
    y_val,
)

# 8. Train Logistic Regression
logistic_model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42,
)

logistic_model.fit(X_train_processed, y_train)

logistic_f1 = evaluate_model(
    "Logistic Regression",
    logistic_model,
    X_val_processed,
    y_val,
)

# 9. Train Gradient Boosting
gradient_model = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42,
)

gradient_model.fit(X_train_processed, y_train)

gradient_f1 = evaluate_model(
    "Gradient Boosting",
    gradient_model,
    X_val_processed,
    y_val,
)

# 10. Select the best model using validation F1-score
models = {
    "Baseline": (baseline_model, baseline_f1),
    "Logistic Regression": (logistic_model, logistic_f1),
    "Gradient Boosting": (gradient_model, gradient_f1),
}

best_model_name = max(
    models,
    key=lambda name: models[name][1],
)

best_model = models[best_model_name][0]

print(f"\nBest model selected: {best_model_name}")

# 11. Validation confusion matrix
val_predictions = best_model.predict(X_val_processed)
val_cm = confusion_matrix(y_val, val_predictions)

os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)

plt.figure(figsize=(6, 5))
sns.heatmap(
    val_cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Stayed", "Left"],
    yticklabels=["Stayed", "Left"],
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Validation Confusion Matrix")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix_validation.png")
plt.close()

print("\nValidation Confusion Matrix:")
print(val_cm)

# 12. Evaluate selected model on the test set
print(f"\n{best_model_name} - Final Test Results")

test_predictions = best_model.predict(X_test_processed)

accuracy = accuracy_score(y_test, test_predictions)
precision = precision_score(
    y_test, test_predictions, zero_division=0
)
recall = recall_score(
    y_test, test_predictions, zero_division=0
)
f1 = f1_score(
    y_test, test_predictions, zero_division=0
)

print(f"Accuracy: {accuracy:.4f} ({accuracy:.2%})")
print(f"Precision: {precision:.4f} ({precision:.2%})")
print(f"Recall: {recall:.4f} ({recall:.2%})")
print(f"F1-score: {f1:.4f} ({f1:.2%})")

test_cm = confusion_matrix(y_test, test_predictions)

plt.figure(figsize=(6, 5))
sns.heatmap(
    test_cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Stayed", "Left"],
    yticklabels=["Stayed", "Left"],
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Test Confusion Matrix")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix_test.png")
plt.close()

print("\nFinal Test Confusion Matrix:")
print(test_cm)

# 13. Save the selected model and preprocessing information
bundle = {
    "preprocessor": preprocessor,
    "model": best_model,
    "feature_columns": X.columns.tolist(),
}

joblib.dump(bundle, "models/best_model.joblib")

print("\nBest model saved successfully!")
print("File: models/best_model.joblib")

print("\nModel training and evaluation completed!")
