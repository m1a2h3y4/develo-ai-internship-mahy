
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Load dataset and saved model
df = pd.read_csv("data/hr_employee_attrition.csv")
bundle = joblib.load("models/best_model.joblib")

preprocessor = bundle["preprocessor"]
model = bundle["model"]


# 2. Separate features and target
X = df.drop(columns=["Attrition", "EmployeeNumber"])
y = df["Attrition"].map({"No": 0, "Yes": 1})


# 3. Recreate the original train/validation/test split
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


# 4. Transform test data using saved preprocessor
X_test_processed = preprocessor.transform(X_test)


# 5. Make predictions
predictions = model.predict(X_test_processed)
probabilities = model.predict_proba(X_test_processed)[:, 1]


# 6. Create results table
results = X_test.copy()

results["Actual"] = y_test.map({
    0: "Stayed",
    1: "Left",
})

results["Predicted"] = pd.Series(
    predictions,
    index=X_test.index,
).map({
    0: "Stayed",
    1: "Left",
})

results["Probability_of_Leaving"] = probabilities


# 7. Select incorrect predictions
errors = results[
    results["Actual"] != results["Predicted"]
].copy()


# 8. Display five incorrect predictions
columns_to_show = [
    "Age",
    "MonthlyIncome",
    "JobSatisfaction",
    "OverTime",
    "YearsAtCompany",
    "Actual",
    "Predicted",
    "Probability_of_Leaving",
]

print("Total incorrect predictions:", len(errors))
print("\nFive incorrect predictions:\n")

five_errors = errors[columns_to_show].head(5)

print(five_errors.to_string())


# 9. Save error analysis
five_errors.to_csv(
    "outputs/error_analysis.csv",
    index=False,
)

print("\nError analysis saved successfully!")
print("File: outputs/error_analysis.csv")
