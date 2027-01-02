
import joblib
import pandas as pd

# 1. Load the saved model
bundle = joblib.load("models/best_model.joblib")

preprocessor = bundle["preprocessor"]
model = bundle["model"]
feature_columns = bundle["feature_columns"]


# 2. Enter information about a new employee
new_employee = {
    "Age": 30,
    "BusinessTravel": "Travel_Rarely",
    "DailyRate": 800,
    "Department": "Research & Development",
    "DistanceFromHome": 10,
    "Education": 3,
    "EducationField": "Life Sciences",
    "EnvironmentSatisfaction": 3,
    "Gender": "Male",
    "HourlyRate": 60,
    "JobInvolvement": 3,
    "JobLevel": 2,
    "JobRole": "Research Scientist",
    "JobSatisfaction": 3,
    "MaritalStatus": "Married",
    "MonthlyIncome": 5000,
    "MonthlyRate": 15000,
    "NumCompaniesWorked": 2,
    "OverTime": "No",
    "PercentSalaryHike": 15,
    "PerformanceRating": 3,
    "RelationshipSatisfaction": 3,
    "StockOptionLevel": 1,
    "TotalWorkingYears": 8,
    "TrainingTimesLastYear": 3,
    "WorkLifeBalance": 3,
    "YearsAtCompany": 5,
    "YearsInCurrentRole": 3,
    "YearsSinceLastPromotion": 1,
    "YearsWithCurrManager": 3,
    "StandardHours": 80,
    "EmployeeCount": 1,
    "Over18": "Y",
}


# 3. Convert employee information into a DataFrame
new_employee_df = pd.DataFrame(
    [new_employee],
    columns=feature_columns,
)


# 4. Apply the saved preprocessing
processed_employee = preprocessor.transform(new_employee_df)


# 5. Make prediction
prediction = model.predict(processed_employee)[0]

probability = model.predict_proba(processed_employee)[0][1]


# 6. Display prediction
print("\nEmployee Attrition Prediction")
print("-----------------------------")

if prediction == 1:
    print("Prediction: Employee is likely to LEAVE.")
else:
    print("Prediction: Employee is likely to STAY.")

print(f"Probability of leaving: {probability:.2%}")
print(f"Probability of staying: {1 - probability:.2%}")

