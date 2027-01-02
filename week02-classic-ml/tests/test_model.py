
import joblib
import pandas as pd


def test_dataset_exists_and_loads():
    df = pd.read_csv("data/hr_employee_attrition.csv")

    assert not df.empty
    assert "Attrition" in df.columns


def test_dataset_has_no_missing_values():
    df = pd.read_csv("data/hr_employee_attrition.csv")

    assert df.isnull().sum().sum() == 0


def test_saved_model_exists_and_loads():
    bundle = joblib.load("models/best_model.joblib")

    assert "model" in bundle
    assert "preprocessor" in bundle
    assert "feature_columns" in bundle


def test_model_can_make_prediction():
    bundle = joblib.load("models/best_model.joblib")

    df = pd.read_csv("data/hr_employee_attrition.csv")
    X = df.drop(columns=["Attrition", "EmployeeNumber"])

    sample = X.iloc[[0]]
    processed_sample = bundle["preprocessor"].transform(sample)

    prediction = bundle["model"].predict(processed_sample)

    assert len(prediction) == 1
    assert prediction[0] in [0, 1]


def test_model_can_predict_probability():
    bundle = joblib.load("models/best_model.joblib")

    df = pd.read_csv("data/hr_employee_attrition.csv")
    X = df.drop(columns=["Attrition", "EmployeeNumber"])

    sample = X.iloc[[0]]
    processed_sample = bundle["preprocessor"].transform(sample)

    probability = bundle["model"].predict_proba(processed_sample)

    assert probability.shape == (1, 2)
    assert 0 <= probability[0][1] <= 1

