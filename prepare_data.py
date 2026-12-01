from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


CSV_PATH = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def load_data_splits(csv_path=CSV_PATH):
    """Return the train, validation and test sets before imputation and encoding."""
    data = pd.read_csv(csv_path)
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    X = data.drop(columns=["customerID", "Churn"])
    y = data["Churn"].map({"No": 0, "Yes": 1})

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.20, stratify=y_train_val, random_state=42
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
