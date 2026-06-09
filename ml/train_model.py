import pandas as pd
import numpy as np
import joblib
import os
from sklearn.ensemble import IsolationForest, RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler, LabelEncoder

def train_models():
    df = pd.read_csv("ml/data/sensor_data.csv")

    features = ["air_temp", "process_temp", "rotational_speed", "torque", "tool_wear"]
    X = df[features]
    y_binary = df["machine_failure"]
    y_type   = df["failure_type"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # --- Model 1: Isolation Forest (unsupervised anomaly detection) ---
    print("Training Isolation Forest...")
    iso_forest = IsolationForest(contamination=0.034, random_state=42)
    iso_forest.fit(X_scaled)

    # --- Model 2: Random Forest (binary failure prediction) ---
    print("Training Random Forest for failure prediction...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_binary, test_size=0.2, random_state=42, stratify=y_binary
    )
    rf_model = RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=42
    )
    rf_model.fit(X_train, y_train)
    print("\nBinary Failure Prediction Report:")
    print(classification_report(y_test, rf_model.predict(X_test)))

    # --- Model 3: Gradient Boosting (failure type classification) ---
    print("Training Gradient Boosting for failure type...")
    le = LabelEncoder()
    y_encoded = le.fit_transform(y_type)
    X_train2, X_test2, y_train2, y_test2 = train_test_split(
        X_scaled, y_encoded, test_size=0.2, random_state=42
    )
    gb_model = GradientBoostingClassifier(n_estimators=100, random_state=42)
    gb_model.fit(X_train2, y_train2)
    print("\nFailure Type Classification Report:")
    print(classification_report(y_test2, gb_model.predict(X_test2),
                                target_names=le.classes_))

    # Save everything
    os.makedirs("ml/models", exist_ok=True)
    joblib.dump(iso_forest, "ml/models/isolation_forest.pkl")
    joblib.dump(rf_model,   "ml/models/random_forest.pkl")
    joblib.dump(gb_model,   "ml/models/gradient_boosting.pkl")
    joblib.dump(scaler,     "ml/models/scaler.pkl")
    joblib.dump(le,         "ml/models/label_encoder.pkl")
    print("\nAll models saved!")

if __name__ == "__main__":
    train_models()