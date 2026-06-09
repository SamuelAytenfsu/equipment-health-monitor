import pandas as pd
import os
from ucimlrepo import fetch_ucirepo

def load_and_prepare_data():
    print("Downloading AI4I 2020 Predictive Maintenance Dataset from UCI...")

    # Fetch directly from UCI — no Kaggle account needed, totally free
    dataset = fetch_ucirepo(id=601)

    X = dataset.data.features   # sensor readings
    y = dataset.data.targets    # failure labels

    df = pd.concat([X, y], axis=1)

    # Clean up column names
    df.columns = [
        "type", "air_temp", "process_temp",
        "rotational_speed", "torque", "tool_wear",
        "machine_failure", "TWF", "HDF", "PWF", "OSF", "RNF"
    ]

    # Add a timestamp column for time-series feel
    df["timestamp"] = pd.date_range(
        start="2024-01-01", periods=len(df), freq="1min"
    )

    # Failure type label (human readable)
    def get_failure_type(row):
        if row["TWF"]: return "Tool Wear Failure"
        if row["HDF"]: return "Heat Dissipation Failure"
        if row["PWF"]: return "Power Failure"
        if row["OSF"]: return "Overstrain Failure"
        if row["RNF"]: return "Random Failure"
        return "Normal"

    df["failure_type"] = df.apply(get_failure_type, axis=1)

    os.makedirs("ml/data", exist_ok=True)
    df.to_csv("ml/data/sensor_data.csv", index=False)

    print(f"Dataset loaded: {len(df)} records")
    print(f"Failure rate: {df['machine_failure'].mean()*100:.1f}%")
    print(f"Failure types:\n{df['failure_type'].value_counts()}")
    return df

if __name__ == "__main__":
    load_and_prepare_data()