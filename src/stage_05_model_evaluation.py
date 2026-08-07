import os
import json
import yaml
import argparse
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def load_params(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def main(config_path):
    features_dir = os.path.join("artifacts", "features")
    model_path = os.path.join("artifacts", "model.pkl")
    metrics_path = os.path.join("artifacts", "metrics.json")

    X_val = np.load(os.path.join(features_dir, "X_val_feat.npy"))
    y_val = np.load(os.path.join("data", "processed", "y_val.npy"))

    model = joblib.load(model_path)
    predictions = model.predict(X_val)

    metrics = {
        "accuracy": round(float(accuracy_score(y_val, predictions)), 4),
        "precision": round(float(precision_score(y_val, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_val, predictions, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_val, predictions, zero_division=0)), 4)
    }

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

    print(f"[Stage 05] Evaluation complete. Results: {metrics}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/params.yaml")
    args = parser.parse_args()
    main(args.config)