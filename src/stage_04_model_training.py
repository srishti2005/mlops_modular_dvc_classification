import os
import yaml
import argparse
import joblib
import numpy as np
from sklearn.neural_network import MLPClassifier

def load_params(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def main(config_path):
    config = load_params(config_path)
    m_cfg = config["model_training"]

    lr = m_cfg["learning_rate"]
    epochs = m_cfg["epochs"]
    random_state = m_cfg["random_state"]

    features_dir = os.path.join("artifacts", "features")
    model_dir = "artifacts"
    os.makedirs(model_dir, exist_ok=True)

    X_train = np.load(os.path.join(features_dir, "X_train_feat.npy"))
    y_train = np.load(os.path.join("data", "processed", "y_train.npy"))

    model = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        learning_rate_init=lr,
        max_iter=epochs,
        random_state=random_state
    )

    model.fit(X_train, y_train)

    model_path = os.path.join(model_dir, "model.pkl")
    joblib.dump(model, model_path)
    print(f"[Stage 04] Model training complete. Exported to {model_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/params.yaml")
    args = parser.parse_args()
    main(args.config)