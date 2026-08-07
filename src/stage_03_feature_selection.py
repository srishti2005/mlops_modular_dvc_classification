import os
import yaml
import argparse
import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold

def load_params(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def main(config_path):
    config = load_params(config_path)
    fs_cfg = config["feature_selection"]
    n_components = fs_cfg["n_components"]
    var_thresh = fs_cfg["variance_threshold"]

    processed_dir = os.path.join("data", "processed")
    features_dir = os.path.join("artifacts", "features")
    os.makedirs(features_dir, exist_ok=True)

    X_train = np.load(os.path.join(processed_dir, "X_train.npy"))
    X_val = np.load(os.path.join(processed_dir, "X_val.npy"))

    # Flatten image tensors into 2D matrices
    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_val_flat = X_val.reshape(X_val.shape[0], -1)

    # Variance filtering
    selector = VarianceThreshold(threshold=var_thresh)
    X_train_filtered = selector.fit_transform(X_train_flat)
    X_val_filtered = selector.transform(X_val_flat)

    # PCA feature reduction
    actual_components = min(n_components, X_train_filtered.shape[0], X_train_filtered.shape[1])
    pca = PCA(n_components=actual_components)

    X_train_selected = pca.fit_transform(X_train_filtered)
    X_val_selected = pca.transform(X_val_filtered)

    np.save(os.path.join(features_dir, "X_train_feat.npy"), X_train_selected)
    np.save(os.path.join(features_dir, "X_val_feat.npy"), X_val_selected)
    joblib.dump(pca, os.path.join(features_dir, "pca_selector.pkl"))

    print(f"[Stage 03] Feature selection completed. Features shape: {X_train_selected.shape}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/params.yaml")
    args = parser.parse_args()
    main(args.config)