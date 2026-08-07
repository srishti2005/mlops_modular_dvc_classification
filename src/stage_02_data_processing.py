import os
import yaml
import argparse
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

def load_params(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def main(config_path):
    config = load_params(config_path)
    p_cfg = config["data_processing"]

    img_size = tuple(p_cfg["image_size"])
    val_split = p_cfg["validation_split"]
    scale = float(p_cfg["normalization_scale"])
    flip = p_cfg["augmentation_flip"]

    raw_dir = os.path.join("data", "raw")
    processed_dir = os.path.join("data", "processed")
    os.makedirs(processed_dir, exist_ok=True)

    images, labels = [], []
    classes = ["class_0", "class_1"]

    for label_idx, cls in enumerate(classes):
        cls_folder = os.path.join(raw_dir, cls)
        if not os.path.exists(cls_folder):
            continue
        for img_name in os.listdir(cls_folder):
            if img_name.endswith(('.jpg', '.png', '.jpeg')):
                img_path = os.path.join(cls_folder, img_name)
                img = Image.open(img_path).convert("RGB")
                img = img.resize(img_size)

                arr = np.array(img, dtype=np.float32) / scale
                images.append(arr)
                labels.append(label_idx)

                # Simple horizontal flip augmentation
                if flip:
                    images.append(np.fliplr(arr))
                    labels.append(label_idx)

    X = np.array(images)
    y = np.array(labels)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=val_split, random_state=42, stratify=y
    )

    np.save(os.path.join(processed_dir, "X_train.npy"), X_train)
    np.save(os.path.join(processed_dir, "X_val.npy"), X_val)
    np.save(os.path.join(processed_dir, "y_train.npy"), y_train)
    np.save(os.path.join(processed_dir, "y_val.npy"), y_val)

    print(f"[Stage 02] Processing complete. Train shape: {X_train.shape}, Val shape: {X_val.shape}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/params.yaml")
    args = parser.parse_args()
    main(args.config)