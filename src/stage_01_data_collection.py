import os
import zipfile
import urllib.request
import yaml
import argparse
from PIL import Image
import numpy as np


def load_params(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def create_sample_dataset(raw_dir, sample_count=20):
    os.makedirs(raw_dir, exist_ok=True)
    for class_name, color in [("class_0", (255, 0, 0)), ("class_1", (0, 0, 255))]:
        class_dir = os.path.join(raw_dir, class_name)
        os.makedirs(class_dir, exist_ok=True)
        for idx in range(sample_count):
            image = np.zeros((64, 64, 3), dtype=np.uint8)
            image[:, :, 0] = color[0]
            image[:, :, 1] = color[1]
            image[:, :, 2] = color[2]
            image[idx % 64, :, :] = 255
            image[:, idx % 64, :] = 255
            img_path = os.path.join(class_dir, f"{class_name}_{idx}.jpg")
            Image.fromarray(image).save(img_path)


def download_or_create_dataset(url, raw_dir, zip_path, sample_count=20):
    os.makedirs(raw_dir, exist_ok=True)
    print(f"[Stage 01] Downloading dataset from {url}...")

    try:
        urllib.request.urlretrieve(url, zip_path)
        print("[Stage 01] Extracting dataset...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(raw_dir)
        os.remove(zip_path)
    except Exception as exc:
        print(f"[Stage 01] Remote download failed: {exc}. Falling back to a local sample dataset.")
        create_sample_dataset(raw_dir, sample_count=sample_count)

    print(f"[Stage 01] Dataset ready in {raw_dir}")


def main(config_path):
    config = load_params(config_path)
    url = config["data_collection"]["raw_dataset_url"]
    sample_count = config["data_collection"].get("sample_count", 20)

    raw_dir = os.path.join("data", "raw")
    zip_path = os.path.join(raw_dir, "dataset.zip")

    download_or_create_dataset(url, raw_dir, zip_path, sample_count=sample_count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/params.yaml")
    args = parser.parse_args()
    main(args.config)