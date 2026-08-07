import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import stage_01_data_collection


class Stage01DataCollectionTests(unittest.TestCase):
    def test_falls_back_to_sample_dataset_when_download_fails(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_dir = os.path.join(tmpdir, "raw")

            with patch("src.stage_01_data_collection.urllib.request.urlretrieve", side_effect=Exception("boom")):
                stage_01_data_collection.download_or_create_dataset(
                    "https://example.com/dataset.zip",
                    raw_dir,
                    os.path.join(raw_dir, "dataset.zip"),
                    sample_count=10,
                )

            self.assertTrue(os.path.exists(os.path.join(raw_dir, "class_0")))
            self.assertTrue(os.path.exists(os.path.join(raw_dir, "class_1")))
            self.assertGreater(len(os.listdir(os.path.join(raw_dir, "class_0"))), 0)
            self.assertGreater(len(os.listdir(os.path.join(raw_dir, "class_1"))), 0)


if __name__ == "__main__":
    unittest.main()
