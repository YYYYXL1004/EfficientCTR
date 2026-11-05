"""Behavioral checks for the bounded local CSV adapter."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.tiny_preprocess import build_tiny_npz


class TinyPreprocessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self._write("train.csv", [("known", 0), ("known", 1)])
        self._write("valid.csv", [("not_in_train", 0), ("known", 1)])
        self.params = {
            "dataset_id": "tiny_csv_smoke",
            "data_root": str(self.root / "processed"),
            "train_data": str(self.root / "train.csv"),
            "valid_data": str(self.root / "valid.csv"),
            "test_data": None,
            "tiny_max_rows": 100,
            "min_categr_count": 1,
            "feature_cols": [{"name": "item", "active": True, "dtype": "str", "type": "categorical"}],
            "label_col": {"name": "clk", "dtype": "float"},
        }

    def _write(self, filename, rows):
        with (self.root / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["item", "clk"])
            writer.writerows(rows)

    def test_validation_only_category_is_oov(self):
        paths = build_tiny_npz(self.params)
        vocab_file = self.root / "processed" / "tiny_csv_smoke" / "feature_vocab.json"
        vocab = json.loads(vocab_file.read_text(encoding="utf-8"))["item"]
        self.assertNotIn("not_in_train", vocab)
        with np.load(paths["valid_data"], allow_pickle=False) as data:
            self.assertEqual(data["item"].tolist(), [vocab["__OOV__"], vocab["known"]])
            self.assertEqual(data["clk"].tolist(), [0.0, 1.0])

    def test_large_input_is_rejected_instead_of_truncated(self):
        self.params["tiny_max_rows"] = 1
        with self.assertRaisesRegex(ValueError, "exceeds tiny_max_rows"):
            build_tiny_npz(self.params)

    def test_sequence_configuration_is_rejected(self):
        self.params["feature_cols"][0]["type"] = "sequence"
        with self.assertRaisesRegex(ValueError, "only categorical"):
            build_tiny_npz(self.params)


if __name__ == "__main__":
    unittest.main()
