"""Inspect official encoded Tiny NPZ rows; feature collisions can create duplicates."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "third_party" / "FuxiCTR" / "data" / "tiny_npz"


def main():
    feature_map = json.loads((DATA / "feature_map.json").read_text(encoding="utf-8"))
    columns = [next(iter(feature)) for feature in feature_map["features"]] + feature_map["labels"]
    rows = {}
    report = {"purpose": "demo only; encoded-row matches are not necessarily identical raw rows",
              "columns": columns, "splits": {}}
    for split in ("train", "valid", "test"):
        path = DATA / f"{split}.npz"
        with np.load(path, allow_pickle=False) as data:
            values = np.column_stack([data[name] for name in columns])
            labels = data[feature_map["labels"][0]].reshape(-1)
            if not np.isin(labels, [0, 1]).all():
                raise ValueError(f"Non-binary label in {path}")
            rows[split] = {tuple(row) for row in values.tolist()}
            report["splits"][split] = {
                "rows": int(values.shape[0]),
                "unique_encoded_rows": len(rows[split]),
                "label_counts": {str(int(k)): int(v) for k, v in Counter(labels.tolist()).items()},
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
    report["unique_encoded_overlap"] = {
        f"{left}_vs_{right}": len(rows[left] & rows[right])
        for left, right in (("train", "valid"), ("train", "test"), ("valid", "test"))
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
