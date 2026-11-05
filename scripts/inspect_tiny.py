"""Audit the checked-out upstream Tiny CSV; no package dependencies required."""
import collections
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "third_party" / "FuxiCTR" / "data" / "tiny_csv"


def main():
    rows = {}
    report = {"purpose": "demo-only; never use these metrics as research results", "splits": {}}
    for split in ("train", "valid", "test"):
        path = DATA / f"{split}_sample.csv"
        with path.open(encoding="utf-8", newline="") as source:
            rows[split] = list(csv.DictReader(source))
        if not rows[split]:
            raise ValueError(f"Empty dataset: {path}")
        fields = list(rows[split][0])
        labels = collections.Counter(row["clk"] for row in rows[split])
        if set(labels) - {"0", "1"}:
            raise ValueError(f"Non-binary labels in {path}")
        report["splits"][split] = {
            "rows": len(rows[split]),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "label_counts": dict(labels),
            "timestamp_min": min(r["time_stamp"] for r in rows[split]),
            "timestamp_max": max(r["time_stamp"] for r in rows[split]),
            "fields": fields,
            "nonempty_cardinality": {key: len({r[key] for r in rows[split] if r[key]}) for key in fields},
            "missing_counts": {key: sum(not r[key] for r in rows[split]) for key in fields},
        }
    report["exact_row_overlap_unique"] = {}
    for left, right in (("train", "valid"), ("train", "test"), ("valid", "test")):
        left_rows = {tuple(row.items()) for row in rows[left]}
        right_rows = {tuple(row.items()) for row in rows[right]}
        report["exact_row_overlap_unique"][f"{left}_vs_{right}"] = len(left_rows & right_rows)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
