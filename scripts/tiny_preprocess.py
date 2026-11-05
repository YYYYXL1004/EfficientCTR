"""Single-process adapter for the tiny categorical CSV smoke test only.

FuxiCTR's FeatureProcessor still does the fitting and transformation; this
adapter only moves a bounded in-memory batch into its existing NPZ loader.
It is not a large-data or sequence preprocessing implementation.
"""
from pathlib import Path

import numpy as np
import polars as pl


def build_tiny_npz(params):
    from fuxictr.preprocess import FeatureProcessor

    limit = int(params.get("tiny_max_rows", 10000))
    if not 0 < limit <= 10000 or params.get("dataset_id") != "tiny_csv_smoke":
        raise ValueError("tiny_local is restricted to tiny_csv_smoke and at most 10000 rows per split")
    processor = FeatureProcessor(**params)
    if any(col.get("active", True) and col["type"] != "categorical" for col in processor.feature_cols):
        raise ValueError("tiny_local supports only categorical features; use the upstream pipeline otherwise")

    frames = {}
    for split in ("train", "valid", "test"):
        path = params.get(split + "_data")
        if path:
            # Read at most limit+1 rows, then reject rather than silently truncate.
            frame = processor.preprocess(processor.read_data(path, n_rows=limit + 1))
            if frame.select(pl.len()).collect().item() > limit:
                raise ValueError(f"{split} exceeds tiny_max_rows={limit}")
            frames[split] = frame
    if "train" not in frames or "valid" not in frames:
        raise ValueError("Training and validation inputs are required")

    # Fit tokenizers only on training rows, just as FuxiCTR's builder does.
    processor.fit(frames["train"], min_categr_count=params.get("min_categr_count", 1))
    outputs = {}
    for split, frame in frames.items():
        table = frame.collect()
        batch = {name: table[name].to_numpy() for name in table.columns}
        encoded = processor.transform(batch)
        if any(len(values) != table.height for values in encoded.values()):
            raise ValueError(f"Transformed {split} column lengths do not match")
        target = Path(processor.data_dir) / f"{split}.npz"
        np.savez(target, **{name: np.asarray(values) for name, values in encoded.items()})
        outputs[split + "_data"] = str(target)
    return outputs
