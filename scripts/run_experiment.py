"""Small experiment adapter around FuxiCTR's FeatureMap, model and trainer.

Run from any directory. Relative config paths resolve against the project root.
All model logic, batching and the ordinary training loop remain upstream.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party" / "FuxiCTR"
if not UPSTREAM.is_dir():
    raise SystemExit("Missing third_party/FuxiCTR; follow docs/environment.md first.")
sys.path.insert(0, str(UPSTREAM))
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import torch
from fuxictr.features import FeatureMap
from fuxictr.pytorch.dataloaders import RankDataLoader
from fuxictr.pytorch.torch_utils import seed_everything
from fuxictr.utils import load_config, set_logger
from models.precision import FP32Sigmoid
from models.registry import model_class


def amp_model_class(base):
    """Reuse FuxiCTR fit/evaluate; change only a CUDA AMP training step.

    FuxiCTR models output probabilities. Compute sigmoid and BCELoss in fp32,
    since CUDA autocast does not permit FP16 BCELoss.
    This CUDA path requires verification on the target server.
    """
    class AMPModel(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.scaler = torch.amp.GradScaler("cuda")
            # Cast logits before sigmoid, so BCE's backward through sigmoid is
            # also fp32 (casting already-computed fp16 probabilities is unsafe).
            if not isinstance(self.output_activation, torch.nn.Sigmoid):
                raise ValueError("AMP adapter currently supports sigmoid binary classification only.")
            self.output_activation = FP32Sigmoid()

        def train_step(self, batch_data):
            self.optimizer.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                output = self.forward(batch_data)
            output["y_pred"] = output["y_pred"].float()
            loss = self.compute_loss(output, self.get_labels(batch_data))
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.parameters(), self._max_gradient_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            return loss
    return AMPModel


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/tiny_npz")
    parser.add_argument("--expid", default="DeepFM_tiny")
    args = parser.parse_args()
    config_dir = Path(args.config).resolve()
    params = load_config(str(config_dir), args.expid)
    gpu = int(params.get("gpu", -1))
    if gpu >= 0 and (not torch.cuda.is_available() or gpu >= torch.cuda.device_count()):
        raise RuntimeError(f"Requested CUDA device {gpu}, but it is unavailable.")
    if params.get("amp", False) and gpu < 0:
        raise ValueError("AMP requires a configured CUDA GPU; CPU smoke uses fp32.")
    torch.set_num_threads(int(params.get("num_threads", 2)))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = ROOT / "runs" / f"{args.expid}_{stamp}_{uuid.uuid4().hex[:6]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    params["model_root"] = str(run_dir / "artifacts")
    if params["data_format"] == "csv":
        # The upstream builder otherwise silently reuses an existing feature
        # map. Keep every CSV smoke run self-contained and freshly processed.
        params["data_root"] = str(run_dir / "processed")
    for filename in ("model_config.yaml", "dataset_config.yaml"):
        shutil.copy2(config_dir / filename, run_dir / filename)
    (run_dir / "resolved_config.json").write_text(json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8")
    set_logger(params)
    logging.info("Run directory: %s", run_dir)
    seed_everything(seed=params["seed"])

    data_dir = os.path.join(params["data_root"], params["dataset_id"])
    input_files = {key: params.get(key) for key in ("train_data", "valid_data", "test_data")}
    input_hashes = {key: sha256(value) for key, value in input_files.items() if value and Path(value).is_file()}
    if params["data_format"] == "csv":
        backend = params.get("preprocess_backend", "ray")
        if backend == "tiny_local":
            from scripts.tiny_preprocess import build_tiny_npz
            params.update(build_tiny_npz(params))
            params["data_format"] = "npz"
        elif backend == "ray":
            import ray
            from fuxictr.preprocess import FeatureProcessor, build_dataset
            ray.init(num_cpus=int(params.get("ray_num_cpus", 2)), include_dashboard=False,
                     logging_level=logging.ERROR)
            processor = FeatureProcessor(**params)
            params["train_data"], params["valid_data"], params["test_data"] = build_dataset(processor, **params)
        else:
            raise ValueError(f"Unsupported preprocessing backend: {backend}")
    feature_map = FeatureMap(params["dataset_id"], data_dir)
    feature_map_path = os.path.join(data_dir, "feature_map.json")
    feature_map.load(feature_map_path, params)
    train_gen, valid_gen = RankDataLoader(feature_map, stage="train", **params)
    if valid_gen is None:
        raise ValueError("Validation data is required by FuxiCTR's checkpointing trainer.")
    cls = model_class(params["model"])
    if params.get("amp", False):
        cls = amp_model_class(cls)
    model = cls(feature_map, **params)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # A single batch explicitly checks [batch, 1] outputs and differentiability.
    batch = next(iter(train_gen))
    prediction = model(batch)["y_pred"]
    expected = model.get_labels(batch)
    if prediction.shape != expected.shape or prediction.ndim != 2 or prediction.shape[1] != 1:
        raise AssertionError(f"Unexpected prediction/label shapes: {prediction.shape}, {expected.shape}")
    loss = model.compute_loss({"y_pred": prediction}, expected)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    if not torch.isfinite(loss) or not grads or not all(torch.isfinite(g).all() for g in grads):
        raise AssertionError("Non-finite loss/gradients or no gradients in preflight.")
    if not any(torch.count_nonzero(g).item() for g in grads):
        raise AssertionError("All gradients are zero in preflight.")
    # Bounded samples avoid duplicating potentially enormous embedding tables.
    initial = {name: p.detach().reshape(-1)[:1024].cpu().clone()
               for name, p in model.named_parameters()}
    model.optimizer.zero_grad()
    seed_everything(seed=params["seed"])
    model.fit(train_gen, validation_data=valid_gen, **params)
    updated = any(not torch.equal(initial[name], p.detach().reshape(-1)[:1024].cpu())
                  for name, p in model.named_parameters())
    if not updated:
        raise AssertionError("Training did not change any parameters.")
    valid_metrics = model.evaluate(valid_gen)
    test_metrics = None
    if params.get("test_data"):
        test_gen = RankDataLoader(feature_map, stage="test", **params)
        test_metrics = model.evaluate(test_gen)

    # Verify a fresh model can load the actual checkpoint with the same output.
    batch = next(iter(valid_gen))
    model.eval()
    with torch.no_grad():
        reference = model(batch)["y_pred"].detach().cpu()
    restored = cls(feature_map, **params)
    restored.load_weights(model.checkpoint)
    restored.eval()
    with torch.no_grad():
        reloaded = restored(batch)["y_pred"].detach().cpu()
    if not torch.allclose(reference, reloaded, rtol=1e-6, atol=1e-7):
        raise AssertionError("Reloaded checkpoint changed predictions.")
    commit = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    summary = {
        "purpose": "smoke test only; upstream Tiny train/valid/test splits overlap",
        "fuxictr_commit": commit,
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": str(model.device),
        "train_samples": train_gen.num_samples,
        "valid_samples": valid_gen.num_samples,
        "features": list(feature_map.features),
        "trainable_parameters": n_params,
        "preflight_output_shape": list(prediction.shape),
        "preflight_loss": float(loss.detach().cpu()),
        "nonzero_gradient": True,
        "weights_changed_after_fit": updated,
        "checkpoint_reload_verified": True,
        "checkpoint": str(Path(model.checkpoint).relative_to(ROOT)),
        "feature_map_sha256": sha256(feature_map_path),
        "input_sha256": input_hashes,
        "preprocess_backend": params.get("preprocess_backend", "preprocessed_npz"),
        "transformed_sha256": {key: sha256(params[key]) for key in ("train_data", "valid_data", "test_data")
                               if params.get(key) and Path(params[key]).is_file()},
        "validation": valid_metrics,
        "test": test_metrics,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logging.info("Run summary: %s", json.dumps(summary, ensure_ascii=False))
    print(f"Run complete: {run_dir}")


if __name__ == "__main__":
    main()
