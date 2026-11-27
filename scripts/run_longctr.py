"""面向 KuaiRand-1K 的统一 LongCTR / EfficientCTR 训练与评估入口。

【核心工程能力】
1. 接入向量化 FastLongCTRDataLoader（零 pandas 瓶颈，充分打满 3090 GPU）。
2. 支持 CUDA BF16 / FP16 自动混合精度，并将全部 Sigmoid 替换为 FP32Sigmoid 防止 BCE 数值溢出。
3. 统一评估 AUC、LogLoss 与 GAUC（同时输出曝光加权 GAUC、用户等权 GAUC、有效用户数与样本覆盖率）。
4. 独立统计 Embedding 参数量与 Dense 骨干参数量，便于做公平容量对比与效率分析。
5. 每次实验生成独立 `runs/<expid>_<时间戳>_<随机后缀>/` 目录，自动保存配置快照、最优权重与 summary.json。
"""
import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party" / "FuxiCTR"
if not UPSTREAM.is_dir():
    raise SystemExit("缺少 third_party/FuxiCTR 目录，请先按 docs/environment.md 检出。")
sys.path.insert(0, str(UPSTREAM))
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score
import torch
from fuxictr.features import FeatureMap
from fuxictr.pytorch.torch_utils import seed_everything
from fuxictr.utils import load_config, set_logger
from models.fast_longctr_dataloader import build_longctr_loader
from models.precision import FP32Sigmoid
from models.registry import model_class


def count_param_breakdown(model: torch.nn.Module) -> dict:
    """拆分统计可训练参数量：Embedding 稀疏表参数 vs Dense 网络骨干参数。"""
    emb_params = 0
    dense_params = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "embedding" in name.lower():
            emb_params += p.numel()
        else:
            dense_params += p.numel()
    return {
        "total_parameters": emb_params + dense_params,
        "embedding_parameters": emb_params,
        "dense_parameters": dense_params,
    }


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, user_ids: np.ndarray | None = None) -> dict:
    """计算全局 AUC、LogLoss 与按用户分组的 GAUC（自动跳过全正或全负用户并记录覆盖率）。"""
    y_true = y_true.astype(np.float64)
    y_pred = np.clip(y_pred.astype(np.float64), 1e-7, 1.0 - 1e-7)
    metrics = {
        "AUC": float(roc_auc_score(y_true, y_pred)),
        "logloss": float(log_loss(y_true, y_pred)),
    }
    if user_ids is not None:
        # 按 user_index 排序后一次线性扫描分组计算单用户 AUC，避免高开销 groupby
        order = np.argsort(user_ids, kind="mergesort")
        u_sorted = user_ids[order]
        yt_sorted = y_true[order]
        yp_sorted = y_pred[order]
        _, start_idx, counts = np.unique(u_sorted, return_index=True, return_counts=True)

        weighted_sum = 0.0
        equal_sum = 0.0
        valid_users = 0
        valid_samples = 0
        total_users = len(start_idx)

        for st, cnt in zip(start_idx, counts):
            yt_u = yt_sorted[st : st + cnt]
            pos = yt_u.sum()
            # 单用户全正或全负时 AUC 无定义，跳过且不计入有效覆盖样本
            if pos == 0 or pos == cnt:
                continue
            auc_u = roc_auc_score(yt_u, yp_sorted[st : st + cnt])
            weighted_sum += auc_u * cnt
            equal_sum += auc_u
            valid_users += 1
            valid_samples += int(cnt)

        metrics["GAUC_weighted"] = float(weighted_sum / valid_samples) if valid_samples > 0 else None
        metrics["GAUC_equal"] = float(equal_sum / valid_users) if valid_users > 0 else None
        metrics["gauc_valid_users"] = int(valid_users)
        metrics["gauc_total_users"] = int(total_users)
        metrics["gauc_sample_coverage"] = float(valid_samples / len(y_true)) if len(y_true) > 0 else 0.0
    return metrics


def replace_sigmoid_with_fp32(module: torch.nn.Module):
    """递归将模型内所有 nn.Sigmoid 替换为 FP32Sigmoid，保证混合精度下 BCE 数值稳定。"""
    for name, child in module.named_children():
        if isinstance(child, torch.nn.Sigmoid):
            setattr(module, name, FP32Sigmoid())
        else:
            replace_sigmoid_with_fp32(child)


@torch.no_grad()
def evaluate_model(model, loader, use_amp: bool = False, amp_dtype=torch.bfloat16) -> dict:
    """在验证集或测试集上做全量推理并统计 AUC / GAUC / LogLoss 与评估吞吐。"""
    model.eval()
    preds = []
    labels = []
    users = []
    t0 = time.time()
    for batch in loader:
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            out = model(batch)
        y_pred = out["y_pred"].float().reshape(-1).detach().cpu().numpy()
        y_true = model.get_labels(batch).reshape(-1).detach().cpu().numpy()
        preds.append(y_pred)
        labels.append(y_true)
        if "user_index" in batch[0]:
            users.append(batch[0]["user_index"].numpy())
    y_pred_all = np.concatenate(preds)
    y_true_all = np.concatenate(labels)
    u_all = np.concatenate(users) if users else None
    metrics = compute_metrics(y_true_all, y_pred_all, u_all)
    elapsed = time.time() - t0
    metrics["eval_seconds"] = round(elapsed, 2)
    metrics["eval_samples_per_sec"] = round(len(y_true_all) / max(elapsed, 1e-6), 1)
    return metrics


def train_and_evaluate(
    model,
    train_loader,
    valid_loader,
    test_loader,
    epochs: int,
    patience: int,
    checkpoint_path: Path,
    use_amp: bool,
    amp_dtype,
    max_grad_norm: float = 10.0,
    log_interval: int = 200,
) -> dict:
    """执行标准训练、验证早停与最优权重单次测试评估。"""
    # 仅 FP16 需要 GradScaler；BF16 与 FP32 指数位一致，无需梯度缩放
    use_scaler = use_amp and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_auc = -1.0
    best_epoch = 0
    best_valid = None
    no_improve = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        t_ep = time.time()
        running_loss = 0.0
        n_batches = 0
        n_samples = 0

        for step, batch in enumerate(train_loader, start=1):
            model.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(batch)
            # 将主输出及辅助输出（如 SIM 的 y_aux）全部转回 FP32 再计算二元交叉熵
            out_fp32 = {k: (v.float() if torch.is_tensor(v) else v) for k, v in out.items()}
            y_true = model.get_labels(batch)
            loss = model.compute_loss(out_fp32, y_true)

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(model.optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(model.optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                model.optimizer.step()

            loss_val = float(loss.detach().cpu())
            if not np.isfinite(loss_val):
                raise RuntimeError(f"第 {epoch} 轮第 {step} 步出现非有限损失: {loss_val}")
            running_loss += loss_val
            n_batches += 1
            n_samples += int(y_true.shape[0])

            if log_interval > 0 and step % log_interval == 0:
                dt = time.time() - t_ep
                logging.info(
                    "Epoch %d | step %d/%d | loss=%.5f | %.0f samples/s",
                    epoch,
                    step,
                    len(train_loader),
                    running_loss / n_batches,
                    n_samples / max(dt, 1e-6),
                )

        train_sec = time.time() - t_ep
        train_loss = running_loss / max(n_batches, 1)
        train_sps = n_samples / max(train_sec, 1e-6)

        valid_metrics = evaluate_model(model, valid_loader, use_amp=use_amp, amp_dtype=amp_dtype)
        logging.info(
            "Epoch %d done in %.1fs (%.0f samples/s) | train_loss=%.5f | valid AUC=%.6f | valid GAUC=%.6f | valid logloss=%.6f",
            epoch,
            train_sec,
            train_sps,
            train_loss,
            valid_metrics["AUC"],
            valid_metrics["GAUC_weighted"] or 0.0,
            valid_metrics["logloss"],
        )

        ep_rec = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_seconds": round(train_sec, 2),
            "train_samples_per_sec": round(train_sps, 1),
            "valid": valid_metrics,
        }
        history.append(ep_rec)

        if valid_metrics["AUC"] > best_auc:
            best_auc = valid_metrics["AUC"]
            best_epoch = epoch
            best_valid = valid_metrics
            no_improve = 0
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), checkpoint_path)
            logging.info("Saved new best checkpoint (valid AUC=%.6f) -> %s", best_auc, checkpoint_path)
        else:
            no_improve += 1
            if no_improve >= patience:
                logging.info("Early stopping at epoch %d (best epoch %d, AUC=%.6f)", epoch, best_epoch, best_auc)
                break

    # 加载验证集最优权重，在独立测试集上仅评估一次
    state = torch.load(checkpoint_path, map_location=model.device, weights_only=True)
    model.load_state_dict(state)
    test_metrics = evaluate_model(model, test_loader, use_amp=use_amp, amp_dtype=amp_dtype)
    logging.info(
        "FINAL TEST (best epoch %d) | AUC=%.6f | GAUC=%.6f | logloss=%.6f",
        best_epoch,
        test_metrics["AUC"],
        test_metrics["GAUC_weighted"] or 0.0,
        test_metrics["logloss"],
    )
    return {
        "best_epoch": best_epoch,
        "best_valid": best_valid,
        "test": test_metrics,
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser(description="运行 LongCTR / EfficientCTR 正式实验")
    parser.add_argument("--config", default="configs/kuairand_1k")
    parser.add_argument("--expid", required=True)
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max_len", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    args = parser.parse_args()

    config_dir = Path(args.config).resolve()
    params = load_config(str(config_dir), args.expid)
    if args.gpu is not None:
        params["gpu"] = args.gpu
    if args.seed is not None:
        params["seed"] = args.seed
    if args.max_len is not None:
        params["max_len"] = args.max_len
    if args.epochs is not None:
        params["epochs"] = args.epochs

    gpu = int(params.get("gpu", -1))
    if gpu >= 0 and (not torch.cuda.is_available() or gpu >= torch.cuda.device_count()):
        raise RuntimeError(f"请求的 CUDA 设备 {gpu} 不可用。")

    # 为本次运行创建隔离目录并固化配置快照
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = ROOT / "runs" / f"{args.expid}_{stamp}_{uuid.uuid4().hex[:6]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    params["model_root"] = str(run_dir / "artifacts")

    for fn in ("model_config.yaml", "dataset_config.yaml"):
        shutil.copy2(config_dir / fn, run_dir / fn)
    (run_dir / "resolved_config.json").write_text(
        json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    set_logger(params)
    logging.info("Run directory: %s", run_dir)
    seed_everything(seed=int(params["seed"]))

    data_dir = Path(params["data_root"]) / params["dataset_id"]
    feature_map = FeatureMap(params["dataset_id"], str(data_dir))
    feature_map.load(str(data_dir / "feature_map.json"), params)

    max_len = int(params.get("max_len", 50))
    use_history = bool(params.get("use_history", True))
    batch_size = int(params.get("batch_size", 2048))
    eval_batch_size = int(params.get("eval_batch_size", batch_size * 2))
    num_workers = int(params.get("num_workers", 4))

    logging.info(
        "Loading KuaiRand loaders: max_len=%d, use_history=%s, batch_size=%d, num_workers=%d",
        max_len,
        use_history,
        batch_size,
        num_workers,
    )
    train_loader = build_longctr_loader(
        params["train_data"],
        params["user_info"],
        params["item_info"],
        feature_map,
        batch_size=batch_size,
        shuffle=bool(params.get("shuffle", True)),
        num_workers=num_workers,
        max_len=max_len,
        use_history=use_history,
        pin_memory=(gpu >= 0),
        max_samples=args.max_train_samples,
    )
    valid_loader = build_longctr_loader(
        params["valid_data"],
        params["user_info"],
        params["item_info"],
        feature_map,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        max_len=max_len,
        use_history=use_history,
        pin_memory=(gpu >= 0),
        max_samples=args.max_eval_samples,
    )
    test_loader = build_longctr_loader(
        params["test_data"],
        params["user_info"],
        params["item_info"],
        feature_map,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        max_len=max_len,
        use_history=use_history,
        pin_memory=(gpu >= 0),
        max_samples=args.max_eval_samples,
    )

    cls = model_class(params["model"])
    model = cls(feature_map, **params)

    use_amp = bool(params.get("amp", False)) and (gpu >= 0)
    amp_dtype_str = str(params.get("amp_dtype", "bf16")).lower()
    amp_dtype = torch.bfloat16 if amp_dtype_str == "bf16" else torch.float16
    if use_amp:
        replace_sigmoid_with_fp32(model)
        logging.info("Enabled CUDA AMP with dtype=%s and FP32Sigmoid", amp_dtype_str)

    param_info = count_param_breakdown(model)
    logging.info("Parameters: %s", param_info)

    # 单 batch 预飞检查：确认前向输出有限且反向梯度全部非 NaN/Inf
    sample_batch = next(iter(train_loader))
    model.train()
    model.optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
        out = model(sample_batch)
    out_fp32 = {k: (v.float() if torch.is_tensor(v) else v) for k, v in out.items()}
    y_true = model.get_labels(sample_batch)
    loss = model.compute_loss(out_fp32, y_true)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    if not torch.isfinite(loss) or not grads or not all(torch.isfinite(g).all() for g in grads):
        raise AssertionError("预飞检查失败：损失或梯度出现 NaN/Inf。")
    model.optimizer.zero_grad(set_to_none=True)
    seed_everything(seed=int(params["seed"]))

    ckpt_path = run_dir / "artifacts" / f"{args.expid}_best.pt"
    result = train_and_evaluate(
        model=model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        test_loader=test_loader,
        epochs=int(params.get("epochs", 10)),
        patience=int(params.get("early_stop_patience", 2)),
        checkpoint_path=ckpt_path,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        max_grad_norm=float(params.get("max_gradient_norm", 10.0)),
        log_interval=int(params.get("log_interval", 400)),
    )

    commit = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    summary = {
        "expid": args.expid,
        "model": params["model"],
        "dataset_id": params["dataset_id"],
        "seed": int(params["seed"]),
        "max_len": max_len,
        "use_history": use_history,
        "batch_size": batch_size,
        "amp": use_amp,
        "amp_dtype": amp_dtype_str if use_amp else "fp32",
        "gpu_name": torch.cuda.get_device_name(gpu) if gpu >= 0 else "cpu",
        "torch": torch.__version__,
        "platform": platform.platform(),
        "fuxictr_commit": commit,
        "train_samples": train_loader.num_samples,
        "valid_samples": valid_loader.num_samples,
        "test_samples": test_loader.num_samples,
        **param_info,
        "checkpoint": str(ckpt_path.relative_to(ROOT)),
        **result,
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Run complete: {run_dir}")
    print(
        f"Best Epoch {result['best_epoch']} | "
        f"Valid AUC={result['best_valid']['AUC']:.6f} GAUC={result['best_valid']['GAUC_weighted']:.6f} | "
        f"Test AUC={result['test']['AUC']:.6f} GAUC={result['test']['GAUC_weighted']:.6f} LogLoss={result['test']['logloss']:.6f}"
    )


if __name__ == "__main__":
    main()
