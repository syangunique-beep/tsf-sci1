"""
Train and explain new_model/model.py on the aligned rail-track dataset.

This project entry point reuses src/data/dataset.py for sliding-window slicing:
    x: [B, 4, L] = 左高低, 右高低, 水平, 三角坑
    y: [B, 1, L] = 垂向加速度
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _run_project_training() -> None:
    import argparse
    import math
    import random

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    import yaml
    from torch.amp import GradScaler, autocast

    from model import (
        FEATURE_COLUMNS,
        TARGET_COLUMN,
        SSTE_VTI_Regressor,
        TimeFrequencyRegressionLoss,
        build_model_config,
    )
    from src.data.dataset import get_dataloaders

    parser = argparse.ArgumentParser(
        description="Train new_model/model.py with src/data/dataset.py dataloaders."
    )
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config" / "default_newmodel.yaml"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--speed-threshold", type=float, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--quick", action="store_true", help="Run a fast smoke training pass.")
    args = parser.parse_args()

    config_path = Path(args.config)
    with config_path.open("r", encoding="utf-8") as f:
        raw_config = yaml.safe_load(f) or {}

    data_defaults = {
        "processed_path": "data/processed/aligned_data.csv",
        "seq_len": 256,
        "stride": 64,
        "speed_threshold": 200.0,
        "train_ratio": 0.8,
        "val_ratio": 0.1,
        "test_ratio": 0.1,
        "random_seed": 42,
        "delta_s": 0.25,
    }
    training_defaults = {
        "batch_size": 64,
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "epochs": 30,
        "patience": 8,
        "device": "cuda",
        "num_workers": 0,
        "grad_clip": 1.0,
        "use_amp": True,
    }
    loss_defaults = {
        "time_weight": 1.0,
        "freq_weight": 0.2,
        "diff_weight": 0.1,
        "peak_weight": 0.2,
        "spectral_reg_weight": 1e-3,
    }

    config: dict[str, Any] = {
        "data": {**data_defaults, **raw_config.get("data", {})},
        "model": build_model_config(raw_config.get("model", {})),
        "training": {**training_defaults, **raw_config.get("training", {})},
        "evaluation": {
            "max_plot_windows": 12,
            "wavelength_min": 1.0,
            "wavelength_max": 200.0,
            **raw_config.get("evaluation", {}),
        },
    }
    config["training"]["loss_weights"] = {
        **loss_defaults,
        **raw_config.get("training", {}).get("loss_weights", {}),
    }
    if args.quick:
        config["data"]["seq_len"] = 64
        config["data"]["stride"] = 8192
        config["training"]["batch_size"] = 8
        config["training"]["epochs"] = 1
        config["training"]["patience"] = 1
        config["model"].update({
            "d_model": 32,
            "n_heads": 4,
            "num_layers": 1,
            "dim_feedforward": 128,
            "max_len": 128,
        })
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        config["training"]["batch_size"] = args.batch_size
    if args.seq_len is not None:
        config["data"]["seq_len"] = args.seq_len
        config["model"]["max_len"] = max(int(config["model"].get("max_len", args.seq_len)), args.seq_len)
    if args.stride is not None:
        config["data"]["stride"] = args.stride
    if args.speed_threshold is not None:
        config["data"]["speed_threshold"] = args.speed_threshold
    if args.device is not None:
        config["training"]["device"] = args.device

    seed = int(config["data"]["random_seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    requested_device = str(config["training"].get("device", "cuda")).lower()
    device = torch.device("cuda" if requested_device == "cuda" and torch.cuda.is_available() else "cpu")
    use_amp = bool(config["training"].get("use_amp", True)) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16

    output_dir = PROJECT_ROOT / "outputs" / "new_model"
    ckpt_dir = output_dir / "checkpoints"
    fig_dir = output_dir / "figures"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    feature_display_names = ["Left profile", "Right profile", "Cross level", "Twist"]
    target_display_name = "Carbody vertical acceleration"

    print("[Data] 使用 src/data/dataset.py 进行滑动窗口切分和 DataLoader 构建")
    print(f"       CSV: {PROJECT_ROOT / config['data']['processed_path']}")
    print(f"       输入列: {FEATURE_COLUMNS}")
    print(f"       输出列: {TARGET_COLUMN}")
    train_loader, val_loader, test_loader = get_dataloaders(config)
    if len(train_loader.dataset) == 0:
        raise RuntimeError(
            "训练集为空。请检查 seq_len/stride/speed_threshold，尤其是 speed_threshold 是否过高。"
        )

    model = SSTE_VTI_Regressor(
        config=config["model"],
        seq_len=int(config["data"]["seq_len"]),
        delta_s=float(config["data"]["delta_s"]),
    ).to(device)
    criterion = TimeFrequencyRegressionLoss(**config["training"]["loss_weights"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, int(config["training"]["epochs"])),
        eta_min=1e-6,
    )
    scaler = GradScaler("cuda", enabled=use_amp)

    def forward_loss(batch_x: torch.Tensor, batch_y: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        with autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            preds, _ = model(batch_x, return_attention=False)
            loss, loss_items = criterion(preds, batch_y, model=model)
        return loss, loss_items

    @torch.no_grad()
    def evaluate_loader(loader, return_arrays: bool = False):
        model.eval()
        total_loss = 0.0
        total_count = 0
        preds_list = []
        y_list = []

        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device, non_blocking=True).float()
            batch_y = batch_y.to(device, non_blocking=True).float()
            loss, _ = forward_loss(batch_x, batch_y)
            preds, _ = model(batch_x, return_attention=False)
            batch_count = batch_x.size(0)
            total_loss += float(loss.item()) * batch_count
            total_count += batch_count
            if return_arrays:
                preds_list.append(preds.detach().cpu())
                y_list.append(batch_y.detach().cpu())

        avg_loss = total_loss / max(1, total_count)
        if not return_arrays:
            return avg_loss, None, None
        return avg_loss, torch.cat(preds_list, dim=0), torch.cat(y_list, dim=0)

    def regression_metrics(y_true: torch.Tensor, y_pred: torch.Tensor) -> dict[str, float]:
        yt = y_true.reshape(-1).numpy()
        yp = y_pred.reshape(-1).numpy()
        err = yp - yt
        rmse = float(np.sqrt(np.mean(err ** 2)))
        mae = float(np.mean(np.abs(err)))
        ss_res = float(np.sum((yt - yp) ** 2))
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
        r2 = float(1.0 - ss_res / (ss_tot + 1e-12))

        true_fft = np.abs(np.fft.rfft(yt)) ** 2
        pred_fft = np.abs(np.fft.rfft(yp)) ** 2
        psd_corr = float(np.corrcoef(true_fft[1:], pred_fft[1:])[0, 1])
        return {"RMSE": rmse, "MAE": mae, "R2": r2, "PSD_Corr": psd_corr}

    def save_history_csv(history: list[dict[str, float]]) -> None:
        path = output_dir / "training_history.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

    def plot_history(history: list[dict[str, float]]) -> None:
        epochs = [row["epoch"] for row in history]
        train_losses = [row["train_loss"] for row in history]
        val_losses = [row["val_loss"] for row in history]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(epochs, train_losses, label="Train")
        ax.plot(epochs, val_losses, label="Validation")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("SSTE training curve")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / "training_curve.png", dpi=300)
        plt.close(fig)

    print(f"[Model] SSTE_VTI_Regressor on {device} | seq_len={config['data']['seq_len']}")
    best_val = math.inf
    best_path = ckpt_dir / "best_sste_vti_new_model.pth"
    patience_counter = 0
    history: list[dict[str, float]] = []
    start_time = time.time()

    for epoch in range(1, int(config["training"]["epochs"]) + 1):
        model.train()
        running = 0.0
        seen = 0
        loss_parts: dict[str, float] = {}

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device, non_blocking=True).float()
            batch_y = batch_y.to(device, non_blocking=True).float()
            optimizer.zero_grad(set_to_none=True)

            loss, loss_items = forward_loss(batch_x, batch_y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=float(config["training"].get("grad_clip", 1.0)),
            )
            scaler.step(optimizer)
            scaler.update()

            batch_count = batch_x.size(0)
            running += float(loss.item()) * batch_count
            seen += batch_count
            for name, value in loss_items.items():
                loss_parts[name] = loss_parts.get(name, 0.0) + float(value.item()) * batch_count

        scheduler.step()
        train_loss = running / max(1, seen)
        val_loss, _, _ = evaluate_loader(val_loader, return_arrays=False)
        row = {
            "epoch": float(epoch),
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "lr": float(scheduler.get_last_lr()[0]),
        }
        for name, value in loss_parts.items():
            row[name] = value / max(1, seen)
        history.append(row)

        print(
            f"Epoch [{epoch:03d}/{config['training']['epochs']}] "
            f"lr={row['lr']:.2e} train={train_loss:.6f} val={val_loss:.6f}"
        )

        if val_loss < best_val:
            best_val = val_loss
            patience_counter = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "best_val_loss": best_val,
                    "epoch": epoch,
                },
                best_path,
            )
            print(f"  [save] {best_path}")
        else:
            patience_counter += 1
            if patience_counter >= int(config["training"]["patience"]):
                print(f"[EarlyStopping] 连续 {patience_counter} 个 epoch 未提升，停止训练。")
                break

    save_history_csv(history)
    plot_history(history)

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_pred, test_true = evaluate_loader(test_loader, return_arrays=True)
    metrics = regression_metrics(test_true, test_pred)
    print("\n[Test]")
    print(f"  Loss:     {test_loss:.6f}")
    for name, value in metrics.items():
        print(f"  {name}: {value:.6f}")

    with (output_dir / "test_metrics.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump({"test_loss": float(test_loss), **metrics}, f, allow_unicode=True)

    @torch.no_grad()
    def build_explanation():
        model.eval()
        sample_x, sample_y = next(iter(test_loader))
        sample_x = sample_x.to(device).float()
        sample_y = sample_y.to(device).float()
        sample_pred, interp = model(sample_x, return_attention=True)

        wavelengths = interp["wavelength_bins_m"].detach().cpu().numpy()
        global_importance = interp["global_spectral_importance"].detach().cpu().numpy()
        channel_importance = interp["spectral_weights"].detach().cpu().numpy()
        var_contrib = interp["var_contributions"].detach().cpu().numpy()
        gains = interp["spectral_gains"].detach().cpu().numpy()
        phases = interp["phases"].detach().cpu().numpy()

        np.savez(
            output_dir / "interpretability_outputs.npz",
            wavelengths_m=wavelengths,
            global_importance=global_importance,
            channel_importance=channel_importance,
            var_contributions=var_contrib,
            spectral_gains=gains,
            phases=phases,
        )

        seq_len = int(config["data"]["seq_len"])
        delta_s = float(config["data"]["delta_s"])
        distance = np.arange(seq_len) * delta_s

        y_true = sample_y[0, 0].detach().cpu().numpy()
        y_pred = sample_pred[0, 0].detach().cpu().numpy()
        inputs = sample_x[0].detach().cpu().numpy()

        fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        for idx, name in enumerate(feature_display_names):
            axes[0].plot(distance, inputs[idx], linewidth=1.0, label=name)
        axes[0].set_ylabel("Track irregularity")
        axes[0].legend(ncol=4, fontsize=8)
        axes[0].grid(True, linestyle="--", alpha=0.3)
        axes[1].plot(distance, y_true, label="Measured", linewidth=1.2)
        axes[1].plot(distance, y_pred, label="Predicted", linewidth=1.2, linestyle="--")
        axes[1].set_ylabel(target_display_name)
        axes[1].legend()
        axes[1].grid(True, linestyle="--", alpha=0.3)
        for idx, name in enumerate(feature_display_names):
            axes[2].plot(distance, var_contrib[0, :, idx], linewidth=1.0, label=name)
        axes[2].set_xlabel("Distance (m)")
        axes[2].set_ylabel("Variable contribution")
        axes[2].legend(ncol=4, fontsize=8)
        axes[2].grid(True, linestyle="--", alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_dir / "fit_and_variable_contribution.png", dpi=300)
        plt.close(fig)

        w_min = float(config["evaluation"]["wavelength_min"])
        w_max = float(config["evaluation"]["wavelength_max"])
        mask = (wavelengths >= w_min) & (wavelengths <= w_max)
        order = np.argsort(wavelengths[mask])
        w_plot = wavelengths[mask][order]
        imp_plot = global_importance[mask][order]

        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(w_plot, imp_plot, linewidth=1.6)
        topk = min(int(config["model"].get("topk", 10)), len(global_importance))
        top_idx = np.argsort(global_importance)[-topk:][::-1]
        for idx in top_idx:
            if w_min <= wavelengths[idx] <= w_max:
                ax.axvline(wavelengths[idx], linestyle="--", alpha=0.35)
                ax.text(wavelengths[idx], global_importance[idx], f"{wavelengths[idx]:.2f}m", fontsize=8)
        ax.set_xscale("log")
        ax.set_xlabel("Wavelength (m)")
        ax.set_ylabel("Global spectral importance")
        ax.set_title("Sensitive wavelength explanation")
        ax.grid(True, linestyle="--", alpha=0.35)
        fig.tight_layout()
        fig.savefig(fig_dir / "global_sensitive_wavelengths.png", dpi=300)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 4.5))
        for idx, name in enumerate(feature_display_names):
            ax.plot(w_plot, channel_importance[idx, mask][order], linewidth=1.2, label=name)
        ax.set_xscale("log")
        ax.set_xlabel("Wavelength (m)")
        ax.set_ylabel("Channel spectral weight")
        ax.set_title("Channel-wise wavelength sensitivity")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / "channel_sensitive_wavelengths.png", dpi=300)
        plt.close(fig)

        attn = interp["attn_matrix"]
        if attn is not None:
            attn_map = attn[0].mean(dim=0).detach().cpu().numpy()
            fig, ax = plt.subplots(figsize=(6, 5))
            im = ax.imshow(
                attn_map,
                origin="lower",
                aspect="auto",
                extent=[distance[0], distance[-1], distance[0], distance[-1]],
                cmap="viridis",
            )
            ax.set_xlabel("Key distance (m)")
            ax.set_ylabel("Query distance (m)")
            ax.set_title("First-layer self-attention map")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            fig.tight_layout()
            fig.savefig(fig_dir / "attention_map.png", dpi=300)
            plt.close(fig)

        print("\n[Explain] Top sensitive wavelengths:")
        for rank, idx in enumerate(top_idx, start=1):
            print(f"  {rank:02d}. lambda={wavelengths[idx]:.4f} m, weight={global_importance[idx]:.6f}")

    build_explanation()
    elapsed = time.time() - start_time
    print(f"\n[Done] 输出目录: {output_dir}")
    print(f"       用时: {elapsed / 60:.2f} min")


if __name__ == "__main__":
    _run_project_training()
    raise SystemExit(0)

import os
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt


# 如果你的模型代码和本脚本在同一个文件中，可以删除这一行 import
try:
    from model import SSTE_VTI_Regressor, TimeFrequencyRegressionLoss
except ImportError:
    from new_model.model import SSTE_VTI_Regressor, TimeFrequencyRegressionLoss


# ============================================================
# 1. Basic Utilities
# ============================================================

def set_seed(seed: int = 42) -> None:
    """
    固定随机种子，方便复现实验。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: Union[str, Path]) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def to_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()


def unpack_batch(batch, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    兼容两种 dataloader 输出:
        1. (x, y)
        2. {"x": x, "y": y}
    """
    if isinstance(batch, dict):
        x = batch["x"]
        y = batch["y"]
    else:
        x, y = batch[:2]

    x = x.to(device, non_blocking=True).float()
    y = y.to(device, non_blocking=True).float()

    return x, y


# ============================================================
# 2. Dataset Demo
# ============================================================

class VTIDataset(Dataset):
    """
    Vehicle-Track Interaction Dataset Demo.

    输入:
        x_array: [N, C, L]
            C 可以是左轨高低、右轨高低、其他垂向相关轨道特征。
        y_array: [N, out_channels, L]
            例如车体垂向加速度。

    注意:
        如果你的数据已经标准化，可以把 normalize=False。
        如果要标准化，建议只用训练集计算 mean/std，然后传给验证集和测试集。
    """
    def __init__(
        self,
        x_array: Union[np.ndarray, torch.Tensor],
        y_array: Union[np.ndarray, torch.Tensor],
        normalize: bool = False,
        x_mean: Optional[np.ndarray] = None,
        x_std: Optional[np.ndarray] = None,
        y_mean: Optional[np.ndarray] = None,
        y_std: Optional[np.ndarray] = None,
        eps: float = 1e-8,
    ):
        super().__init__()

        if isinstance(x_array, np.ndarray):
            x_array = torch.from_numpy(x_array)
        if isinstance(y_array, np.ndarray):
            y_array = torch.from_numpy(y_array)

        self.x = x_array.float()
        self.y = y_array.float()

        if self.x.dim() != 3:
            raise ValueError(f"x should be [N, C, L], got {self.x.shape}.")
        if self.y.dim() != 3:
            raise ValueError(f"y should be [N, out_channels, L], got {self.y.shape}.")
        if self.x.size(0) != self.y.size(0):
            raise ValueError("x and y should have the same number of samples.")
        if self.x.size(-1) != self.y.size(-1):
            raise ValueError("x and y should have the same sequence length.")

        self.normalize = normalize
        self.eps = eps

        if normalize:
            if x_mean is None:
                x_mean = self.x.mean(dim=(0, 2), keepdim=True).numpy()
            if x_std is None:
                x_std = self.x.std(dim=(0, 2), keepdim=True).numpy()
            if y_mean is None:
                y_mean = self.y.mean(dim=(0, 2), keepdim=True).numpy()
            if y_std is None:
                y_std = self.y.std(dim=(0, 2), keepdim=True).numpy()

            self.x_mean = torch.from_numpy(x_mean).float()
            self.x_std = torch.from_numpy(x_std).float()
            self.y_mean = torch.from_numpy(y_mean).float()
            self.y_std = torch.from_numpy(y_std).float()

            self.x = (self.x - self.x_mean) / (self.x_std + eps)
            self.y = (self.y - self.y_mean) / (self.y_std + eps)
        else:
            self.x_mean = None
            self.x_std = None
            self.y_mean = None
            self.y_std = None

    def __len__(self) -> int:
        return self.x.size(0)

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx]


# ============================================================
# 3. Metrics
# ============================================================

@torch.no_grad()
def regression_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-8,
) -> Dict[str, float]:
    """
    pred, target: [B, out_channels, L]
    """
    err = pred - target

    mse = torch.mean(err ** 2)
    rmse = torch.sqrt(mse + eps)
    mae = torch.mean(torch.abs(err))
    maxae = torch.max(torch.abs(err))

    ss_res = torch.sum((pred - target) ** 2)
    ss_tot = torch.sum((target - target.mean()) ** 2)
    r2 = 1.0 - ss_res / (ss_tot + eps)

    return {
        "rmse": rmse.item(),
        "mae": mae.item(),
        "maxae": maxae.item(),
        "r2": r2.item(),
    }


@torch.no_grad()
def psd_correlation(
    pred: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-8,
) -> float:
    """
    频域 PSD 相关性。

    pred, target:
        [B, out_channels, L]

    返回:
        所有 batch 和 output channel 的平均 PSD correlation。
    """
    pred_fft = torch.fft.rfft(pred, dim=-1)
    target_fft = torch.fft.rfft(target, dim=-1)

    pred_psd = torch.abs(pred_fft) ** 2
    target_psd = torch.abs(target_fft) ** 2

    # 去掉 DC 分量，避免均值主导频域相关性
    pred_psd = pred_psd[..., 1:]
    target_psd = target_psd[..., 1:]

    pred_centered = pred_psd - pred_psd.mean(dim=-1, keepdim=True)
    target_centered = target_psd - target_psd.mean(dim=-1, keepdim=True)

    numerator = torch.sum(pred_centered * target_centered, dim=-1)
    denominator = torch.sqrt(
        torch.sum(pred_centered ** 2, dim=-1)
        * torch.sum(target_centered ** 2, dim=-1)
        + eps
    )

    corr = numerator / denominator

    return corr.mean().item()


# ============================================================
# 4. Spectral Interpretation Collection
# ============================================================

@torch.no_grad()
def collect_validation_spectral_importance(
    model: SSTE_VTI_Regressor,
    data_loader: DataLoader,
    device: torch.device,
    max_batches: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """
    在验证集上收集敏感波长解释。

    输出内容:
        wavelength_bins_m:
            [K-1]
        spatial_freq_bins_cycle_per_m:
            [K-1]
        global_importance:
            [K-1]
            验证集平均后的全局敏感波长权重。
        channel_importance:
            [C, K-1]
            每个输入变量的敏感波长权重。
    """
    model.eval()

    global_accum = None
    channel_accum = None
    num_batches = 0

    wavelength_bins_m = None
    spatial_freq_bins_cycle_per_m = None

    for batch_idx, batch in enumerate(data_loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        x, y = unpack_batch(batch, device)

        _, interp = model(x, return_attention=False)

        # [B, C, K-1]
        sample_imp = interp["sample_spectral_importance"]

        # [C]
        mean_var_contrib = interp["mean_var_contributions"]

        # batch-level global importance: [K-1]
        batch_global = (
            sample_imp * mean_var_contrib.view(1, -1, 1)
        ).sum(dim=1).mean(dim=0)

        # channel-level importance: [C, K-1]
        batch_channel = sample_imp.mean(dim=0)

        batch_global = batch_global.detach().cpu()
        batch_channel = batch_channel.detach().cpu()

        if global_accum is None:
            global_accum = torch.zeros_like(batch_global)
            channel_accum = torch.zeros_like(batch_channel)

            wavelength_bins_m = interp["wavelength_bins_m"].detach().cpu()
            spatial_freq_bins_cycle_per_m = (
                interp["spatial_freq_bins_cycle_per_m"].detach().cpu()
            )

        global_accum += batch_global
        channel_accum += batch_channel
        num_batches += 1

    if num_batches == 0:
        raise RuntimeError("No batch was collected from validation loader.")

    global_importance = global_accum / num_batches
    channel_importance = channel_accum / num_batches

    global_importance = global_importance / (global_importance.sum() + 1e-12)
    channel_importance = channel_importance / (
        channel_importance.sum(dim=-1, keepdim=True) + 1e-12
    )

    return {
        "wavelength_bins_m": wavelength_bins_m.numpy(),
        "spatial_freq_bins_cycle_per_m": spatial_freq_bins_cycle_per_m.numpy(),
        "global_importance": global_importance.numpy(),
        "channel_importance": channel_importance.numpy(),
    }


# ============================================================
# 5. Plotting Functions
# ============================================================

def _select_wavelength_range(
    wavelengths: np.ndarray,
    importance: np.ndarray,
    wavelength_min: Optional[float] = None,
    wavelength_max: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    根据波长范围筛选并排序。

    wavelengths:
        [K]
    importance:
        [K] or [C, K]

    返回:
        selected_wavelengths
        selected_importance
        selected_original_indices
    """
    wavelengths = np.asarray(wavelengths)

    mask = np.ones_like(wavelengths, dtype=bool)

    if wavelength_min is not None:
        mask &= wavelengths >= wavelength_min
    if wavelength_max is not None:
        mask &= wavelengths <= wavelength_max

    original_indices = np.where(mask)[0]
    sort_order = np.argsort(wavelengths[mask])

    selected_indices = original_indices[sort_order]
    selected_wavelengths = wavelengths[selected_indices]

    if importance.ndim == 1:
        selected_importance = importance[selected_indices]
    else:
        selected_importance = importance[:, selected_indices]

    return selected_wavelengths, selected_importance, selected_indices


def plot_global_spectral_importance(
    wavelengths: np.ndarray,
    importance: np.ndarray,
    save_path: Union[str, Path],
    title: str = "Global sensitive wavelength spectrum",
    topk: int = 8,
    wavelength_min: Optional[float] = 1.0,
    wavelength_max: Optional[float] = 200.0,
) -> None:
    """
    绘制全局敏感波长分布图。

    x轴:
        wavelength λ, 单位 m
    y轴:
        normalized spectral importance
    """
    save_path = Path(save_path)

    w_plot, imp_plot, original_indices = _select_wavelength_range(
        wavelengths,
        importance,
        wavelength_min=wavelength_min,
        wavelength_max=wavelength_max,
    )

    if len(w_plot) == 0:
        raise ValueError("No wavelength bin is left after wavelength range filtering.")

    fig, ax = plt.subplots(figsize=(8, 4.5))

    ax.plot(w_plot, imp_plot, linewidth=1.6)

    ax.set_xscale("log")
    ax.set_xlabel("Wavelength λ (m)")
    ax.set_ylabel("Normalized spectral importance")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.4)

    topk = min(topk, len(imp_plot))
    top_local = np.argsort(imp_plot)[-topk:][::-1]

    for idx in top_local:
        wl = w_plot[idx]
        val = imp_plot[idx]
        ax.axvline(wl, linestyle="--", alpha=0.4)
        ax.annotate(
            f"{wl:.2f} m",
            xy=(wl, val),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            rotation=45,
        )

    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_channel_spectral_importance(
    wavelengths: np.ndarray,
    channel_importance: np.ndarray,
    save_dir: Union[str, Path],
    channel_names: Optional[List[str]] = None,
    topk: int = 5,
    wavelength_min: Optional[float] = 1.0,
    wavelength_max: Optional[float] = 200.0,
) -> None:
    """
    分通道绘制敏感波长分布。

    channel_importance:
        [C, K]
    """
    save_dir = ensure_dir(save_dir)

    C = channel_importance.shape[0]

    if channel_names is None:
        channel_names = [f"Channel {i}" for i in range(C)]

    for c in range(C):
        save_path = save_dir / f"channel_{c}_spectral_importance.png"
        plot_global_spectral_importance(
            wavelengths=wavelengths,
            importance=channel_importance[c],
            save_path=save_path,
            title=f"Sensitive wavelength spectrum - {channel_names[c]}",
            topk=topk,
            wavelength_min=wavelength_min,
            wavelength_max=wavelength_max,
        )


def plot_spectral_evolution(
    spectral_history: List[Dict[str, np.ndarray]],
    save_path: Union[str, Path],
    wavelength_min: Optional[float] = 1.0,
    wavelength_max: Optional[float] = 200.0,
) -> None:
    """
    绘制训练过程中敏感波长谱的变化热力图。

    spectral_history 每个元素包含:
        {
            "epoch": epoch,
            "wavelength_bins_m": ...,
            "global_importance": ...
        }
    """
    save_path = Path(save_path)

    if len(spectral_history) < 2:
        return

    epochs = np.array([item["epoch"] for item in spectral_history])
    wavelengths = spectral_history[0]["wavelength_bins_m"]

    importance_stack = np.stack(
        [item["global_importance"] for item in spectral_history],
        axis=0,
    )  # [num_snapshots, K]

    w_plot, imp_plot, _ = _select_wavelength_range(
        wavelengths,
        importance_stack,
        wavelength_min=wavelength_min,
        wavelength_max=wavelength_max,
    )

    fig, ax = plt.subplots(figsize=(8, 4.8))

    mesh = ax.pcolormesh(
        w_plot,
        epochs,
        imp_plot,
        shading="auto",
    )

    ax.set_xscale("log")
    ax.set_xlabel("Wavelength λ (m)")
    ax.set_ylabel("Epoch")
    ax.set_title("Evolution of sensitive wavelength spectrum during training")
    ax.grid(False)

    cbar = fig.colorbar(mesh, ax=ax)
    cbar.set_label("Normalized spectral importance")

    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_prediction_sample(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    delta_s: float,
    save_path: Union[str, Path],
    sample_idx: int = 0,
    out_channel: int = 0,
    response_name: str = "Carbody vertical response",
) -> None:
    """
    绘制单个样本的预测曲线对比。

    y_true, y_pred:
        [B, out_channels, L]
    """
    save_path = Path(save_path)

    yt = to_numpy(y_true[sample_idx, out_channel])
    yp = to_numpy(y_pred[sample_idx, out_channel])

    L = yt.shape[-1]
    distance = np.arange(L) * delta_s

    fig, ax = plt.subplots(figsize=(9, 4.2))

    ax.plot(distance, yt, linewidth=1.2, label="Measured")
    ax.plot(distance, yp, linewidth=1.2, linestyle="--", label="Predicted")

    ax.set_xlabel("Distance (m)")
    ax.set_ylabel(response_name)
    ax.set_title("Measured vs predicted vehicle vertical dynamic response")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_prediction_error_sample(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    delta_s: float,
    save_path: Union[str, Path],
    sample_idx: int = 0,
    out_channel: int = 0,
) -> None:
    """
    绘制单个样本的预测误差曲线。
    """
    save_path = Path(save_path)

    yt = to_numpy(y_true[sample_idx, out_channel])
    yp = to_numpy(y_pred[sample_idx, out_channel])
    err = yp - yt

    L = yt.shape[-1]
    distance = np.arange(L) * delta_s

    fig, ax = plt.subplots(figsize=(9, 3.8))

    ax.plot(distance, err, linewidth=1.2)

    ax.set_xlabel("Distance (m)")
    ax.set_ylabel("Prediction error")
    ax.set_title("Prediction error along track distance")
    ax.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def moving_average_1d(x: np.ndarray, window: int = 25) -> np.ndarray:
    """
    对一维序列做简单移动平均。
    """
    if window <= 1:
        return x

    kernel = np.ones(window, dtype=np.float64) / window
    return np.convolve(x, kernel, mode="same")


def plot_variable_contribution(
    var_contributions: torch.Tensor,
    delta_s: float,
    save_path: Union[str, Path],
    sample_idx: int = 0,
    channel_names: Optional[List[str]] = None,
    smooth_window: int = 25,
) -> None:
    """
    绘制变量贡献权重沿线路距离的变化。

    var_contributions:
        [B, L, C]
    """
    save_path = Path(save_path)

    contrib = to_numpy(var_contributions[sample_idx])  # [L, C]
    L, C = contrib.shape
    distance = np.arange(L) * delta_s

    if channel_names is None:
        channel_names = [f"Channel {i}" for i in range(C)]

    fig, ax = plt.subplots(figsize=(9, 4.2))

    for c in range(C):
        curve = moving_average_1d(contrib[:, c], window=smooth_window)
        ax.plot(distance, curve, linewidth=1.2, label=channel_names[c])

    ax.set_xlabel("Distance (m)")
    ax.set_ylabel("Variable contribution weight")
    ax.set_title("Dynamic contribution of input variables")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_attention_map(
    attn_matrix: Optional[torch.Tensor],
    delta_s: float,
    save_path: Union[str, Path],
    sample_idx: int = 0,
    max_points: int = 400,
) -> None:
    """
    绘制第一层 Transformer 的空间注意力图。

    attn_matrix:
        [B, n_heads, L, L]

    注意:
        这个图解释的是空间位置依赖，不是敏感波长。
        敏感波长解释应以 spectral_importance 为准。
    """
    save_path = Path(save_path)

    if attn_matrix is None:
        print("Attention matrix is None. Skip attention map plotting.")
        return

    A = attn_matrix[sample_idx].mean(dim=0)  # [L, L]
    A = to_numpy(A)

    L = A.shape[0]
    stride = max(1, L // max_points)

    A_small = A[::stride, ::stride]
    dist_small = np.arange(0, L, stride) * delta_s

    fig, ax = plt.subplots(figsize=(6.2, 5.2))

    im = ax.imshow(
        A_small,
        origin="lower",
        aspect="auto",
        extent=[
            dist_small[0],
            dist_small[-1],
            dist_small[0],
            dist_small[-1],
        ],
    )

    ax.set_xlabel("Key position distance (m)")
    ax.set_ylabel("Query position distance (m)")
    ax.set_title("Spatial attention map of the first Transformer layer")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Attention weight")

    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


# ============================================================
# 6. Training and Validation Loops
# ============================================================

def train_one_epoch(
    model: SSTE_VTI_Regressor,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: TimeFrequencyRegressionLoss,
    device: torch.device,
    use_amp: bool = True,
    grad_clip: Optional[float] = 1.0,
) -> Dict[str, float]:
    model.train()

    amp_enabled = use_amp and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    total_loss = 0.0
    total_count = 0

    loss_sum_items = {}

    for batch in train_loader:
        x, y = unpack_batch(batch, device)
        batch_size = x.size(0)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=amp_enabled):
            # 训练阶段不返回 attention，节省显存
            pred, _ = model(x, return_attention=False)
            loss, loss_items = loss_fn(pred, y, model=model)

        scaler.scale(loss).backward()

        if grad_clip is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * batch_size
        total_count += batch_size

        for k, v in loss_items.items():
            loss_sum_items[k] = loss_sum_items.get(k, 0.0) + float(v.item()) * batch_size

    stats = {
        "train_loss": total_loss / max(total_count, 1),
    }

    for k, v in loss_sum_items.items():
        stats[f"train_{k}"] = v / max(total_count, 1)

    return stats


@torch.no_grad()
def validate_one_epoch(
    model: SSTE_VTI_Regressor,
    val_loader: DataLoader,
    loss_fn: TimeFrequencyRegressionLoss,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()

    total_loss = 0.0
    total_count = 0

    metric_sums = {
        "rmse": 0.0,
        "mae": 0.0,
        "maxae": 0.0,
        "r2": 0.0,
        "psd_corr": 0.0,
    }

    for batch in val_loader:
        x, y = unpack_batch(batch, device)
        batch_size = x.size(0)

        pred, _ = model(x, return_attention=False)

        loss, _ = loss_fn(pred, y, model=model)

        metrics = regression_metrics(pred, y)
        metrics["psd_corr"] = psd_correlation(pred, y)

        total_loss += loss.item() * batch_size
        total_count += batch_size

        for k in metric_sums:
            metric_sums[k] += metrics[k] * batch_size

    stats = {
        "val_loss": total_loss / max(total_count, 1),
    }

    for k, v in metric_sums.items():
        stats[f"val_{k}"] = v / max(total_count, 1)

    return stats


def train_sste_model(
    model: SSTE_VTI_Regressor,
    train_loader: DataLoader,
    val_loader: DataLoader,
    output_dir: Union[str, Path],
    device: torch.device,
    num_epochs: int = 100,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    plot_every: int = 10,
    delta_s: float = 0.25,
    wavelength_min: float = 1.0,
    wavelength_max: float = 200.0,
    use_amp: bool = True,
) -> Dict[str, List[Dict[str, float]]]:
    """
    主训练函数。

    每隔 plot_every 个 epoch:
        1. 在验证集上收集敏感波长分布；
        2. 绘制当前 epoch 的敏感波长谱；
        3. 更新并绘制敏感波长谱训练演化热力图。
    """
    output_dir = ensure_dir(output_dir)
    ckpt_dir = ensure_dir(output_dir / "checkpoints")
    fig_dir = ensure_dir(output_dir / "figures")
    spectral_dir = ensure_dir(fig_dir / "spectral_evolution")

    model = model.to(device)

    loss_fn = TimeFrequencyRegressionLoss(
        time_weight=1.0,
        freq_weight=0.1,
        diff_weight=0.05,
        peak_weight=0.05,
        spectral_reg_weight=1e-4,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=num_epochs,
    )

    logs = []
    spectral_history = []

    best_val_loss = float("inf")

    for epoch in range(1, num_epochs + 1):
        train_stats = train_one_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            use_amp=use_amp,
            grad_clip=1.0,
        )

        val_stats = validate_one_epoch(
            model=model,
            val_loader=val_loader,
            loss_fn=loss_fn,
            device=device,
        )

        scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]

        epoch_log = {
            "epoch": epoch,
            "lr": current_lr,
            **train_stats,
            **val_stats,
        }

        logs.append(epoch_log)

        print(
            f"[Epoch {epoch:03d}/{num_epochs}] "
            f"lr={current_lr:.3e} | "
            f"train_loss={epoch_log['train_loss']:.6f} | "
            f"val_loss={epoch_log['val_loss']:.6f} | "
            f"val_rmse={epoch_log['val_rmse']:.6f} | "
            f"val_mae={epoch_log['val_mae']:.6f} | "
            f"val_psd_corr={epoch_log['val_psd_corr']:.4f}"
        )

        # 保存最优模型
        if epoch_log["val_loss"] < best_val_loss:
            best_val_loss = epoch_log["val_loss"]

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_loss": best_val_loss,
                    "logs": logs,
                },
                ckpt_dir / "best_model.pt",
            )

        # 保存最近模型
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": epoch_log["val_loss"],
                "logs": logs,
            },
            ckpt_dir / "last_model.pt",
        )

        # 每 10 个 epoch 绘制敏感波长谱
        if epoch % plot_every == 0:
            spectral_info = collect_validation_spectral_importance(
                model=model,
                data_loader=val_loader,
                device=device,
                max_batches=None,
            )

            spectral_info["epoch"] = epoch
            spectral_history.append(spectral_info)

            plot_global_spectral_importance(
                wavelengths=spectral_info["wavelength_bins_m"],
                importance=spectral_info["global_importance"],
                save_path=spectral_dir / f"global_spectral_importance_epoch_{epoch:04d}.png",
                title=f"Global sensitive wavelength spectrum - Epoch {epoch}",
                topk=8,
                wavelength_min=wavelength_min,
                wavelength_max=wavelength_max,
            )

            plot_spectral_evolution(
                spectral_history=spectral_history,
                save_path=spectral_dir / "sensitive_wavelength_evolution_heatmap.png",
                wavelength_min=wavelength_min,
                wavelength_max=wavelength_max,
            )

            np.savez(
                spectral_dir / f"spectral_info_epoch_{epoch:04d}.npz",
                wavelength_bins_m=spectral_info["wavelength_bins_m"],
                spatial_freq_bins_cycle_per_m=spectral_info["spatial_freq_bins_cycle_per_m"],
                global_importance=spectral_info["global_importance"],
                channel_importance=spectral_info["channel_importance"],
            )

    return {
        "logs": logs,
        "spectral_history": spectral_history,
    }


# ============================================================
# 7. Spectral Occlusion Test
# ============================================================

def fft_occlude_non_dc_bins(
    x: torch.Tensor,
    non_dc_indices: torch.Tensor,
    keep_only: bool = False,
) -> torch.Tensor:
    """
    基于 rFFT 的频段遮蔽实验。

    x:
        [B, C, L]

    non_dc_indices:
        [K_selected]
        注意这里是非直流频率的 index。
        即 interp["global_spectral_importance"] 中的 index。
        对应到 rFFT 的真实 bin 时需要 +1。

    keep_only:
        False:
            删除这些敏感频率bin。
        True:
            只保留这些频率bin和DC分量。
    """
    B, C, L = x.shape
    x_fft = torch.fft.rfft(x, dim=-1)  # [B, C, K]

    K = x_fft.size(-1)

    true_bin_indices = non_dc_indices.to(x.device).long() + 1
    true_bin_indices = true_bin_indices[
        (true_bin_indices >= 1) & (true_bin_indices < K)
    ]

    if keep_only:
        mask = torch.zeros(K, device=x.device, dtype=x_fft.real.dtype)
        mask[0] = 1.0
        mask[true_bin_indices] = 1.0
        x_fft = x_fft * mask.view(1, 1, -1)
    else:
        x_fft[:, :, true_bin_indices] = 0.0

    x_out = torch.fft.irfft(x_fft, n=L, dim=-1)

    return x_out


@torch.no_grad()
def run_occlusion_sensitivity_test(
    model: SSTE_VTI_Regressor,
    val_loader: DataLoader,
    device: torch.device,
    topk: int = 8,
) -> Dict[str, object]:
    """
    频段遮蔽实验。

    目的:
        验证模型提取的敏感波长是否真的对预测有功能意义。

    对比:
        1. baseline: 原始输入；
        2. sensitive_removed: 移除 top-k 敏感频段；
        3. nonsensitive_removed: 移除 bottom-k 非敏感频段。

    若敏感频段被移除后 RMSE/PSD correlation 显著恶化，
    则说明该频段具有功能解释意义。
    """
    model.eval()

    batch = next(iter(val_loader))
    x, y = unpack_batch(batch, device)

    pred_base, interp = model(x, return_attention=False)

    global_importance = interp["global_spectral_importance"]  # [K-1]

    topk = min(topk, global_importance.numel())

    top_indices = torch.topk(global_importance, k=topk, largest=True).indices
    bottom_indices = torch.topk(global_importance, k=topk, largest=False).indices

    x_sensitive_removed = fft_occlude_non_dc_bins(
        x,
        non_dc_indices=top_indices,
        keep_only=False,
    )

    x_nonsensitive_removed = fft_occlude_non_dc_bins(
        x,
        non_dc_indices=bottom_indices,
        keep_only=False,
    )

    pred_sensitive_removed, _ = model(x_sensitive_removed, return_attention=False)
    pred_nonsensitive_removed, _ = model(x_nonsensitive_removed, return_attention=False)

    base_metrics = regression_metrics(pred_base, y)
    base_metrics["psd_corr"] = psd_correlation(pred_base, y)

    sensitive_removed_metrics = regression_metrics(pred_sensitive_removed, y)
    sensitive_removed_metrics["psd_corr"] = psd_correlation(pred_sensitive_removed, y)

    nonsensitive_removed_metrics = regression_metrics(pred_nonsensitive_removed, y)
    nonsensitive_removed_metrics["psd_corr"] = psd_correlation(pred_nonsensitive_removed, y)

    result = {
        "x": x,
        "y": y,
        "pred_base": pred_base,
        "pred_sensitive_removed": pred_sensitive_removed,
        "pred_nonsensitive_removed": pred_nonsensitive_removed,
        "top_indices": top_indices,
        "bottom_indices": bottom_indices,
        "wavelength_bins_m": interp["wavelength_bins_m"],
        "global_importance": global_importance,
        "metrics": {
            "baseline": base_metrics,
            "sensitive_removed": sensitive_removed_metrics,
            "nonsensitive_removed": nonsensitive_removed_metrics,
        },
    }

    return result


def plot_occlusion_prediction_sample(
    occlusion_result: Dict[str, object],
    delta_s: float,
    save_path: Union[str, Path],
    sample_idx: int = 0,
    out_channel: int = 0,
    response_name: str = "Carbody vertical response",
) -> None:
    """
    绘制频段遮蔽后的预测曲线对比。
    """
    save_path = Path(save_path)

    y = occlusion_result["y"]
    pred_base = occlusion_result["pred_base"]
    pred_sensitive_removed = occlusion_result["pred_sensitive_removed"]
    pred_nonsensitive_removed = occlusion_result["pred_nonsensitive_removed"]

    yt = to_numpy(y[sample_idx, out_channel])
    yp_base = to_numpy(pred_base[sample_idx, out_channel])
    yp_sensitive_removed = to_numpy(pred_sensitive_removed[sample_idx, out_channel])
    yp_nonsensitive_removed = to_numpy(pred_nonsensitive_removed[sample_idx, out_channel])

    L = yt.shape[-1]
    distance = np.arange(L) * delta_s

    fig, ax = plt.subplots(figsize=(9, 4.5))

    ax.plot(distance, yt, linewidth=1.2, label="Measured")
    ax.plot(distance, yp_base, linewidth=1.2, linestyle="--", label="Original prediction")
    ax.plot(
        distance,
        yp_sensitive_removed,
        linewidth=1.2,
        linestyle=":",
        label="Prediction after removing sensitive bands",
    )
    ax.plot(
        distance,
        yp_nonsensitive_removed,
        linewidth=1.2,
        linestyle="-.",
        label="Prediction after removing non-sensitive bands",
    )

    ax.set_xlabel("Distance (m)")
    ax.set_ylabel(response_name)
    ax.set_title("Spectral occlusion validation")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


# ============================================================
# 8. Final Explanation Analysis
# ============================================================

@torch.no_grad()
def explain_trained_model(
    model: SSTE_VTI_Regressor,
    val_loader: DataLoader,
    output_dir: Union[str, Path],
    device: torch.device,
    delta_s: float = 0.25,
    channel_names: Optional[List[str]] = None,
    response_name: str = "Carbody vertical response",
    wavelength_min: float = 1.0,
    wavelength_max: float = 200.0,
    checkpoint_path: Optional[Union[str, Path]] = None,
    sample_idx: int = 0,
) -> Dict[str, object]:
    """
    训练完成后的解释分析。

    输出图包括:
        1. final_global_spectral_importance.png
        2. channel-wise spectral importance
        3. prediction_sample.png
        4. prediction_error_sample.png
        5. variable_contribution_sample.png
        6. spatial_attention_map.png
        7. spectral_occlusion_prediction.png
    """
    output_dir = ensure_dir(output_dir)
    fig_dir = ensure_dir(output_dir / "explanation_figures")
    channel_fig_dir = ensure_dir(fig_dir / "channel_spectral_importance")

    model = model.to(device)

    if checkpoint_path is not None:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded checkpoint from: {checkpoint_path}")

    model.eval()

    # ------------------------------------------------------------
    # 1. 全验证集敏感波长分布
    # ------------------------------------------------------------
    spectral_info = collect_validation_spectral_importance(
        model=model,
        data_loader=val_loader,
        device=device,
        max_batches=None,
    )

    plot_global_spectral_importance(
        wavelengths=spectral_info["wavelength_bins_m"],
        importance=spectral_info["global_importance"],
        save_path=fig_dir / "final_global_spectral_importance.png",
        title="Final global sensitive wavelength spectrum",
        topk=10,
        wavelength_min=wavelength_min,
        wavelength_max=wavelength_max,
    )

    plot_channel_spectral_importance(
        wavelengths=spectral_info["wavelength_bins_m"],
        channel_importance=spectral_info["channel_importance"],
        save_dir=channel_fig_dir,
        channel_names=channel_names,
        topk=6,
        wavelength_min=wavelength_min,
        wavelength_max=wavelength_max,
    )

    np.savez(
        fig_dir / "final_spectral_info.npz",
        wavelength_bins_m=spectral_info["wavelength_bins_m"],
        spatial_freq_bins_cycle_per_m=spectral_info["spatial_freq_bins_cycle_per_m"],
        global_importance=spectral_info["global_importance"],
        channel_importance=spectral_info["channel_importance"],
    )

    # ------------------------------------------------------------
    # 2. 单batch预测与attention解释
    # ------------------------------------------------------------
    batch = next(iter(val_loader))
    x, y = unpack_batch(batch, device)

    # 解释阶段打开 return_attention
    pred, interp = model(x, return_attention=True)

    plot_prediction_sample(
        y_true=y,
        y_pred=pred,
        delta_s=delta_s,
        save_path=fig_dir / "prediction_sample.png",
        sample_idx=sample_idx,
        out_channel=0,
        response_name=response_name,
    )

    plot_prediction_error_sample(
        y_true=y,
        y_pred=pred,
        delta_s=delta_s,
        save_path=fig_dir / "prediction_error_sample.png",
        sample_idx=sample_idx,
        out_channel=0,
    )

    plot_variable_contribution(
        var_contributions=interp["var_contributions"],
        delta_s=delta_s,
        save_path=fig_dir / "variable_contribution_sample.png",
        sample_idx=sample_idx,
        channel_names=channel_names,
        smooth_window=25,
    )

    plot_attention_map(
        attn_matrix=interp["attn_matrix"],
        delta_s=delta_s,
        save_path=fig_dir / "spatial_attention_map.png",
        sample_idx=sample_idx,
        max_points=400,
    )

    # ------------------------------------------------------------
    # 3. 频段遮蔽实验
    # ------------------------------------------------------------
    occlusion_result = run_occlusion_sensitivity_test(
        model=model,
        val_loader=val_loader,
        device=device,
        topk=8,
    )

    plot_occlusion_prediction_sample(
        occlusion_result=occlusion_result,
        delta_s=delta_s,
        save_path=fig_dir / "spectral_occlusion_prediction.png",
        sample_idx=sample_idx,
        out_channel=0,
        response_name=response_name,
    )

    print("\nSpectral occlusion metrics:")
    for name, metrics in occlusion_result["metrics"].items():
        print(f"  {name}:")
        for k, v in metrics.items():
            print(f"    {k}: {v:.6f}")

    # ------------------------------------------------------------
    # 4. 打印 top-k 敏感波长
    # ------------------------------------------------------------
    wavelengths = spectral_info["wavelength_bins_m"]
    importance = spectral_info["global_importance"]

    topk = min(10, len(importance))
    top_indices = np.argsort(importance)[-topk:][::-1]

    print("\nTop sensitive wavelengths from validation set:")
    for rank, idx in enumerate(top_indices, start=1):
        wl = wavelengths[idx]
        weight = importance[idx]
        print(f"  Rank {rank:02d}: λ = {wl:.4f} m, importance = {weight:.6f}")

    return {
        "spectral_info": spectral_info,
        "single_batch_interp": interp,
        "occlusion_result": occlusion_result,
    }


# ============================================================
# 9. Main Demo
# ============================================================

def main_demo():
    """
    这个 main_demo 展示完整调用流程。

    你实际使用时，只需要把 x_train, y_train, x_val, y_val
    替换成自己的数据即可。

    数据形状要求:
        x_train: [N_train, C, L]
        y_train: [N_train, out_channels, L]
        x_val:   [N_val, C, L]
        y_val:   [N_val, out_channels, L]
    """
    set_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------
    # 这里用随机数据占位。
    # 实际使用时替换成你的真实轨道-车辆响应数据。
    # ------------------------------------------------------------
    N_train = 128
    N_val = 32
    in_channels = 4
    out_channels = 1
    seq_len = 2048
    delta_s = 0.25

    x_train = np.random.randn(N_train, in_channels, seq_len).astype(np.float32)
    y_train = np.random.randn(N_train, out_channels, seq_len).astype(np.float32)

    x_val = np.random.randn(N_val, in_channels, seq_len).astype(np.float32)
    y_val = np.random.randn(N_val, out_channels, seq_len).astype(np.float32)

    # ------------------------------------------------------------
    # 建议实际训练时打开 normalize。
    # 注意验证集必须使用训练集统计量。
    # ------------------------------------------------------------
    normalize = True

    train_dataset = VTIDataset(
        x_train,
        y_train,
        normalize=normalize,
    )

    val_dataset = VTIDataset(
        x_val,
        y_val,
        normalize=normalize,
        x_mean=train_dataset.x_mean.numpy() if train_dataset.x_mean is not None else None,
        x_std=train_dataset.x_std.numpy() if train_dataset.x_std is not None else None,
        y_mean=train_dataset.y_mean.numpy() if train_dataset.y_mean is not None else None,
        y_std=train_dataset.y_std.numpy() if train_dataset.y_std is not None else None,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=8,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        drop_last=False,
    )

    # ------------------------------------------------------------
    # 模型配置
    # ------------------------------------------------------------
    config = {
        "in_channels": in_channels,
        "out_channels": out_channels,
        "d_model": 64,
        "n_heads": 4,
        "num_layers": 2,
        "dropout": 0.1,

        "topk": 8,
        "max_gain_deviation": 0.5,
        "learn_phase": True,
        "max_phase_rad": math.pi / 4,
        "spectral_temperature": 1.0,
    }

    model = SSTE_VTI_Regressor(
        config=config,
        seq_len=seq_len,
        delta_s=delta_s,
    )

    output_dir = Path("./sste_experiment_outputs")

    # ------------------------------------------------------------
    # 训练
    # ------------------------------------------------------------
    train_sste_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        output_dir=output_dir,
        device=device,
        num_epochs=100,
        lr=1e-3,
        weight_decay=1e-4,
        plot_every=10,
        delta_s=delta_s,
        wavelength_min=1.0,
        wavelength_max=200.0,
        use_amp=True,
    )

    # ------------------------------------------------------------
    # 解释分析
    # ------------------------------------------------------------
    channel_names = [
        "Left vertical irregularity",
        "Right vertical irregularity",
        "Feature 3",
        "Feature 4",
    ]

    explain_trained_model(
        model=model,
        val_loader=val_loader,
        output_dir=output_dir,
        device=device,
        delta_s=delta_s,
        channel_names=channel_names,
        response_name="Carbody vertical acceleration",
        wavelength_min=1.0,
        wavelength_max=200.0,
        checkpoint_path=output_dir / "checkpoints" / "best_model.pt",
        sample_idx=0,
    )


if __name__ == "__main__":
    main_demo()
