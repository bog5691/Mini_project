"""Train and evaluate one fold/seed from a config (SPEC Section 7).

Leakage guard: `fit` only ever receives the train and validation images. The
calibration and test images are used after training, for prediction only.
"""

from __future__ import annotations

import copy
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import timm
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from uncertainpv.data import (
    CellDataset,
    ElpvData,
    Split,
    check_split,
    normalisation_stats,
    resize_images,
    train_augmentation,
)
from uncertainpv.losses import compute_loss
from uncertainpv.metrics import DEFECTIVE_FROM, grading_metrics, nll, qwk
from uncertainpv.models import (
    build_model,
    coral_clip_rate,
    forward_with_dropout,
    outputs_to_level,
    outputs_to_probs,
)

EVAL_BATCH_SIZE = 64
MC_PASSES = 20  # MC-Dropout passes saved with each run, analysed in Phase 3


@dataclass(frozen=True)
class Config:
    """One experiment. Unknown or missing keys in the YAML files raise an error."""

    name: str
    backbone: str
    head: str
    pretrained: bool
    image_size: int
    dropout: float
    lr: float
    weight_decay: float
    epochs: int
    batch_size: int
    patience: int
    seeds: list[int]
    folds: list[int]
    balanced_sampler: bool = False  # E8 only. The default also covers older saved configs.


def load_config(path: Path) -> Config:
    """Read base.yaml from the same folder, then apply the experiment's overrides."""
    base = yaml.safe_load((path.parent / "base.yaml").read_text(encoding="utf-8"))
    overrides = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Config(**{**base, **overrides})


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch. GPU runs may still differ very slightly."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.inference_mode()
def predict(model: nn.Module, dataset: CellDataset, device: torch.device) -> np.ndarray:
    """Raw network outputs, shape (N, outputs), in dataset order."""
    model.eval()
    loader = DataLoader(dataset, batch_size=EVAL_BATCH_SIZE)
    return np.concatenate([model(x.to(device)).cpu().numpy() for x, _ in loader])


@torch.inference_mode()
def predict_mc_dropout(
    model: nn.Module, dataset: CellDataset, dropout: float, device: torch.device
) -> np.ndarray:
    """MC-Dropout outputs, shape (MC_PASSES, N, outputs)."""
    model.eval()
    loader = DataLoader(dataset, batch_size=EVAL_BATCH_SIZE)
    batches = [
        forward_with_dropout(model, x.to(device), dropout, MC_PASSES)[1].cpu().numpy()
        for x, _ in loader
    ]
    return np.concatenate(batches, axis=1)


def train_one_epoch(
    model: nn.Module,
    head: str,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
) -> float:
    """One pass over the training data. Returns the mean loss per cell."""
    model.train()
    use_amp = device.type == "cuda"
    total = 0.0
    for images, levels in loader:
        images, levels = images.to(device), levels.to(device)
        optimizer.zero_grad()
        with torch.autocast(device.type, enabled=use_amp):
            loss = compute_loss(head, model(images), levels)
        if not torch.isfinite(loss):
            raise RuntimeError("Training loss is not finite")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * len(levels)
    return total / len(loader.dataset)


def training_loader(train_set: CellDataset, config: Config, seed: int) -> DataLoader:
    """Shuffled training batches, or class-balanced ones with `balanced_sampler`.

    The balanced sampler draws with replacement: rare levels repeat, common ones are
    partly left out. An epoch keeps its length. Only training cells are resampled.
    """
    generator = torch.Generator().manual_seed(seed)
    if not config.balanced_sampler:
        return DataLoader(
            train_set, batch_size=config.batch_size, shuffle=True, generator=generator
        )
    weights = 1 / np.bincount(train_set.levels)[train_set.levels]
    sampler = WeightedRandomSampler(weights, len(train_set), generator=generator)
    return DataLoader(train_set, batch_size=config.batch_size, sampler=sampler)


def fit(
    model: nn.Module,
    train_set: CellDataset,
    val_set: CellDataset,
    config: Config,
    seed: int,
    device: torch.device,
) -> list[dict[str, float]]:
    """Train with early stopping on validation QWK, then restore the best weights."""
    loader = training_loader(train_set, config, seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    history: list[dict[str, float]] = []
    best_qwk, best_epoch, best_weights = -math.inf, 0, None
    for epoch in range(1, config.epochs + 1):
        loss = train_one_epoch(model, config.head, loader, optimizer, scaler, device)
        schedule.step()
        outputs = predict(model, val_set, device)
        val_qwk = qwk(val_set.levels, outputs_to_level(config.head, outputs))
        row = {"epoch": epoch, "train_loss": loss, "val_qwk": val_qwk}
        probs = outputs_to_probs(config.head, outputs)
        if probs is not None:
            row["val_nll"] = nll(val_set.levels, probs)  # logged as a check only
        history.append(row)
        print(f"  epoch {epoch:2d}  train loss {loss:.4f}  val QWK {val_qwk:.4f}", flush=True)

        if val_qwk > best_qwk:
            best_qwk, best_epoch = val_qwk, epoch
            best_weights = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= config.patience:
            break
    if best_weights is None:
        raise RuntimeError("Validation QWK was never a valid number")
    model.load_state_dict(best_weights)
    return history


def run_fold(
    config: Config,
    data: ElpvData,
    split: Split,
    seed: int,
    fold: int,
    out_dir: Path,
    train_seed: int | None = None,
    save_weights: bool = False,
) -> dict:
    """Train on one split and write config.yaml, preds.npz and metrics.json.

    `seed` and `fold` name the split. Training uses the same seed unless `train_seed`
    is given, which ensemble members need: same split, different training. The trained
    model itself is only kept with `save_weights` (weights.pt), for the final app model.
    """
    train_seed = seed if train_seed is None else train_seed
    check_split(split, len(data))
    set_seed(train_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start = time.perf_counter()

    images = resize_images(data.images, config.image_size)
    mean, std = normalisation_stats(images[split["train"]])

    def subset(part: str, augment=None) -> CellDataset:
        rows = split[part]
        return CellDataset(images[rows], data.levels[rows], mean, std, augment)

    model = build_model(
        config.backbone, config.head, config.dropout, config.pretrained
    ).to(device)
    history = fit(
        model, subset("train", train_augmentation(train_seed)), subset("val"), config, train_seed, device
    )

    arrays: dict[str, np.ndarray] = {}
    metrics: dict[str, dict[str, float]] = {}
    for part in ("val", "calib", "test"):
        true, dataset = data.levels[split[part]], subset(part)
        logits = predict(model, dataset, device)
        probs = outputs_to_probs(config.head, logits)
        arrays |= {f"{part}_ids": split[part], f"{part}_level": true, f"{part}_logits": logits}
        if probs is not None:
            arrays[f"{part}_probs"] = probs
            arrays[f"{part}_mc_logits"] = predict_mc_dropout(
                model, dataset, config.dropout, device
            )
        if part != "calib":  # calib is reserved for conformal calibration
            score = logits[:, 0] if probs is None else probs[:, DEFECTIVE_FROM:].sum(axis=1)
            metrics[part] = grading_metrics(
                true, outputs_to_level(config.head, logits), score
            )
            if config.head == "coral":
                metrics[part]["coral_clip_rate"] = coral_clip_rate(logits)

    result = {
        "name": config.name,
        "seed": seed,
        "train_seed": train_seed,
        "fold": fold,
        "split_sizes": {part: len(rows) for part, rows in split.items()},
        "norm_mean": mean,
        "norm_std": std,
        "best_epoch": max(history, key=lambda row: row["val_qwk"])["epoch"],
        "val": metrics["val"],
        "test": metrics["test"],
        "history": history,
        "seconds": time.perf_counter() - start,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "versions": {"torch": torch.__version__, "timm": timm.__version__},
        "pretrained_tag": model.pretrained_cfg.get("tag") if config.pretrained else None,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, out_dir / "config.yaml")
    np.savez_compressed(out_dir / "preds.npz", **arrays)
    if save_weights:
        weights = {name: value.cpu() for name, value in model.state_dict().items()}
        torch.save(weights, out_dir / "weights.pt")
    # Written last: its presence marks the run as complete.
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def save_config(config: Config, path: Path) -> None:
    path.write_text(yaml.safe_dump(asdict(config), sort_keys=False), encoding="utf-8")
