import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from deepfake_detector.dataset import CLASS_NAMES, get_data_loaders
from deepfake_detector.evaluate import (
    bootstrap_intervals,
    compute_metrics,
    fit_temperature,
    format_metrics,
    predict,
    sample_paths,
    save_report,
    to_probs,
)
from deepfake_detector.model import DEFAULT_CHECKPOINT, TRAINABLE, DeepfakeDetector, load_checkpoint, save_checkpoint
from deepfake_detector.transforms import AUGMENTATIONS


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, desc):
    model.train()
    running_loss = 0.0
    use_amp = device.type == "cuda"
    with tqdm(loader, desc=desc) as pbar:
        for images, labels in pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).float().unsqueeze(1)
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(images), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * images.size(0)
            pbar.set_postfix(loss=f"{loss.item():.4f}")
    return running_loss / len(loader.dataset)


def train_model(
    data_dir,
    num_epochs=10,
    batch_size=32,
    head_lr=1e-3,
    backbone_lr=1e-4,
    patience=3,
    trainable="layer4",
    augment="full",
    train_subset=None,
    num_workers=2,
    seed=0,
    checkpoint_path=DEFAULT_CHECKPOINT,
    out_dir=Path("results"),
):
    """Train, keep the checkpoint with the lowest validation loss, calibrate it on the validation split,
    then score the test split once."""
    config = {
        "epochs": num_epochs,
        "batch_size": batch_size,
        "head_lr": head_lr,
        "backbone_lr": backbone_lr,
        "trainable": trainable,
        "augment": augment,
        "train_subset": train_subset,
        "seed": seed,
    }
    out_dir, checkpoint_path = Path(out_dir), Path(checkpoint_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    loaders = get_data_loaders(
        data_dir, batch_size=batch_size, num_workers=num_workers, seed=seed, augment=augment, train_subset=train_subset
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = DeepfakeDetector(pretrained=True, trainable=trainable).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.param_groups(head_lr=head_lr, backbone_lr=backbone_lr), weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    history = []
    best_loss, epochs_without_improvement = float("inf"), 0
    for epoch in range(1, num_epochs + 1):
        train_loss = train_one_epoch(
            model, loaders["train"], criterion, optimizer, scaler, device, f"Epoch {epoch}/{num_epochs} [train]"
        )
        scheduler.step()
        labels, logits, val_loss = predict(model, loaders["valid"], device, desc=f"Epoch {epoch}/{num_epochs} [valid]")
        val = compute_metrics(labels, to_probs(logits))
        history.append({"epoch": epoch, "train_loss": train_loss, "valid_loss": val_loss, **val})
        print(f"Epoch {epoch}: train loss {train_loss:.4f} | valid loss {val_loss:.4f} | {format_metrics(val)}")

        if val_loss < best_loss:
            best_loss, epochs_without_improvement = val_loss, 0
            save_checkpoint(model, CLASS_NAMES, checkpoint_path, config=config)
            print(f"Saved checkpoint to {checkpoint_path}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Stopping early: validation loss has not improved for {patience} epochs")
                break

    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    best_model, _ = load_checkpoint(checkpoint_path, device=device)
    labels, logits, _ = predict(best_model, loaders["valid"], device, desc="Calibrating")
    temperature = fit_temperature(labels, logits)
    save_checkpoint(best_model, CLASS_NAMES, checkpoint_path, temperature=temperature, config=config)
    print(f"Fitted temperature {temperature:.3f} on the validation split")

    # The test split is scored exactly once, with the checkpoint and temperature chosen on the validation split.
    labels, logits, _ = predict(best_model, loaders["test"], device, desc="Test")
    raw_probs, probs = to_probs(logits), to_probs(logits, temperature)
    test = {
        **compute_metrics(labels, probs),
        **bootstrap_intervals(labels, probs),
        "ece_uncalibrated": compute_metrics(labels, raw_probs)["ece"],
        "temperature": temperature,
        "config": config,
    }
    save_report(labels, probs, test, out_dir, uncalibrated_probs=raw_probs, paths=sample_paths(loaders["test"]))
    print(f"Test: {format_metrics(test)}")
    print(f"Report written to {out_dir}")
    return test


def main():
    parser = argparse.ArgumentParser(description="Fine-tune ResNet50 to tell real faces from generated ones.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument(
        "--patience", type=int, default=3, help="epochs without validation loss improvement before stopping"
    )
    parser.add_argument("--trainable", choices=tuple(TRAINABLE), default="layer4", help="which layers to fine-tune")
    parser.add_argument("--augment", choices=AUGMENTATIONS, default="full", help="training augmentation set")
    parser.add_argument("--train-subset", type=int, help="train on this many randomly chosen images")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    train_model(
        args.data_dir,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        head_lr=args.head_lr,
        backbone_lr=args.backbone_lr,
        patience=args.patience,
        trainable=args.trainable,
        augment=args.augment,
        train_subset=args.train_subset,
        num_workers=args.num_workers,
        seed=args.seed,
        checkpoint_path=args.checkpoint,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
