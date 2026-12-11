import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from tqdm import tqdm

from deepfake_detector.dataset import CLASS_NAMES, get_data_loaders
from deepfake_detector.model import DEFAULT_CHECKPOINT, load_checkpoint


@torch.no_grad()
def predict(model, loader, device, desc="Evaluating"):
    """Return (labels, logits, mean BCE loss) over the whole loader."""
    model.eval()
    labels, logits = [], []
    total_loss = 0.0
    for images, targets in tqdm(loader, desc=desc):
        images, targets = images.to(device), targets.to(device).float().unsqueeze(1)
        batch_logits = model(images).float()
        total_loss += F.binary_cross_entropy_with_logits(batch_logits, targets, reduction="sum").item()
        logits.append(batch_logits.flatten().cpu())
        labels.append(targets.flatten().cpu())
    labels = torch.cat(labels).int().numpy()
    logits = torch.cat(logits).numpy()
    return labels, logits, total_loss / len(labels)


def to_probs(logits, temperature=1.0):
    return 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=np.float64) / temperature))


def fit_temperature(labels, logits):
    """Temperature scaling: the single T > 0 that minimises validation log-loss of sigmoid(logits / T).

    Dividing by T keeps every prediction's ranking and its side of 0.5, so accuracy and ROC-AUC are
    unchanged; only how confident the probabilities are moves.
    """
    labels = np.asarray(labels, dtype=np.float64)
    logits = np.asarray(logits, dtype=np.float64)

    def nll(log_t):
        z = logits / np.exp(log_t)
        return np.mean(np.logaddexp(0, z) - labels * z)

    return float(np.exp(minimize_scalar(nll, bounds=(-4, 4), method="bounded").x))


def expected_calibration_error(labels, probs, n_bins=15):
    """Average gap between predicted P(fake) and the observed fraction of fakes, over equal-width bins."""
    labels, probs = np.asarray(labels), np.asarray(probs)
    bins = np.minimum((probs * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        in_bin = bins == b
        if in_bin.any():
            ece += in_bin.mean() * abs(probs[in_bin].mean() - labels[in_bin].mean())
    return float(ece)


def compute_metrics(labels, probs, threshold=0.5):
    preds = (probs >= threshold).astype(int)
    both_classes = len(np.unique(labels)) == 2
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "f1": f1_score(labels, preds, zero_division=0),
        "roc_auc": roc_auc_score(labels, probs) if both_classes else float("nan"),
        "ece": expected_calibration_error(labels, probs),
        "brier": brier_score_loss(labels, probs),
        "confusion_matrix": confusion_matrix(labels, preds, labels=[0, 1]).tolist(),
        "num_images": int(len(labels)),
    }


def bootstrap_intervals(labels, probs, n_boot=1000, seed=0, threshold=0.5):
    """95% percentile bootstrap intervals for accuracy and ROC-AUC, resampling test images."""
    labels, probs = np.asarray(labels), np.asarray(probs)
    rng = np.random.default_rng(seed)
    correct = (probs >= threshold).astype(int) == labels
    accuracies, aucs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(labels), len(labels))
        accuracies.append(correct[idx].mean())
        if len(np.unique(labels[idx])) == 2:
            aucs.append(roc_auc_score(labels[idx], probs[idx]))
    return {
        "accuracy_ci": [float(q) for q in np.percentile(accuracies, [2.5, 97.5])],
        "roc_auc_ci": [float(q) for q in np.percentile(aucs, [2.5, 97.5])] if aucs else [float("nan")] * 2,
    }


def sample_paths(loader):
    """Image paths in the order an unshuffled loader yields them."""
    return [path for path, _ in loader.dataset.samples]


def save_predictions(paths, labels, probs, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label", "prob_fake"])
        writer.writerows(zip(paths, (int(label) for label in labels), (f"{p:.6f}" for p in probs), strict=True))


def save_report(labels, probs, metrics, out_dir, uncalibrated_probs=None, paths=None):
    """Write metrics.json, results.md, the confusion-matrix, ROC and reliability plots, and, when paths
    are given, predictions.csv with one row per image."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if paths is not None:
        save_predictions(paths, labels, probs, out_dir / "predictions.csv")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "results.md").write_text(markdown_table(metrics), encoding="utf-8")

    fig = Figure(figsize=(4, 4))
    ax = fig.add_subplot()
    ConfusionMatrixDisplay(np.array(metrics["confusion_matrix"]), display_labels=CLASS_NAMES).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)

    if not np.isnan(metrics["roc_auc"]):
        fpr, tpr, _ = roc_curve(labels, probs)
        fig = Figure(figsize=(4, 4))
        ax = fig.add_subplot()
        ax.plot(fpr, tpr, label=f"AUC = {metrics['roc_auc']:.4f}")
        ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
        ax.set_xlabel("False positive rate (real flagged as fake)")
        ax.set_ylabel("True positive rate (fake caught)")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(out_dir / "roc_curve.png", dpi=150)

    fig = Figure(figsize=(4, 4))
    ax = fig.add_subplot()
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1, label="Perfect calibration")
    curves = (
        [("Calibrated", probs)] if uncalibrated_probs is None else [("Before", uncalibrated_probs), ("After", probs)]
    )
    for name, curve_probs in curves:
        predicted, observed = reliability_curve(labels, curve_probs)
        ax.plot(
            predicted, observed, marker="o", label=f"{name} (ECE {expected_calibration_error(labels, curve_probs):.3f})"
        )
    ax.set_xlabel("Predicted probability of fake")
    ax.set_ylabel("Observed fraction of fakes")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_dir / "reliability.png", dpi=150)


def reliability_curve(labels, probs, n_bins=15):
    labels, probs = np.asarray(labels), np.asarray(probs)
    bins = np.minimum((probs * n_bins).astype(int), n_bins - 1)
    occupied = [b for b in range(n_bins) if (bins == b).any()]
    return [probs[bins == b].mean() for b in occupied], [labels[bins == b].mean() for b in occupied]


def markdown_table(metrics):
    """Results as a Markdown table, ready to paste into the README."""
    (tn, fp), (fn, tp) = metrics["confusion_matrix"]
    lines = [
        "| Images | Accuracy | Precision | Recall | F1 | ROC-AUC | ECE |",
        "|---:|---:|---:|---:|---:|---:|---:|",
        f"| {metrics['num_images']:,} | {metrics['accuracy']:.2%} | {metrics['precision']:.2%} "
        f"| {metrics['recall']:.2%} | {metrics['f1']:.4f} | {metrics['roc_auc']:.4f} | {metrics['ece']:.4f} |",
        "",
    ]
    if "accuracy_ci" in metrics:
        (acc_lo, acc_hi), (auc_lo, auc_hi) = metrics["accuracy_ci"], metrics["roc_auc_ci"]
        lines.append(
            f"95% bootstrap intervals: accuracy {acc_lo:.2%} to {acc_hi:.2%}, ROC-AUC {auc_lo:.4f} to {auc_hi:.4f}."
        )
    lines.append(
        f"Real faces flagged as generated: {fp:,} of {tn + fp:,}. Generated faces missed: {fn:,} of {fn + tp:,}."
    )
    if "ece_uncalibrated" in metrics:
        lines.append(
            f"Temperature scaling (T = {metrics['temperature']:.3f}, fitted on valid/) moved ECE from "
            f"{metrics['ece_uncalibrated']:.4f} to {metrics['ece']:.4f}."
        )
    return "\n".join(lines) + "\n"


def format_metrics(metrics):
    names = ("accuracy", "precision", "recall", "f1", "roc_auc", "ece")
    return " | ".join(f"{name} {metrics[name]:.4f}" for name in names)


def main():
    parser = argparse.ArgumentParser(description="Score a trained checkpoint on one data split.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--split", choices=("valid", "test"), default="test")
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, info = load_checkpoint(args.checkpoint, device=device)
    loader = get_data_loaders(
        args.data_dir, batch_size=args.batch_size, num_workers=args.num_workers, splits=(args.split,)
    )[args.split]

    labels, logits, _ = predict(model, loader, device, desc=args.split)
    probs = to_probs(logits, info["temperature"])
    metrics = {**compute_metrics(labels, probs), **bootstrap_intervals(labels, probs)}
    save_report(labels, probs, metrics, args.out_dir, paths=sample_paths(loader))
    print(format_metrics(metrics))
    print(f"Report written to {args.out_dir}")


if __name__ == "__main__":
    main()
