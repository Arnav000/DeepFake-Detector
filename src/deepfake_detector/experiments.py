"""Run ablations over several seeds and summarise them as mean ± standard deviation.

Every configuration is scored on the same test split, so use the table to report differences,
not to pick a configuration: choose on validation loss, which the summary also shows.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from deepfake_detector.train import train_model

# Each configuration changes one thing relative to the default ("layer4").
CONFIGS = {
    "layer4": {},
    "head-only": {"trainable": "head"},
    "full-finetune": {"trainable": "all"},
    "no-augment": {"augment": "none"},
    "no-jpeg-augment": {"augment": "no-jpeg"},
}
BASELINE_DIR = "frequency-baseline"


def run_experiments(data_dir, out_dir, configs=tuple(CONFIGS), seeds=(0, 1, 2), **train_kwargs):
    out_dir = Path(out_dir)
    for name in configs:
        for seed in seeds:
            run_dir = out_dir / name / f"seed{seed}"
            if (run_dir / "metrics.json").exists():
                print(f"Skipping {name} seed {seed}: already finished")
                continue
            print(f"=== {name}, seed {seed} ===")
            train_model(
                data_dir,
                seed=seed,
                checkpoint_path=run_dir / "model.pth",
                out_dir=run_dir,
                **CONFIGS[name],
                **train_kwargs,
            )
    return summarize(out_dir)


def mean_std(values, fmt):
    values = np.asarray(values, dtype=float)
    if len(values) == 1:
        return fmt.format(values[0])
    return f"{fmt.format(values.mean())} ± {fmt.format(values.std(ddof=1))}"


def summarize(out_dir):
    """Collect every finished run under out_dir into summary.md and return its text."""
    out_dir = Path(out_dir)
    rows = []
    for config_dir in sorted(p for p in out_dir.iterdir() if p.is_dir()):
        if config_dir.name == BASELINE_DIR:
            continue
        runs = sorted(config_dir.glob("seed*/metrics.json"))
        if not runs:
            continue
        metrics = [json.loads(r.read_text(encoding="utf-8")) for r in runs]
        valid_losses = [
            min(e["valid_loss"] for e in json.loads((r.parent / "history.json").read_text(encoding="utf-8")))
            for r in runs
        ]
        rows.append(
            f"| {config_dir.name} | {len(runs)} | {mean_std(valid_losses, '{:.4f}')} "
            f"| {mean_std([m['accuracy'] * 100 for m in metrics], '{:.2f}')} "
            f"| {mean_std([m['roc_auc'] for m in metrics], '{:.4f}')} "
            f"| {mean_std([m['ece_uncalibrated'] for m in metrics], '{:.4f}')} "
            f"| {mean_std([m['ece'] for m in metrics], '{:.4f}')} |"
        )

    baseline = out_dir / BASELINE_DIR / "metrics.json"
    if baseline.exists():
        m = json.loads(baseline.read_text(encoding="utf-8"))
        rows.append(
            f"| {BASELINE_DIR} (logistic regression) | 1 | n/a | {m['accuracy'] * 100:.2f} | {m['roc_auc']:.4f} "
            f"| n/a | {m['ece']:.4f} |"
        )

    text = "\n".join(
        [
            "| Config | Seeds | Best valid loss | Test accuracy (%) | Test ROC-AUC | ECE before | ECE after |",
            "|---|---:|---:|---:|---:|---:|---:|",
            *rows,
            "",
            "Mean ± standard deviation across seeds. ECE before/after is test-set calibration error before and "
            "after temperature scaling fitted on valid/.",
        ]
    )
    (out_dir / "summary.md").write_text(text + "\n", encoding="utf-8")
    return text


def main():
    parser = argparse.ArgumentParser(description="Run ablation configurations over several seeds.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", type=Path, default=Path("results/experiments"))
    parser.add_argument("--configs", nargs="+", choices=tuple(CONFIGS), default=list(CONFIGS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--train-subset", type=int, help="train each run on this many randomly chosen images")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--summarize-only", action="store_true", help="rebuild summary.md from finished runs")
    args = parser.parse_args()

    if args.summarize_only:
        print(summarize(args.out_dir))
        return
    print(
        run_experiments(
            args.data_dir,
            args.out_dir,
            configs=args.configs,
            seeds=args.seeds,
            num_epochs=args.epochs,
            batch_size=args.batch_size,
            train_subset=args.train_subset,
            num_workers=args.num_workers,
        )
    )


if __name__ == "__main__":
    main()
