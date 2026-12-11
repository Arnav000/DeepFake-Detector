"""Non-deep baseline: logistic regression on each image's radially averaged power spectrum.

GAN upsampling tends to leave periodic traces that show up at high spatial frequencies. If this
cheap model already scores well, much of the task is solvable from those traces alone, and the
CNN's accuracy should be read with that in mind.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from deepfake_detector.dataset import CLASS_NAMES, image_samples
from deepfake_detector.evaluate import bootstrap_intervals, compute_metrics

SPECTRUM_SIZE = 256


def radial_spectrum(path, size=SPECTRUM_SIZE):
    """Log power spectrum of the grayscale image, averaged over rings of equal frequency (size // 2 values)."""
    with Image.open(path) as img:
        gray = np.asarray(img.convert("L").resize((size, size), Image.Resampling.BICUBIC), dtype=np.float64)
    power = np.abs(np.fft.fftshift(np.fft.fft2(gray))) ** 2
    y, x = np.indices(power.shape)
    radius = np.hypot(x - size // 2, y - size // 2).astype(int)
    inside = radius < size // 2
    totals = np.bincount(radius[inside], weights=np.log1p(power[inside]), minlength=size // 2)
    counts = np.bincount(radius[inside], minlength=size // 2)
    return totals / counts


def spectra(samples, workers):
    paths = [path for path, _ in samples]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            features = list(tqdm(pool.map(radial_spectrum, paths, chunksize=128), total=len(paths), desc="Spectra"))
    else:
        features = [radial_spectrum(p) for p in tqdm(paths, desc="Spectra")]
    return np.stack(features), np.array([label for _, label in samples])


def subsample(samples, limit, seed):
    if limit is None or limit >= len(samples):
        return samples
    keep = np.random.default_rng(seed).choice(len(samples), size=limit, replace=False)
    return [samples[i] for i in sorted(keep)]


def save_spectrum_plot(features, labels, path):
    fig = Figure(figsize=(5, 3.5))
    ax = fig.add_subplot()
    frequencies = np.arange(features.shape[1]) / (2 * features.shape[1])
    for label, name in enumerate(CLASS_NAMES):
        ax.plot(frequencies, features[labels == label].mean(axis=0), label=name)
    ax.set_xlabel("Spatial frequency (cycles per pixel)")
    ax.set_ylabel("Mean log power")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def run_baseline(data_dir, out_dir, max_train=20000, max_test=None, workers=4, seed=0):
    x_train, y_train = spectra(subsample(image_samples(data_dir, "train"), max_train, seed), workers)
    x_test, y_test = spectra(subsample(image_samples(data_dir, "test"), max_test, seed), workers)

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    model.fit(x_train, y_train)
    probs = model.predict_proba(x_test)[:, 1]
    metrics = {**compute_metrics(y_test, probs), **bootstrap_intervals(y_test, probs), "train_images": len(y_train)}

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_spectrum_plot(x_test, y_test, out_dir / "spectrum.png")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Logistic-regression baseline on frequency spectra.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", type=Path, default=Path("results/experiments/frequency-baseline"))
    parser.add_argument("--max-train", type=int, default=20000, help="random training images to use")
    parser.add_argument("--max-test", type=int, help="random test images to use (default: all)")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    metrics = run_baseline(args.data_dir, args.out_dir, args.max_train, args.max_test, args.workers)
    print(f"accuracy {metrics['accuracy']:.4f} | roc_auc {metrics['roc_auc']:.4f} | ece {metrics['ece']:.4f}")


if __name__ == "__main__":
    main()
