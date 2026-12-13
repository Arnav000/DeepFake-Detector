"""How the detector does on faces from sources it never saw in training.

The model learns StyleGAN faces versus FFHQ photos. Scoring it on faces from other generators
(diffusion models) and on real photos from another collection shows whether it learned what
"generated" looks like in general, or only what StyleGAN looks like.

Each external source is one folder of images that all share a label. Generated sources are
compared against the dataset's own real test faces, real sources against its generated test faces,
so every ROC-AUC below changes only one side of the original test.
"""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from deepfake_detector.dataset import image_samples
from deepfake_detector.evaluate import predict, to_probs
from deepfake_detector.model import DEFAULT_CHECKPOINT, load_checkpoint
from deepfake_detector.transforms import eval_transform

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


class LabelledImages(Dataset):
    def __init__(self, paths, label):
        self.paths, self.label, self.transform = list(paths), label, eval_transform()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as img:
            return self.transform(img.convert("RGB")), self.label


def folder_images(folder, limit=None):
    paths = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    return paths[:limit] if limit else paths


def extract_parquet(parquet_path, out_dir, limit=None):
    """Write the images stored in a Hugging Face parquet file to out_dir, byte for byte.

    The images are not decoded and re-encoded: recompression would change exactly the
    high-frequency detail a detector looks at.
    """
    import pyarrow.parquet as pq  # only needed for this step

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for batch in pq.ParquetFile(parquet_path).iter_batches(batch_size=256, columns=["image"]):
        for cell in batch.column("image").to_pylist():
            data = cell["bytes"]
            with Image.open(io.BytesIO(data)) as img:
                suffix = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}.get(img.format)
            if suffix is None:
                continue
            (out_dir / f"{written:06d}{suffix}").write_bytes(data)
            written += 1
            if limit and written >= limit:
                return written
    return written


def score(model, info, paths, label, device, batch_size=64, num_workers=4):
    loader = DataLoader(LabelledImages(paths, label), batch_size=batch_size, num_workers=num_workers)
    _, logits, _ = predict(model, loader, device, desc=Path(paths[0]).parent.name)
    probs = to_probs(logits, info["temperature"])
    return probs if info["class_names"].index("fake") == 1 else 1 - probs


def summarize(name, label, probs, reference_probs, threshold=0.5):
    """Per-source numbers. reference_probs are the original test images of the opposite label."""
    flagged = probs >= threshold
    labels = np.r_[np.full(len(probs), label), np.full(len(reference_probs), 1 - label)]
    return {
        "source": name,
        "label": "fake" if label == 1 else "real",
        "images": int(len(probs)),
        "flagged_generated": float(flagged.mean()),
        "accuracy": float(flagged.mean() if label == 1 else 1 - flagged.mean()),
        "mean_prob_generated": float(probs.mean()),
        "roc_auc_vs_test": float(roc_auc_score(labels, np.r_[probs, reference_probs])),
    }


def markdown_table(rows):
    lines = [
        "| Source | Label | Images | Called generated | Correct | Mean P(generated) | ROC-AUC vs original test |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['source']} | {r['label']} | {r['images']:,} | {r['flagged_generated']:.1%} | {r['accuracy']:.1%} "
            f"| {r['mean_prob_generated']:.3f} | {r['roc_auc_vs_test']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def run(data_dir, sources, checkpoint, out_dir, limit=None, batch_size=64, num_workers=4):
    """sources: list of (name, folder, label) with label 1 for generated, 0 for real."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, info = load_checkpoint(checkpoint, device)
    test = image_samples(data_dir, "test")
    reference = {
        label: score(model, info, [p for p, y in test if y == label], label, device, batch_size, num_workers)
        for label in (0, 1)
    }
    rows = [summarize("Original test (StyleGAN)", 1, reference[1], reference[0])]
    rows.append(summarize("Original test (FFHQ photos)", 0, reference[0], reference[1]))
    for name, folder, label in sources:
        probs = score(model, info, folder_images(folder, limit), label, device, batch_size, num_workers)
        rows.append(summarize(name, label, probs, reference[1 - label]))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table = markdown_table(rows)
    (out_dir / "generalization.md").write_text(table, encoding="utf-8")
    (out_dir / "generalization.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows, table


def parse_source(text):
    """NAME=FOLDER:real|fake"""
    name, rest = text.split("=", 1)
    folder, label = rest.rsplit(":", 1)
    if label not in ("real", "fake"):
        raise argparse.ArgumentTypeError(f"label must be real or fake, not {label!r}")
    return name, folder, int(label == "fake")


def main():
    parser = argparse.ArgumentParser(description="Score the detector on faces from other generators and cameras.")
    sub = parser.add_subparsers(dest="command", required=True)

    ext = sub.add_parser("extract", help="unpack images from a Hugging Face parquet file, unchanged")
    ext.add_argument("parquet", type=Path)
    ext.add_argument("out_dir", type=Path)
    ext.add_argument("--limit", type=int)

    ev = sub.add_parser("score", help="score folders of external images")
    ev.add_argument("sources", nargs="+", type=parse_source, help="NAME=FOLDER:real or NAME=FOLDER:fake")
    ev.add_argument("--data-dir", default="data", help="dataset with the original test split")
    ev.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    ev.add_argument("--out-dir", type=Path, default=Path("results/generalization"))
    ev.add_argument("--limit", type=int, help="score at most this many images per source")
    ev.add_argument("--batch-size", type=int, default=64)
    ev.add_argument("--num-workers", type=int, default=4)

    args = parser.parse_args()
    if args.command == "extract":
        print(f"Wrote {extract_parquet(args.parquet, args.out_dir, args.limit):,} images to {args.out_dir}")
        return
    _, table = run(
        args.data_dir, args.sources, args.checkpoint, args.out_dir, args.limit, args.batch_size, args.num_workers
    )
    print(table)


if __name__ == "__main__":
    main()
