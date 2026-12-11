"""Dataset audit: near-duplicates across splits, and whether file metadata alone predicts the label.

A high test score means little if test images also appear in training, or if real and fake
images differ in something trivial (file size, resolution, JPEG settings) that a model can use
instead of the face itself.
"""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from deepfake_detector.dataset import CLASS_NAMES, SPLITS, image_samples

METADATA_FEATURES = ("log_file_bytes", "width", "height", "is_jpeg", "jpeg_quant_mean")


def dhash(img, size=8):
    """64-bit difference hash: robust to resizing and recompression, changes when content changes."""
    pixels = np.asarray(img.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def inspect_image(path):
    path = Path(path)
    with Image.open(path) as img:
        quant = getattr(img, "quantization", None) or {}
        luma_table = quant.get(0)
        return {
            "file_bytes": path.stat().st_size,
            "format": img.format,
            "width": img.width,
            "height": img.height,
            "jpeg_quant_mean": float(np.mean(luma_table)) if luma_table else float("nan"),
            "dhash": dhash(img),
        }


def collect_records(data_dir, workers=4):
    records = [
        {"split": split, "label": label, "path": path}
        for split in SPLITS
        for path, label in image_samples(data_dir, split)
    ]
    paths = [r["path"] for r in records]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            infos = list(tqdm(pool.map(inspect_image, paths, chunksize=256), total=len(paths), desc="Inspecting"))
    else:
        infos = [inspect_image(p) for p in tqdm(paths, desc="Inspecting")]
    for record, info in zip(records, infos, strict=True):
        record.update(info)
    return records


def near_duplicates(query_hashes, reference_hashes, max_distance, chunk=128):
    """Return (query_index, reference_index, distance) for every pair within max_distance bits."""
    query = np.asarray(query_hashes, dtype=np.uint64)
    reference = np.asarray(reference_hashes, dtype=np.uint64)
    pairs = []
    for start in range(0, len(query), chunk):
        distances = np.bitwise_count(query[start : start + chunk, None] ^ reference[None, :])
        for qi, ri in zip(*np.nonzero(distances <= max_distance), strict=True):
            pairs.append((start + int(qi), int(ri), int(distances[qi, ri])))
    return pairs


def cross_split_duplicates(records, max_distance=4):
    by_split = {split: [r for r in records if r["split"] == split] for split in SPLITS}
    found = []
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        query, reference = by_split[b], by_split[a]
        for qi, ri, distance in near_duplicates(
            [r["dhash"] for r in query], [r["dhash"] for r in reference], max_distance
        ):
            found.append(
                {
                    "split_a": a,
                    "path_a": reference[ri]["path"],
                    "split_b": b,
                    "path_b": query[qi]["path"],
                    "distance": distance,
                }
            )
    return found


def metadata_matrix(records):
    return np.array(
        [
            [
                np.log(r["file_bytes"]),
                r["width"],
                r["height"],
                float(r["format"] == "JPEG"),
                r["jpeg_quant_mean"],
            ]
            for r in records
        ]
    )


def metadata_shortcut(records):
    """How well file metadata alone separates real from fake on the test split (ROC-AUC, 0.5 = no signal)."""
    train = [r for r in records if r["split"] == "train"]
    test = [r for r in records if r["split"] == "test"]
    x_train, x_test = metadata_matrix(train), metadata_matrix(test)
    y_train, y_test = np.array([r["label"] for r in train]), np.array([r["label"] for r in test])

    per_feature = {}
    for i, name in enumerate(METADATA_FEATURES):
        column = np.nan_to_num(x_test[:, i], nan=-1.0)
        auc = roc_auc_score(y_test, column) if np.ptp(column) > 0 else 0.5
        per_feature[name] = max(auc, 1 - auc)

    classifier = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(x_train, y_train)
    combined = roc_auc_score(y_test, classifier.predict_proba(x_test)[:, 1])
    return {"combined_auc": float(combined), "per_feature_auc": per_feature}


def class_summary(records):
    summary = {}
    for split in SPLITS:
        for label, name in enumerate(CLASS_NAMES):
            group = [r for r in records if r["split"] == split and r["label"] == label]
            if not group:
                continue
            sizes = sorted({f"{r['width']}x{r['height']}" for r in group})
            summary[f"{split}/{name}"] = {
                "images": len(group),
                "formats": sorted({r["format"] for r in group}),
                "sizes": sizes[:5] + (["..."] if len(sizes) > 5 else []),
                "mean_kb": float(np.mean([r["file_bytes"] for r in group]) / 1024),
                "mean_jpeg_quant": float(np.nanmean([r["jpeg_quant_mean"] for r in group]))
                if any(r["format"] == "JPEG" for r in group)
                else None,
            }
    return summary


def markdown_report(summary, duplicates, shortcut, max_distance):
    lines = [
        "## Data audit",
        "",
        "| Split/class | Images | Formats | Sizes | Mean KB | Mean JPEG quant |",
        "|---|---:|---|---|---:|---:|",
    ]
    for key, s in summary.items():
        quant = f"{s['mean_jpeg_quant']:.2f}" if s["mean_jpeg_quant"] is not None else "n/a"
        lines.append(
            f"| {key} | {s['images']:,} | {', '.join(s['formats'])} | {', '.join(s['sizes'])} "
            f"| {s['mean_kb']:.1f} | {quant} |"
        )
    counts = {}
    for d in duplicates:
        counts[(d["split_a"], d["split_b"])] = counts.get((d["split_a"], d["split_b"]), 0) + 1
    lines += ["", f"Near-duplicate pairs across splits (dHash distance <= {max_distance} of 64 bits):", ""]
    lines += [
        f"- {a} vs {b}: {counts.get((a, b), 0):,}"
        for a, b in (("train", "valid"), ("train", "test"), ("valid", "test"))
    ]
    lines += [
        "",
        f"Metadata-only classifier, test ROC-AUC: **{shortcut['combined_auc']:.4f}** (0.5 means metadata carries "
        "no label information).",
        "",
        "| Feature | Test ROC-AUC on its own |",
        "|---|---:|",
    ]
    lines += [f"| {name} | {auc:.4f} |" for name, auc in shortcut["per_feature_auc"].items()]
    return "\n".join(lines) + "\n"


def run_audit(data_dir, out_dir, max_distance=4, workers=4):
    records = collect_records(data_dir, workers=workers)
    duplicates = cross_split_duplicates(records, max_distance=max_distance)
    shortcut = metadata_shortcut(records)
    summary = class_summary(records)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "audit.json").write_text(
        json.dumps({"summary": summary, "duplicate_pairs": len(duplicates), "metadata_shortcut": shortcut}, indent=2),
        encoding="utf-8",
    )
    with open(out_dir / "duplicates.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split_a", "path_a", "split_b", "path_b", "distance"])
        writer.writeheader()
        writer.writerows(duplicates)
    report = markdown_report(summary, duplicates, shortcut, max_distance)
    (out_dir / "audit.md").write_text(report, encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description="Check the dataset for cross-split duplicates and metadata shortcuts.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", type=Path, default=Path("results/audit"))
    parser.add_argument("--max-distance", type=int, default=4, help="dHash bits that may differ for a near-duplicate")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print(run_audit(args.data_dir, args.out_dir, max_distance=args.max_distance, workers=args.workers))


if __name__ == "__main__":
    main()
