"""Dataset audit: near-duplicates across splits, and whether file metadata alone predicts the label.

A high test score means little if test images also appear in training, or if real and fake
images differ in something trivial (file size, resolution, JPEG settings) that a model can use
instead of the face itself.

Duplicates are found in two steps. A 64-bit difference hash proposes candidate pairs cheaply, but
aligned faces share a layout, so unrelated faces can collide. Each candidate is then confirmed by
its mean pixel difference. Candidates pairing a real with a fake image can't be duplicates, so
their pixel differences show where unrelated faces sit and justify the threshold.
"""

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from deepfake_detector.dataset import CLASS_NAMES, SPLITS, image_samples

METADATA_FEATURES = ("log_file_bytes", "width", "height", "is_jpeg", "jpeg_quant_mean")
SPLIT_PAIRS = (("train", "valid"), ("train", "test"), ("valid", "test"))
# Mean absolute difference of 64x64 grayscale versions, out of 255.
DEFAULT_PIXEL_THRESHOLD = 10.0


def dhash(img, size=8):
    """64-bit difference hash: robust to resizing and recompression, changes when content changes."""
    pixels = np.asarray(img.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def inspect_image(path):
    """File and pixel facts for one image, or None if it can't be read."""
    path = Path(path)
    try:
        return _inspect(path)
    except OSError:
        return None


def _inspect(path):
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
    readable, unreadable = [], []
    for record, info in zip(records, infos, strict=True):
        if info is None:
            unreadable.append(record["path"])
        else:
            readable.append({**record, **info})
    return readable, unreadable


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


def candidate_pairs(records, max_distance=4):
    """Cross-split pairs whose hashes differ in at most max_distance bits."""
    by_split = {split: [r for r in records if r["split"] == split] for split in SPLITS}
    found = []
    for a, b in SPLIT_PAIRS:
        query, reference = by_split[b], by_split[a]
        for qi, ri, distance in near_duplicates(
            [r["dhash"] for r in query], [r["dhash"] for r in reference], max_distance
        ):
            found.append(
                {
                    "split_a": a,
                    "path_a": reference[ri]["path"],
                    "label_a": reference[ri]["label"],
                    "split_b": b,
                    "path_b": query[qi]["path"],
                    "label_b": query[qi]["label"],
                    "hash_distance": distance,
                }
            )
    return found


def pixel_difference(paths):
    """Mean absolute difference of two images as 64x64 grayscale, on a 0-255 scale."""
    a, b = (
        np.asarray(Image.open(p).convert("L").resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32)
        for p in paths
    )
    return float(np.abs(a - b).mean())


def verify_candidates(candidates, threshold=DEFAULT_PIXEL_THRESHOLD, workers=4):
    """Add pixel_diff to each candidate and mark same-label pairs under threshold as confirmed twins."""
    pairs = [(c["path_a"], c["path_b"]) for c in candidates]
    if workers > 1 and pairs:
        with ProcessPoolExecutor(workers) as pool:
            diffs = list(tqdm(pool.map(pixel_difference, pairs, chunksize=128), total=len(pairs), desc="Verifying"))
    else:
        diffs = [pixel_difference(p) for p in pairs]
    for candidate, diff in zip(candidates, diffs, strict=True):
        candidate["pixel_diff"] = round(diff, 3)
        candidate["confirmed"] = candidate["label_a"] == candidate["label_b"] and diff < threshold
    return candidates


def twin_summary(candidates, threshold):
    cross_label = [c["pixel_diff"] for c in candidates if c["label_a"] != c["label_b"]]
    twins = [c for c in candidates if c["confirmed"]]
    counts = {
        f"{a}->{b}/{name}": sum(1 for t in twins if (t["split_a"], t["split_b"], t["label_a"]) == (a, b, label))
        for a, b in SPLIT_PAIRS
        for label, name in enumerate(CLASS_NAMES)
    }
    return {
        "candidates": len(candidates),
        "threshold": threshold,
        "control_pairs": len(cross_label),
        "control_min_diff": min(cross_label) if cross_label else None,
        "twins": len(twins),
        "twin_counts": counts,
        "test_images_with_train_twin": len(
            {t["path_b"] for t in twins if (t["split_a"], t["split_b"]) == ("train", "test")}
        ),
    }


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


def markdown_report(summary, twins, shortcut, max_distance, unreadable=()):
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
    control = (
        f"The {twins['control_pairs']:,} candidates pairing a real with a fake image can't be duplicates; "
        f"the closest of them differs by {twins['control_min_diff']:.1f}."
        if twins["control_min_diff"] is not None
        else "No real-vs-fake candidates were found to check the threshold against."
    )
    lines += [
        "",
        "### Near-duplicates across splits",
        "",
        f"{twins['candidates']:,} candidate pairs had difference hashes within {max_distance} of 64 bits. "
        "A pair is a confirmed twin when both images have the same label and their mean pixel difference "
        f"(64x64 grayscale) is under {twins['threshold']:g} of 255. {control}",
        "",
        "| Splits | Real twins | Fake twins |",
        "|---|---:|---:|",
    ]
    for a, b in SPLIT_PAIRS:
        real, fake = twins["twin_counts"][f"{a}->{b}/real"], twins["twin_counts"][f"{a}->{b}/fake"]
        lines.append(f"| {a} -> {b} | {real:,} | {fake:,} |")
    lines += [
        "",
        f"Test images with a confirmed twin in train: **{twins['test_images_with_train_twin']:,}**. "
        "Candidates come from the hash, so this is a lower bound.",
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
    if unreadable:
        lines += ["", f"Skipped {len(unreadable)} unreadable file(s): " + ", ".join(map(str, unreadable[:10]))]
    return "\n".join(lines) + "\n"


def run_audit(data_dir, out_dir, max_distance=4, threshold=DEFAULT_PIXEL_THRESHOLD, workers=4):
    records, unreadable = collect_records(data_dir, workers=workers)
    candidates = verify_candidates(candidate_pairs(records, max_distance=max_distance), threshold, workers)
    twins = twin_summary(candidates, threshold)
    shortcut = metadata_shortcut(records)
    summary = class_summary(records)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "audit.json").write_text(
        json.dumps(
            {
                "summary": summary,
                "twins": twins,
                "metadata_shortcut": shortcut,
                "unreadable": [str(u) for u in unreadable],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    for name, rows in (("candidates.csv", candidates), ("twins.csv", [c for c in candidates if c["confirmed"]])):
        with open(out_dir / name, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(candidates[0]) if candidates else ["path_a", "path_b"])
            writer.writeheader()
            writer.writerows(rows)
    report = markdown_report(summary, twins, shortcut, max_distance, unreadable)
    (out_dir / "audit.md").write_text(report, encoding="utf-8")
    return report


def _key(path):
    return os.path.normcase(os.path.abspath(path))


def twin_effect(predictions_csv, twins_csv, threshold=0.5, n_boot=1000, seed=0):
    """Compare a model on test fakes that have a confirmed twin in train against those that don't.

    If the model recognises faces it was trained on, fakes with a training twin are caught more often
    than unseen ones. Equal recall means it relies on generator traces instead. A twin that is only in
    valid/ was never trained on, so that image counts as unseen.
    """
    with open(twins_csv, encoding="utf-8") as f:
        seen = {_key(r["path_b"]) for r in csv.DictReader(f) if (r["split_a"], r["split_b"]) == ("train", "test")}
    with open(predictions_csv, encoding="utf-8") as f:
        fakes = [r for r in csv.DictReader(f) if r["label"] == "1"]
    rng = np.random.default_rng(seed)
    groups = {}
    for name, has_twin in (("with a train twin", True), ("without", False)):
        probs = np.array([float(r["prob_fake"]) for r in fakes if (_key(r["path"]) in seen) == has_twin])
        caught = probs >= threshold
        if len(caught):
            boots = [caught[rng.integers(0, len(caught), len(caught))].mean() for _ in range(n_boot)]
            interval = [float(q) for q in np.percentile(boots, [2.5, 97.5])]
        else:
            interval = [float("nan"), float("nan")]
        groups[name] = {
            "images": len(probs),
            "recall": float(caught.mean()) if len(caught) else float("nan"),
            "recall_ci": interval,
            "mean_prob": float(probs.mean()) if len(probs) else float("nan"),
        }
    lines = [
        "| Test fakes | Images | Recall (caught as fake) | 95% interval | Mean P(fake) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, g in groups.items():
        low, high = g["recall_ci"]
        lines.append(
            f"| {name} | {g['images']:,} | {g['recall']:.2%} | {low:.2%} to {high:.2%} | {g['mean_prob']:.4f} |"
        )
    return groups, "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Check the dataset for cross-split duplicates and metadata shortcuts.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", type=Path, default=Path("results/audit"))
    parser.add_argument("--max-distance", type=int, default=4, help="dHash bits that may differ for a candidate pair")
    parser.add_argument(
        "--pixel-threshold",
        type=float,
        default=DEFAULT_PIXEL_THRESHOLD,
        help="mean pixel difference (0-255) under which a same-label candidate counts as a twin",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--compare-predictions",
        type=Path,
        help="predictions.csv from a trained model: compare recall on test fakes with and without a train twin, "
        "using twins.csv from an earlier audit in --out-dir",
    )
    args = parser.parse_args()
    if args.compare_predictions:
        groups, table = twin_effect(args.compare_predictions, args.out_dir / "twins.csv")
        (args.out_dir / "twin_effect.md").write_text(table, encoding="utf-8")
        (args.out_dir / "twin_effect.json").write_text(json.dumps(groups, indent=2), encoding="utf-8")
        print(table)
        return
    report = run_audit(
        args.data_dir,
        args.out_dir,
        max_distance=args.max_distance,
        threshold=args.pixel_threshold,
        workers=args.workers,
    )
    print(report)


if __name__ == "__main__":
    main()
