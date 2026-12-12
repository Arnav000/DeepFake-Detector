import csv
from pathlib import Path

import numpy as np
from PIL import Image

from deepfake_detector.audit import dhash, near_duplicates, run_audit, twin_effect


def noise_image(seed, size=64):
    return Image.fromarray(np.random.default_rng(seed).integers(0, 256, (size, size, 3), dtype=np.uint8))


def hamming(a, b):
    return bin(a ^ b).count("1")


def test_dhash_survives_resizing_but_not_new_content():
    image = noise_image(1)
    assert hamming(dhash(image), dhash(image.resize((50, 50)))) <= 4
    assert hamming(dhash(image), dhash(noise_image(2))) > 10


def test_near_duplicates_finds_only_close_hashes():
    pairs = near_duplicates([0b1111, 2**63 - 1], [0b1110, 0], max_distance=1)
    assert pairs == [(0, 0, 1)]


def test_audit_finds_planted_duplicate_and_metadata_shortcut(noise_data, tmp_path):
    report = run_audit(noise_data, tmp_path / "audit", workers=1)
    twins = list(csv.DictReader((tmp_path / "audit" / "twins.csv").open(encoding="utf-8")))
    assert [Path(t["path_b"]).name for t in twins] == ["dup.jpg"]
    assert "| train -> test | 1 | 0 |" in report
    # Real images are JPEG and fakes PNG, so file format alone gives the label away.
    assert "| is_jpeg | 1.0000 |" in report


def test_unreadable_files_are_reported_not_fatal(noise_data, tmp_path):
    (noise_data / "test" / "fake" / "broken.png").write_bytes(b"not an image")
    report = run_audit(noise_data, tmp_path / "audit", workers=1)
    assert "Skipped 1 unreadable file(s)" in report and "broken.png" in report


def test_twin_effect_compares_seen_and_unseen_fakes(tmp_path):
    twins = tmp_path / "twins.csv"
    twins.write_text("split_a,path_a,split_b,path_b\ntrain,a.jpg,test,seen.jpg\nvalid,b.jpg,test,valid_only.jpg\n")
    predictions = tmp_path / "predictions.csv"
    predictions.write_text(
        "path,label,prob_fake\nseen.jpg,1,0.9\nvalid_only.jpg,1,0.2\nnew.jpg,1,0.7\nreal.jpg,0,0.1\n"
    )
    groups, table = twin_effect(predictions, twins, n_boot=50)
    assert groups["with a train twin"]["images"] == 1
    assert groups["with a train twin"]["recall"] == 1.0
    # A twin only in valid was never trained on, so that image counts as unseen.
    assert groups["without"]["images"] == 2
    assert groups["without"]["recall"] == 0.5
    assert "| with a train twin | 1 | 100.00% |" in table
