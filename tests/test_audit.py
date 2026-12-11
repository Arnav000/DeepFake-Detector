import numpy as np
from PIL import Image

from deepfake_detector.audit import dhash, near_duplicates, run_audit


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
    duplicates = (tmp_path / "audit" / "duplicates.csv").read_text()
    assert "dup.jpg" in duplicates
    # Real images are JPEG and fakes PNG, so file format alone gives the label away.
    assert "| is_jpeg | 1.0000 |" in report
