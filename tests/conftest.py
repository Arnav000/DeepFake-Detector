import numpy as np
import pytest
from PIL import Image

COLORS = {"fake": (200, 30, 30), "real": (30, 30, 200)}


def make_split(root, per_class=4):
    for name, color in COLORS.items():
        folder = root / name
        folder.mkdir(parents=True)
        for i in range(per_class):
            Image.new("RGB", (64, 64), tuple(c + i for c in color)).save(folder / f"{i}.png")


@pytest.fixture
def kaggle_data(tmp_path):
    """The dataset laid out the way the Kaggle archive unzips."""
    base = tmp_path / "real_vs_fake" / "real-vs-fake"
    for split in ("train", "valid", "test"):
        make_split(base / split)
    return tmp_path


@pytest.fixture
def noise_data(tmp_path):
    """Random-noise images with two planted flaws: real images are JPEG while fakes are PNG (a metadata
    shortcut), and test/real/dup.jpg is a copy of a training image (a cross-split duplicate)."""
    rng = np.random.default_rng(0)
    for split in ("train", "valid", "test"):
        for name, fmt, ext in (("real", "JPEG", "jpg"), ("fake", "PNG", "png")):
            folder = tmp_path / split / name
            folder.mkdir(parents=True)
            for i in range(8):
                pixels = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
                Image.fromarray(pixels).save(folder / f"{i}.{ext}", format=fmt)
    with Image.open(tmp_path / "train" / "real" / "0.jpg") as original:
        original.save(tmp_path / "test" / "real" / "dup.jpg", format="JPEG", quality=80)
    return tmp_path
