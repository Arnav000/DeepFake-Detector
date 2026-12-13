import argparse
import io

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from deepfake_detector.generalize import extract_parquet, parse_source, summarize


def image_bytes(fmt, colour):
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), colour).save(buf, format=fmt)
    return buf.getvalue()


def test_extract_parquet_keeps_image_bytes_unchanged(tmp_path):
    originals = [image_bytes("JPEG", "red"), image_bytes("PNG", "blue")]
    table = pa.table({"image": [{"bytes": b, "path": None} for b in originals]})
    pq.write_table(table, tmp_path / "faces.parquet")

    written = extract_parquet(tmp_path / "faces.parquet", tmp_path / "out")

    files = sorted((tmp_path / "out").iterdir())
    assert written == 2
    assert [f.suffix for f in files] == [".jpg", ".png"]
    assert [f.read_bytes() for f in files] == originals


def test_summarize_generated_source():
    row = summarize("SDXL", 1, np.array([0.9, 0.2, 0.6, 0.1]), np.array([0.05, 0.3]))
    assert row["label"] == "fake"
    assert row["flagged_generated"] == 0.5
    assert row["accuracy"] == 0.5
    # 0.9 and 0.6 outrank both reals (0.05, 0.3); 0.2 and 0.1 outrank only 0.05: 6 of 8 pairs.
    assert row["roc_auc_vs_test"] == pytest.approx(6 / 8)


def test_summarize_real_source_counts_unflagged_as_correct():
    row = summarize("CelebA-HQ", 0, np.array([0.1, 0.8]), np.array([0.99, 0.95]))
    assert row["accuracy"] == 0.5
    assert row["roc_auc_vs_test"] == 1.0


def test_parse_source():
    assert parse_source("FLUX=data/external/flux:fake") == ("FLUX", "data/external/flux", 1)
    assert parse_source("Celeb=C:/faces:real") == ("Celeb", "C:/faces", 0)
    with pytest.raises(argparse.ArgumentTypeError):
        parse_source("x=folder:maybe")
