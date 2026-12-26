import io
import math
import shutil
from pathlib import Path

import pytest
import streamlit as st
import torch
from PIL import Image
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent.parent / "app.py"


@pytest.fixture
def score_page(tmp_path, monkeypatch):
    """Run the real app on an uploaded image, with a stub model that always gives the chosen probability."""
    # The app looks for its checkpoint beside itself, so a copy with a dummy file never downloads the release.
    shutil.copy(APP, tmp_path / "app.py")
    (tmp_path / "best_deepfake_model.pth").touch()
    upload = io.BytesIO()
    Image.new("RGB", (256, 256), (120, 90, 80)).save(upload, format="PNG")

    def run(prob):
        info = {"temperature": 1.0, "class_names": ["real", "fake"], "config": {}}
        logit = torch.tensor([[math.log(prob / (1 - prob))]])
        monkeypatch.setattr("deepfake_detector.model.load_checkpoint", lambda path: (lambda batch: logit, info))
        st.cache_resource.clear()
        page = AppTest.from_file(str(tmp_path / "app.py"), default_timeout=30).run()
        page.file_uploader[0].upload("face.png", upload.getvalue(), "image/png").run()
        assert not page.exception
        return page

    yield run
    st.cache_resource.clear()


@pytest.mark.parametrize(
    ("prob", "metric", "sentence_end"),
    [
        (0.001, "under 1%", "scored like this one, under 1% were generated."),
        (0.08, "8%", "scored like this one, about 8% were generated."),
        (0.92, "92%", "scored like this one, about 92% were generated."),
        (0.999, "over 99%", "scored like this one, over 99% were generated."),
    ],
)
def test_calibration_sentence_matches_the_score(score_page, prob, metric, sentence_end):
    page = score_page(prob)
    assert page.metric[0].value == metric
    assert any(m.value.endswith(sentence_end) for m in page.markdown)


def test_borderline_score_gives_no_calibration_sentence(score_page):
    page = score_page(0.56)
    assert page.metric[0].value == "56%"
    assert page.subheader[0].value == "Too close to call"
    assert not any("were generated" in m.value for m in page.markdown)
