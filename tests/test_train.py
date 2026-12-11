import csv
import json
from pathlib import Path

from deepfake_detector import train
from deepfake_detector.model import DeepfakeDetector, load_checkpoint


def test_training_run_writes_checkpoint_and_report(kaggle_data, tmp_path, monkeypatch):
    # Untrained weights keep the test offline; the pipeline is what's under test, not accuracy.
    monkeypatch.setattr(train, "DeepfakeDetector", lambda pretrained, **kw: DeepfakeDetector(pretrained=False, **kw))
    checkpoint, out_dir = tmp_path / "runs" / "model.pth", tmp_path / "results"

    metrics = train.train_model(
        kaggle_data,
        num_epochs=1,
        batch_size=4,
        num_workers=0,
        trainable="head",
        augment="none",
        train_subset=6,
        checkpoint_path=checkpoint,
        out_dir=out_dir,
    )

    assert checkpoint.exists()
    assert metrics["num_images"] == 8
    assert len(json.loads((out_dir / "history.json").read_text())) == 1
    assert (out_dir / "reliability.png").exists()
    rows = list(csv.DictReader((out_dir / "predictions.csv").open(encoding="utf-8")))
    assert len(rows) == 8
    for row in rows:
        assert row["label"] == ("1" if Path(row["path"]).parent.name == "fake" else "0")
    assert metrics["temperature"] > 0
    assert metrics["config"]["trainable"] == "head"
    assert metrics["accuracy_ci"][0] <= metrics["accuracy"] <= metrics["accuracy_ci"][1]
    _, info = load_checkpoint(checkpoint)
    assert info["temperature"] == metrics["temperature"]
