import json

from deepfake_detector import experiments


def fake_train_model(data_dir, seed, checkpoint_path, out_dir, trainable="layer4", **kwargs):
    out_dir.mkdir(parents=True, exist_ok=True)
    accuracy = 0.9 + 0.01 * seed + (0.05 if trainable == "all" else 0)
    metrics = {"accuracy": accuracy, "roc_auc": accuracy, "ece": 0.01, "ece_uncalibrated": 0.05}
    (out_dir / "metrics.json").write_text(json.dumps(metrics))
    (out_dir / "history.json").write_text(json.dumps([{"valid_loss": 0.3}, {"valid_loss": 0.2}]))
    fake_train_model.calls += 1


def test_runs_each_config_and_seed_once_and_summarises(tmp_path, monkeypatch):
    fake_train_model.calls = 0
    monkeypatch.setattr(experiments, "train_model", fake_train_model)

    summary = experiments.run_experiments("data", tmp_path, configs=["layer4", "full-finetune"], seeds=[0, 1])
    assert fake_train_model.calls == 4
    assert "| layer4 | 2 | 0.2000 ± 0.0000 | 90.50 ± 0.71 |" in summary
    assert "| full-finetune | 2 |" in summary

    experiments.run_experiments("data", tmp_path, configs=["layer4", "full-finetune"], seeds=[0, 1])
    assert fake_train_model.calls == 4, "finished runs must be skipped"
