import pytest
import torch

from deepfake_detector.dataset import CLASS_NAMES
from deepfake_detector.model import TRAINABLE, DeepfakeDetector, load_checkpoint, save_checkpoint


@pytest.fixture(scope="module")
def model():
    return DeepfakeDetector(pretrained=False)


def test_outputs_one_logit_per_image(model):
    model.eval()
    with torch.no_grad():
        assert model(torch.randn(2, 3, 224, 224)).shape == (2, 1)


def test_optimizer_covers_exactly_the_trainable_params(model):
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    in_groups = {id(p) for group in model.param_groups(1e-3, 1e-4) for p in group["params"]}
    assert trainable == in_groups
    assert trainable == {id(p) for p in [*model.base_model.layer4.parameters(), *model.base_model.fc.parameters()]}


def test_frozen_layers_stay_in_eval_mode(model):
    model.train()
    assert model.base_model.layer4.training and model.base_model.fc.training
    assert not model.base_model.layer1.training and not model.base_model.bn1.training


def test_checkpoint_round_trip(model, tmp_path):
    path = tmp_path / "model.pth"
    save_checkpoint(model, CLASS_NAMES, path)
    loaded, info = load_checkpoint(path)
    assert info["class_names"] == list(CLASS_NAMES)
    assert info["temperature"] == 1.0
    x = torch.randn(1, 3, 224, 224)
    model.eval()
    with torch.no_grad():
        assert torch.allclose(model(x), loaded(x))


def test_rejects_old_checkpoint_format(model, tmp_path):
    path = tmp_path / "old.pth"
    torch.save(model.state_dict(), path)
    with pytest.raises(ValueError, match="Retrain"):
        load_checkpoint(path)


@pytest.mark.parametrize("trainable", list(TRAINABLE))
def test_each_trainable_setting_matches_its_optimizer_groups(trainable):
    model = DeepfakeDetector(pretrained=False, trainable=trainable)
    trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
    assert trainable_ids == {id(p) for group in model.param_groups(1e-3, 1e-4) for p in group["params"]}
    expected = {
        "head": list(model.base_model.fc.parameters()),
        "layer4": [*model.base_model.layer4.parameters(), *model.base_model.fc.parameters()],
        "all": list(model.parameters()),
    }[trainable]
    assert trainable_ids == {id(p) for p in expected}


def test_temperature_and_config_survive_a_round_trip(model, tmp_path):
    path = tmp_path / "model.pth"
    save_checkpoint(model, CLASS_NAMES, path, temperature=1.7, config={"seed": 3})
    _, info = load_checkpoint(path)
    assert info["temperature"] == pytest.approx(1.7)
    assert info["config"] == {"seed": 3}
