import pytest

from deepfake_detector.dataset import CLASS_NAMES, FaceFolder, get_data_loaders, resolve_split_root


def test_fake_is_label_one_regardless_of_folder_order(kaggle_data):
    folder = FaceFolder(kaggle_data / "real_vs_fake" / "real-vs-fake" / "train")
    assert folder.class_to_idx == {"real": 0, "fake": 1}
    for path, label in folder.samples:
        assert CLASS_NAMES[label] in path


def test_rejects_unexpected_class_folders(tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "other").mkdir()
    with pytest.raises(ValueError, match="real"):
        FaceFolder(tmp_path)


def test_finds_kaggle_and_flat_layouts(kaggle_data):
    nested = kaggle_data / "real_vs_fake" / "real-vs-fake"
    assert resolve_split_root(kaggle_data) == nested
    assert resolve_split_root(nested) == nested


def test_missing_splits_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_split_root(tmp_path)


def test_loaders_return_model_ready_batches(kaggle_data):
    loaders = get_data_loaders(kaggle_data, batch_size=2, num_workers=0)
    assert set(loaders) == {"train", "valid", "test"}
    images, labels = next(iter(loaders["valid"]))
    assert images.shape == (2, 3, 224, 224)
    assert set(labels.tolist()) <= {0, 1}


def test_train_subset_caps_training_images_only(kaggle_data):
    loaders = get_data_loaders(kaggle_data, batch_size=2, num_workers=0, train_subset=3)
    assert len(loaders["train"].dataset) == 3
    assert len(loaders["valid"].dataset) == 8
