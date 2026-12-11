import pytest
from PIL import Image

from deepfake_detector.transforms import AUGMENTATIONS, IMAGE_SIZE, RandomJPEG, eval_transform, train_transform


def test_both_pipelines_produce_model_sized_tensors():
    image = Image.new("RGB", (300, 260), (120, 80, 40))
    for transform in (*(train_transform(a) for a in AUGMENTATIONS), eval_transform()):
        assert transform(image).shape == (3, IMAGE_SIZE, IMAGE_SIZE)


def test_random_jpeg_keeps_size_and_mode():
    image = Image.new("RGB", (64, 48), (10, 200, 90))
    out = RandomJPEG(p=1.0)(image)
    assert out.size == image.size and out.mode == "RGB"


def test_unknown_augmentation_is_rejected():
    with pytest.raises(ValueError):
        train_transform("extreme")
