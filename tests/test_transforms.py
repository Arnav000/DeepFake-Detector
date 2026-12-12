import pytest
import torch
from PIL import Image
from torchvision import transforms as T

from deepfake_detector.transforms import (
    AUGMENTATIONS,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    RandomJPEG,
    eval_transform,
    train_transform,
)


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


def test_eval_transform_matches_plain_resize_on_square_images():
    square = Image.radial_gradient("L").convert("RGB").resize((256, 256))
    plain = T.Compose([T.Resize((IMAGE_SIZE, IMAGE_SIZE)), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    assert torch.allclose(eval_transform()(square), plain(square))


def test_eval_transform_keeps_aspect_ratio():
    wide = Image.new("RGB", (400, 200), (0, 0, 0))
    wide.paste((255, 255, 255), (150, 0, 250, 200))  # centred band, a quarter of the width
    band_fraction = (eval_transform()(wide)[0] > 0).float().mean().item()
    # Cropping the centre square keeps the band at half its width; squashing would leave a quarter.
    assert abs(band_fraction - 0.5) < 0.05
