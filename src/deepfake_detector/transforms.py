import io
import random

from PIL import Image
from torchvision import transforms

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class RandomJPEG:
    """Re-encode a PIL image as JPEG at a random quality.

    Uploaded images are almost always recompressed, and compression artifacts can hide or
    mimic generator artifacts, so the model should not rely on pristine pixels.
    """

    def __init__(self, quality=(40, 95), p=0.5):
        self.quality = quality
        self.p = p

    def __call__(self, img):
        if random.random() >= self.p:
            return img
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=random.randint(*self.quality))
        buffer.seek(0)
        return Image.open(buffer).convert("RGB")


AUGMENTATIONS = ("full", "no-jpeg", "none")


def train_transform(augment="full"):
    """Training preprocessing. "no-jpeg" drops JPEG re-compression, "none" matches evaluation exactly."""
    if augment not in AUGMENTATIONS:
        raise ValueError(f"augment must be one of {AUGMENTATIONS}, got {augment!r}")
    if augment == "none":
        return eval_transform()
    steps = [
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(),
    ]
    if augment == "full":
        steps.append(RandomJPEG())
    steps += [
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.2),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return transforms.Compose(steps)


def center_crop():
    """The square region the model sees, as a PIL image.

    Scaling the short side and centre-cropping keeps faces in proportion. On the dataset's square
    images it gives the same result as resizing straight to IMAGE_SIZE x IMAGE_SIZE.
    """
    return transforms.Compose([transforms.Resize(IMAGE_SIZE), transforms.CenterCrop(IMAGE_SIZE)])


def to_model_input():
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def eval_transform():
    """Deterministic preprocessing for validation, testing and the app."""
    return transforms.Compose([center_crop(), to_model_input()])
