from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

from deepfake_detector.transforms import eval_transform, train_transform

# Label index -> class name. The model's output is the probability of label 1, "fake".
CLASS_NAMES = ("real", "fake")
SPLITS = ("train", "valid", "test")
KAGGLE_SUBDIR = Path("real_vs_fake") / "real-vs-fake"


class FaceFolder(ImageFolder):
    """ImageFolder with fixed labels (real=0, fake=1) instead of alphabetical order."""

    def find_classes(self, directory):
        found = sorted(p.name for p in Path(directory).iterdir() if p.is_dir())
        if found != sorted(CLASS_NAMES):
            raise ValueError(f"{directory} must contain exactly the folders {sorted(CLASS_NAMES)}, found {found}")
        return list(CLASS_NAMES), {name: i for i, name in enumerate(CLASS_NAMES)}


def resolve_split_root(data_dir):
    """Accept either data_dir/{train,valid,test} or the Kaggle download unzipped into data_dir."""
    data_dir = Path(data_dir)
    for root in (data_dir, data_dir / KAGGLE_SUBDIR):
        if all((root / split).is_dir() for split in SPLITS):
            return root
    raise FileNotFoundError(
        f"Expected {', '.join(SPLITS)} folders under {data_dir} or {data_dir / KAGGLE_SUBDIR}, "
        "each containing 'real' and 'fake' subfolders."
    )


def image_samples(data_dir, split):
    """(path, label) pairs for one split, without loading any pixels."""
    return FaceFolder(resolve_split_root(data_dir) / split).samples


def get_data_loaders(data_dir, batch_size=32, num_workers=2, seed=0, splits=SPLITS, augment="full", train_subset=None):
    """DataLoaders keyed by split. train_subset caps the training set at that many randomly chosen images."""
    root = resolve_split_root(data_dir)
    loaders = {}
    for split in splits:
        is_train = split == "train"
        dataset = FaceFolder(root / split, transform=train_transform(augment) if is_train else eval_transform())
        if is_train and train_subset is not None and train_subset < len(dataset):
            keep = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[:train_subset]
            dataset = Subset(dataset, keep.tolist())
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=is_train,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
            pin_memory=torch.cuda.is_available(),
            generator=torch.Generator().manual_seed(seed) if is_train else None,
        )
        print(f"{split}: {len(dataset)} images")
    return loaders
