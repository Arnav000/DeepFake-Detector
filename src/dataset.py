import os
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, random_split

def get_data_loaders(data_dir, batch_size=32, img_size=(224, 224), train_split=0.8):
    """
    Sets up PyTorch DataLoaders for the deepfake dataset.
    Handles both unified datasets (requiring a random split) and pre-split datasets (e.g. Kaggle datasets with 'train' and 'test' folders).
    """
    # 1. Define image transformations (resize, convert to tensor, normalize for ResNet/EfficientNet)
    transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 2. Check if the dataset is already split into 'train' and 'test' folders
    train_path = os.path.join(data_dir, 'train')
    val_path = os.path.join(data_dir, 'test') # Or 'valid' depending on the dataset

    if os.path.exists(train_path) and os.path.exists(val_path):
        print(f"Found pre-split 'train' and 'test' folders in {data_dir}.")
        train_dataset = ImageFolder(root=train_path, transform=transform)
        val_dataset = ImageFolder(root=val_path, transform=transform)
        print(f"Classes mapping: {train_dataset.class_to_idx}")
    else:
        # 3. Fallback: Load the dataset from a single location and split it manually
        try:
            full_dataset = ImageFolder(root=data_dir, transform=transform)
            print(f"Successfully loaded dataset from single folder {data_dir}. Total images: {len(full_dataset)}")
            print(f"Classes mapping: {full_dataset.class_to_idx}")
        except FileNotFoundError:
            print(f"Error: Could not find dataset directory at {data_dir}.")
            print("Please ensure you have downloaded the dataset and extracted it there.")
            return None, None

        train_size = int(train_split * len(full_dataset))
        val_size = len(full_dataset) - train_size
        train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    print(f"Allocated {len(train_dataset)} for training, {len(val_dataset)} for validation.")

    # 4. Create DataLoaders to batch and shuffle the data during training
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    return train_loader, val_loader

if __name__ == "__main__":
    # Quick test to see if the script runs
    print("Dataset loader script ready.")
