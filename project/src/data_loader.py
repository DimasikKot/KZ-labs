import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms


class FER2013Dataset(Dataset):
    """Dataset for FER2013 facial expression recognition."""
    
    EMOTIONS = {
        0: 'angry',
        1: 'disgust',
        2: 'fear',
        3: 'happy',
        4: 'sad',
        5: 'surprise',
        6: 'neutral'
    }
    
    def __init__(self, root_dir, split='train', transform=None):
        """
        Args:
            root_dir: Path to the dataset directory
            split: 'train', 'test', or None (if root_dir already contains emotion folders)
            transform: Optional transform to be applied on images
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform
        self.samples = []
        self.labels = []
        
        # Determine the directory to load from
        if split is None:
            # Use root_dir directly (already contains emotion folders)
            data_dir = self.root_dir
            split_name = 'custom'
        else:
            # Use root_dir/split
            data_dir = self.root_dir / split
            split_name = split
        
        if not data_dir.exists():
            raise ValueError(f"Data directory {data_dir} does not exist")
        
        # Iterate through emotion folders
        for emotion_idx, emotion_name in self.EMOTIONS.items():
            emotion_dir = data_dir / emotion_name
            if not emotion_dir.exists():
                print(f"Warning: {emotion_dir} does not exist, skipping")
                continue
            
            # Get all image files
            image_files = list(emotion_dir.glob('*.jpg')) + list(emotion_dir.glob('*.png'))
            
            for img_path in image_files:
                self.samples.append(str(img_path))
                self.labels.append(emotion_idx)
        
        print(f"Loaded {len(self.samples)} samples for {split_name} split")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path = self.samples[idx]
        label = self.labels[idx]
        
        # Load image
        image = Image.open(img_path).convert('L')  # Convert to grayscale
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


def get_data_loaders(data_dir, batch_size=32, num_workers=4):
    """
    Create train and test data loaders.
    
    Args:
        data_dir: Path to the dataset directory
        batch_size: Batch size for training
        num_workers: Number of workers for data loading
    
    Returns:
        train_loader, test_loader
    """
    # Define transforms
    train_transform = transforms.Compose([
        transforms.Resize((48, 48)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    test_transform = transforms.Compose([
        transforms.Resize((48, 48)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    # Create datasets
    train_dataset = FER2013Dataset(data_dir, split='train', transform=train_transform)
    test_dataset = FER2013Dataset(data_dir, split='test', transform=test_transform)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, test_loader


def get_data_loaders_from_separate_dirs(train_dir, test_dir, batch_size=32, num_workers=4):
    """
    Create train and test data loaders from separate directories.
    
    Args:
        train_dir: Path to the training dataset directory (should contain emotion folders)
        test_dir: Path to the test dataset directory (should contain emotion folders)
        batch_size: Batch size for training
        num_workers: Number of workers for data loading
    
    Returns:
        train_loader, test_loader
    """
    # Define transforms
    train_transform = transforms.Compose([
        transforms.Resize((48, 48)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    test_transform = transforms.Compose([
        transforms.Resize((48, 48)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    # Create datasets (split=None because directories already contain emotion folders)
    train_dataset = FER2013Dataset(train_dir, split=None, transform=train_transform)
    test_dataset = FER2013Dataset(test_dir, split=None, transform=test_transform)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, test_loader


def get_data_loaders_single_dir_split(data_dir, test_split=0.2, batch_size=32, num_workers=4):
    """
    Create train and test data loaders from a single directory with percentage split.
    
    Args:
        data_dir: Path to the dataset directory
        test_split: Percentage of data to use for testing (0.0 to 1.0)
        batch_size: Batch size for training
        num_workers: Number of workers for data loading
    
    Returns:
        train_loader, test_loader
    """
    # Define transforms
    train_transform = transforms.Compose([
        transforms.Resize((48, 48)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    test_transform = transforms.Compose([
        transforms.Resize((48, 48)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    # Create full dataset from train split
    full_dataset = FER2013Dataset(data_dir, split='train', transform=None)
    
    # Calculate split sizes
    total_size = len(full_dataset)
    test_size = int(total_size * test_split)
    train_size = total_size - test_size
    
    print(f"Total samples: {total_size}")
    print(f"Train samples: {train_size} ({100 * (1 - test_split):.1f}%)")
    print(f"Test samples: {test_size} ({100 * test_split:.1f}%)")
    
    # Split dataset
    train_dataset, test_dataset = random_split(
        full_dataset,
        [train_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Apply transforms
    train_dataset.dataset.transform = train_transform
    test_dataset.dataset.transform = test_transform
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, test_loader
