import os
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader, Dataset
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
            split: 'train' or 'test'
            transform: Optional transform to be applied on images
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform
        self.samples = []
        self.labels = []
        
        # Load images from the appropriate split directory
        split_dir = self.root_dir / split
        if not split_dir.exists():
            raise ValueError(f"Split directory {split_dir} does not exist")
        
        # Iterate through emotion folders
        for emotion_idx, emotion_name in self.EMOTIONS.items():
            emotion_dir = split_dir / emotion_name
            if not emotion_dir.exists():
                print(f"Warning: {emotion_dir} does not exist, skipping")
                continue
            
            # Get all image files
            image_files = list(emotion_dir.glob('*.jpg')) + list(emotion_dir.glob('*.png'))
            
            for img_path in image_files:
                self.samples.append(str(img_path))
                self.labels.append(emotion_idx)
        
        print(f"Loaded {len(self.samples)} samples for {split} split")
    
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
