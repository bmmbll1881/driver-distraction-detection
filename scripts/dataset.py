"""
Dataset class for driver distraction detection
"""
from pathlib import Path
from typing import List
import random

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np

from scripts.transforms import get_clip_transforms, pil_to_numpy


class DriverDistractionDataset(Dataset):
    """
    Dataset for State Farm Distracted Driver Detection
    
    Expected directory structure:
    root_dir/
        c0/
            img_001.jpg
            img_002.jpg
            ...
        c1/
            ...
        ...
        c9/
            ...
    """
    
    def __init__(
        self,
        root_dir: str,
        class_names: List[str],
        transform=None,
        samples_per_class: int = -1,
        seed: int = 42
    ):
        """
        Args:
            root_dir: Root directory containing class folders (c0-c9)
            class_names: List of class names corresponding to c0-c9
            transform: Albumentations transform pipeline
            samples_per_class: Number of samples per class (-1 for all)
            seed: Random seed for sampling
        """
        self.root_dir = Path(root_dir)
        self.class_names = class_names
        self.transform = transform
        self.samples_per_class = samples_per_class
        
        # Build dataset
        self.samples = []
        self.labels = []
        
        # Set random seed for reproducibility
        random.seed(seed)
        
        # Load images from each class folder
        for class_idx in range(len(class_names)):
            class_folder = self.root_dir / f"c{class_idx}"
            
            if not class_folder.exists():
                print(f"Warning: Class folder {class_folder} does not exist")
                continue
            
            # Get all image files
            image_files = list(class_folder.glob("*.jpg")) + \
                         list(class_folder.glob("*.png")) + \
                         list(class_folder.glob("*.jpeg"))
            
            # Sample if needed
            if samples_per_class > 0 and len(image_files) > samples_per_class:
                image_files = random.sample(image_files, samples_per_class)
            
            # Add to dataset
            for img_path in image_files:
                self.samples.append(str(img_path))
                self.labels.append(class_idx)
        
        print(f"Loaded {len(self.samples)} images from {root_dir}")
        print(f"Class distribution: {self._get_class_distribution()}")
    
    def _get_class_distribution(self):
        """Get distribution of samples per class"""
        dist = {}
        for label in self.labels:
            class_name = self.class_names[label]
            dist[class_name] = dist.get(class_name, 0) + 1
        return dist
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        """
        Returns:
            image: Transformed image tensor
            label: Class label (int)
            class_name: Class name (str)
        """
        img_path = self.samples[idx]
        label = self.labels[idx]
        class_name = self.class_names[label]
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        
        # Apply transforms
        if self.transform:
            image_np = pil_to_numpy(image)
            transformed = self.transform(image=image_np)
            image = transformed['image']
        else:
            # Convert to tensor if no transform
            image = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        
        return image, label, class_name


def build_dataloader(
    root_dir: str,
    class_names: List[str],
    batch_size: int,
    is_train: bool = False,
    samples_per_class: int = -1,
    num_workers: int = 4,
    pin_memory: bool = True,
    seed: int = 42
) -> DataLoader:
    """
    Build DataLoader for driver distraction dataset
    
    Args:
        root_dir: Root directory of dataset
        class_names: List of class names
        batch_size: Batch size
        is_train: Whether for training (with augmentation and shuffle)
        samples_per_class: Number of samples per class (-1 for all)
        num_workers: Number of worker processes
        pin_memory: Whether to pin memory
        seed: Random seed
    
    Returns:
        DataLoader instance
    """
    # Get transforms
    transform = get_clip_transforms(is_train=is_train)
    
    # Create dataset
    dataset = DriverDistractionDataset(
        root_dir=root_dir,
        class_names=class_names,
        transform=transform,
        samples_per_class=samples_per_class,
        seed=seed
    )
    
    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=is_train
    )
    
    return dataloader


if __name__ == "__main__":
    # Test dataset
    class_names = [
        "safe driving",
        "texting right",
        "talking on the phone right",
        "texting left",
        "talking on the phone left",
        "operating the radio",
        "drinking",
        "reaching behind",
        "hair and makeup",
        "talking to passenger"
    ]
    
    # Test with dummy data
    dataset = DriverDistractionDataset(
        root_dir="./datasets/state_farm/train",
        class_names=class_names,
        transform=get_clip_transforms(is_train=True),
        samples_per_class=5
    )
    
    print(f"Dataset size: {len(dataset)}")
    
    if len(dataset) > 0:
        image, label, class_name = dataset[0]
        print(f"Image shape: {image.shape}")
        print(f"Label: {label}")
        print(f"Class name: {class_name}")
