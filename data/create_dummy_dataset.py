"""
Create a dummy dataset for testing without downloading real data
"""
import os
from pathlib import Path
import numpy as np
from PIL import Image


def create_dummy_image(width=640, height=480):
    """Create a random dummy image"""
    # Create random RGB image
    img_array = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
    img = Image.fromarray(img_array)
    return img


def create_dummy_dataset(root_dir: Path, num_samples_per_class: int = 10):
    """
    Create a dummy dataset with the same structure as State Farm dataset
    
    Args:
        root_dir: Root directory for the dataset
        num_samples_per_class: Number of dummy images per class
    """
    class_names = [
        "c0",  # safe driving
        "c1",  # texting right
        "c2",  # talking on the phone right
        "c3",  # texting left
        "c4",  # talking on the phone left
        "c5",  # operating the radio
        "c6",  # drinking
        "c7",  # reaching behind
        "c8",  # hair and makeup
        "c9",  # talking to passenger
    ]
    
    print(f"Creating dummy dataset at {root_dir}")
    print(f"Samples per class: {num_samples_per_class}")
    
    for class_name in class_names:
        class_dir = root_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"Creating images for {class_name}...")
        
        for i in range(num_samples_per_class):
            img = create_dummy_image()
            img_path = class_dir / f"img_{i:04d}.jpg"
            img.save(img_path)
        
        print(f"  Created {num_samples_per_class} images in {class_dir}")
    
    print("\nDummy dataset created successfully!")


def main():
    project_root = Path(__file__).parent.parent
    datasets_dir = project_root / "datasets" / "state_farm"
    
    # Create train and val splits
    train_dir = datasets_dir / "train"
    val_dir = datasets_dir / "val"
    
    print("="*60)
    print("Creating Dummy Dataset for Testing")
    print("="*60)
    print("\nThis will create a small dummy dataset for testing the code")
    print("without downloading the real State Farm dataset.\n")
    
    # Check if dataset already exists
    if train_dir.exists() and val_dir.exists():
        response = input("Dataset directories already exist. Overwrite? (y/n): ")
        if response.lower() != 'y':
            print("Skipping dataset creation.")
            return
    
    # Create train set (10 samples per class)
    print("\n" + "-"*60)
    print("Creating training set...")
    print("-"*60)
    create_dummy_dataset(train_dir, num_samples_per_class=10)
    
    # Create val set (5 samples per class)
    print("\n" + "-"*60)
    print("Creating validation set...")
    print("-"*60)
    create_dummy_dataset(val_dir, num_samples_per_class=5)
    
    # Print summary
    print("\n" + "="*60)
    print("Dataset Summary")
    print("="*60)
    
    for split_name, split_dir in [("Train", train_dir), ("Val", val_dir)]:
        print(f"\n{split_name} Set: {split_dir}")
        total = 0
        for class_folder in sorted(split_dir.glob("c*")):
            num_images = len(list(class_folder.glob("*.jpg")))
            total += num_images
            print(f"  {class_folder.name}: {num_images} images")
        print(f"  Total: {total} images")
    
    print("\n" + "="*60)
    print("Dummy dataset creation completed!")
    print("="*60)
    print("\nYou can now test the training scripts ")


if __name__ == "__main__":
    main()
