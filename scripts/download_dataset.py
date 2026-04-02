"""
Manual preparation for State Farm Distracted Driver Detection dataset

Dataset: https://www.kaggle.com/c/state-farm-distracted-driver-detection

Instructions:
1. Download the dataset manually from:
   https://www.kaggle.com/c/state-farm-distracted-driver-detection/data
2. Place the zip file in: datasets/downloads/state-farm-distracted-driver-detection.zip
3. Run this script: python scripts/download_dataset.py
"""
import os
import sys
import shutil
import zipfile
from pathlib import Path
import random
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def check_and_extract_zip(zip_path: Path, extract_dir: Path):
    """Check if zip file exists and extract it"""

    # Check if zip file exists
    if not zip_path.exists():
        print(f"\nError: Zip file not found at: {zip_path}")
        print("\nPlease manually download the dataset:")
        print("1. Go to: https://www.kaggle.com/c/state-farm-distracted-driver-detection/data")
        print("2. Click 'Download All' (requires Kaggle login)")
        print("3. Save the file as: state-farm-distracted-driver-detection.zip")
        print(f"4. Place it in: {zip_path.parent}")
        print("\nNote: You need to accept the competition rules first if you haven't already.")
        return False

    # Extract if needed
    imgs_dir = extract_dir / "imgs"
    if not imgs_dir.exists():
        print(f"\nExtracting {zip_path.name}...")

        # Create extraction directory
        extract_dir.mkdir(parents=True, exist_ok=True)

        try:
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                # Show extraction progress
                total_files = len(zip_ref.namelist())
                print(f"Total files to extract: {total_files}")

                # Extract with progress bar
                for file in tqdm(zip_ref.namelist(), desc="Extracting"):
                    zip_ref.extract(file, extract_dir)

            print("Extraction completed successfully!")

            # Verify extraction
            if (extract_dir / "imgs").exists():
                train_dir = extract_dir / "imgs" / "train"
                if train_dir.exists() and len(list(train_dir.glob("c*"))) == 10:
                    print(f"Verification: Found training data in {train_dir}")
                    return True
                else:
                    print(f"Warning: Training data structure may not be correct")
                    return True
            return True

        except Exception as e:
            print(f"Error extracting zip file: {e}")
            return False
    else:
        print(f"Dataset already extracted in: {imgs_dir}")
        return True


def create_train_val_split(
        source_dir: Path,
        train_dir: Path,
        val_dir: Path,
        val_ratio: float = 0.2,
        seed: int = 42
):
    """
    Create train/val split from source directory

    Args:
        source_dir: Source directory with class folders (c0-c9)
        train_dir: Output training directory
        val_dir: Output validation directory
        val_ratio: Ratio of validation samples
        seed: Random seed
    """
    random.seed(seed)

    print(f"\nCreating train/val split (val_ratio={val_ratio})...")

    # Create output directories
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    # Check if source directory exists
    if not source_dir.exists():
        print(f"Error: Source directory not found: {source_dir}")
        print("Please ensure the dataset was extracted correctly.")
        return False

    # Process each class
    class_folders = sorted(source_dir.glob("c*"))
    if not class_folders:
        print(f"Error: No class folders (c0-c9) found in {source_dir}")
        print("Please check the dataset structure.")
        return False

    print(f"Found {len(class_folders)} class folders")

    for class_folder in class_folders:
        if not class_folder.is_dir():
            continue

        class_name = class_folder.name
        print(f"Processing {class_name}...")

        # Get all images
        image_files = list(class_folder.glob("*.jpg"))
        if not image_files:
            print(f"Warning: No images found in {class_folder}")
            continue

        random.shuffle(image_files)

        # Split
        num_val = int(len(image_files) * val_ratio)
        val_files = image_files[:num_val]
        train_files = image_files[num_val:]

        # Create class directories
        train_class_dir = train_dir / class_name
        val_class_dir = val_dir / class_name
        train_class_dir.mkdir(parents=True, exist_ok=True)
        val_class_dir.mkdir(parents=True, exist_ok=True)

        # Copy files
        for img_file in tqdm(train_files, desc=f"{class_name} train"):
            shutil.copy2(img_file, train_class_dir / img_file.name)

        for img_file in tqdm(val_files, desc=f"{class_name} val"):
            shutil.copy2(img_file, val_class_dir / img_file.name)

        print(f"  Train: {len(train_files)}, Val: {len(val_files)}")

    print("\nTrain/val split completed!")
    return True


def main():
    # Configuration
    project_root = Path(__file__).parent.parent
    datasets_dir = project_root / "datasets"
    download_dir = datasets_dir / "downloads"
    state_farm_dir = datasets_dir / "state_farm"

    # Create directories
    download_dir.mkdir(parents=True, exist_ok=True)
    state_farm_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("State Farm Dataset Preparation (Manual Mode)")
    print("=" * 60)

    # Check if dataset already exists
    train_dir = state_farm_dir / "train"
    val_dir = state_farm_dir / "val"

    if train_dir.exists() and val_dir.exists():
        print("\nDataset already exists!")
        print(f"Train directory: {train_dir}")
        print(f"Val directory: {val_dir}")

        # Count images
        train_count = sum(len(list(train_class.glob("*.jpg")))
                          for train_class in train_dir.glob("c*"))
        val_count = sum(len(list(val_class.glob("*.jpg")))
                        for val_class in val_dir.glob("c*"))

        print(f"Training images: {train_count}")
        print(f"Validation images: {val_count}")

        response = input("\nDo you want to re-process? (y/n): ")
        if response.lower() != 'y':
            print("Skipping processing.")
            return

    # Step 1: Check and extract zip file
    print("\nStep 1: Checking dataset...")
    zip_file = download_dir / "state-farm-distracted-driver-detection.zip"
    extract_dir = download_dir / "extracted"

    if not check_and_extract_zip(zip_file, extract_dir):
        print("Failed to extract dataset. Exiting.")
        return

    # Step 2: Verify extracted structure
    imgs_dir = extract_dir / "imgs" / "train"
    if not imgs_dir.exists():
        # Try alternative structure
        alternative_paths = [
            extract_dir / "train",
            extract_dir / "imgs",
            extract_dir
        ]

        for alt_path in alternative_paths:
            if alt_path.exists() and len(list(alt_path.glob("c*"))) > 0:
                imgs_dir = alt_path
                print(f"Found data in alternative location: {imgs_dir}")
                break

        if not imgs_dir.exists():
            print(f"Error: Could not find training data in extracted files.")
            print(f"Please check the structure in: {extract_dir}")
            return

    # Step 3: Create train/val split
    print("\nStep 2: Creating train/val split...")
    if not create_train_val_split(
            source_dir=imgs_dir,
            train_dir=train_dir,
            val_dir=val_dir,
            val_ratio=0.2,
            seed=42
    ):
        print("Failed to create train/val split. Exiting.")
        return

    # Print statistics
    print("\n" + "=" * 60)
    print("Dataset Statistics")
    print("=" * 60)

    total_train = 0
    total_val = 0

    for split_name, split_dir in [("Train", train_dir), ("Val", val_dir)]:
        print(f"\n{split_name} Set:")

        for class_folder in sorted(split_dir.glob("c*")):
            if class_folder.is_dir():
                num_images = len(list(class_folder.glob("*.jpg")))
                if split_name == "Train":
                    total_train += num_images
                else:
                    total_val += num_images
                print(f"  {class_folder.name}: {num_images} images")

        if split_name == "Train":
            print(f"  Total: {total_train} images")
        else:
            print(f"  Total: {total_val} images")

    print("\n" + "=" * 60)
    print("Dataset preparation completed!")
    print("=" * 60)
    print(f"\nDataset location: {state_farm_dir}")
    print(f"Train images: {total_train}")
    print(f"Validation images: {total_val}")
    print(f"Total images: {total_train + total_val}")

    # Show class descriptions
    print("\nClass Descriptions:")
    class_descriptions = {
        "c0": "Safe driving",
        "c1": "Texting - right",
        "c2": "Talking on the phone - right",
        "c3": "Texting - left",
        "c4": "Talking on the phone - left",
        "c5": "Operating the radio",
        "c6": "Drinking",
        "c7": "Reaching behind",
        "c8": "Hair and makeup",
        "c9": "Talking to passenger"
    }

    for class_code, description in class_descriptions.items():
        print(f"  {class_code}: {description}")

    print("\nYou can now run the training scripts:")
    print("  python scripts/run_clip_baseline.py")
    print("  python scripts/train_coop.py")
    print("  python scripts/train_cocoop.py")


if __name__ == "__main__":
    main()