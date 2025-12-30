"""Script to extract and inspect the Customer_Emotion dataset."""

import tarfile
import os
from pathlib import Path
from collections import Counter


def extract_dataset(tar_path: str, extract_to: str = "data") -> Path:
    """
    Extract Customer_Emotion.tar dataset.
    
    Args:
        tar_path: Path to Customer_Emotion.tar file
        extract_to: Directory to extract to
        
    Returns:
        Path to extracted dataset directory
    """
    tar_path = Path(tar_path)
    if not tar_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {tar_path}")
    
    extract_dir = Path(extract_to)
    extract_dir.mkdir(exist_ok=True)
    
    print(f"Extracting {tar_path} to {extract_dir}...")
    with tarfile.open(tar_path, 'r') as tar:
        tar.extractall(extract_dir)
    
    print(f"✓ Extraction complete!")
    return extract_dir


def inspect_dataset(dataset_dir: Path):
    """
    Inspect dataset structure and statistics.
    
    Args:
        dataset_dir: Path to dataset directory
    """
    dataset_dir = Path(dataset_dir)
    
    print("\n" + "=" * 60)
    print("Dataset Structure Inspection")
    print("=" * 60)
    
    # Common dataset structures
    possible_structures = [
        # Structure 1: dataset/train/class_name/*.jpg
        # Structure 2: dataset/class_name/*.jpg
        # Structure 3: dataset/train/ and dataset/val/
    ]
    
    # Check for train/val/test splits
    train_dir = dataset_dir / "train"
    val_dir = dataset_dir / "val"
    test_dir = dataset_dir / "test"
    
    if train_dir.exists():
        print(f"\n✓ Found train directory: {train_dir}")
        inspect_split(train_dir, "Train")
    
    if val_dir.exists():
        print(f"\n✓ Found validation directory: {val_dir}")
        inspect_split(val_dir, "Validation")
    
    if test_dir.exists():
        print(f"\n✓ Found test directory: {test_dir}")
        inspect_split(test_dir, "Test")
    
    # Check for flat structure (all classes in root)
    emotion_classes = ["Happy", "Neutral", "Angry", "Sad", "Surprise", "Disgust"]
    found_classes = []
    
    for class_name in emotion_classes:
        class_dir = dataset_dir / class_name
        if class_dir.exists() and class_dir.is_dir():
            found_classes.append(class_name)
            count = len(list(class_dir.glob("*")))
            print(f"\n✓ Found class directory: {class_name} ({count} files)")
    
    if found_classes:
        print(f"\nDataset structure: Flat structure with {len(found_classes)} classes")
        print(f"Classes found: {', '.join(found_classes)}")
    
    # List all subdirectories
    print("\n" + "-" * 60)
    print("All directories in dataset:")
    for item in sorted(dataset_dir.iterdir()):
        if item.is_dir():
            file_count = len(list(item.rglob("*")))
            print(f"  {item.name}/ ({file_count} items)")
        elif item.is_file():
            print(f"  {item.name} (file)")


def inspect_split(split_dir: Path, split_name: str):
    """Inspect a train/val/test split directory."""
    emotion_classes = ["Happy", "Neutral", "Angry", "Sad", "Surprise", "Disgust"]
    
    print(f"\n{split_name} split statistics:")
    total_files = 0
    class_counts = {}
    
    for class_name in emotion_classes:
        class_dir = split_dir / class_name
        if class_dir.exists():
            # Count image files
            image_files = list(class_dir.glob("*.jpg")) + \
                         list(class_dir.glob("*.jpeg")) + \
                         list(class_dir.glob("*.png"))
            count = len(image_files)
            class_counts[class_name] = count
            total_files += count
            print(f"  {class_name}: {count} images")
    
    print(f"  Total: {total_files} images")
    
    return class_counts


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python extract_dataset.py <path_to_Customer_Emotion.tar> [extract_to]")
        print("\nExamples:")
        print("  python extract_dataset.py datasets/Customer_Emotion.tar")
        print("  python extract_dataset.py Customer_Emotion.tar")
        print("  python extract_dataset.py datasets/Customer_Emotion.tar data")
        print("\nRecommended: Place Customer_Emotion.tar in datasets/ folder")
        sys.exit(1)
    
    tar_path = sys.argv[1]
    extract_to = sys.argv[2] if len(sys.argv) > 2 else "data"
    
    try:
        # Extract dataset
        dataset_dir = extract_dataset(tar_path, extract_to)
        
        # Inspect structure
        inspect_dataset(dataset_dir)
        
        print("\n" + "=" * 60)
        print("✓ Dataset extraction and inspection complete!")
        print(f"Dataset location: {dataset_dir.absolute()}")
        print("\nNext steps:")
        print("1. Review the dataset structure above")
        print("2. Run training script: python train.py")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

