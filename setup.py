"""Setup script for Customer Emotion Detection project."""

import subprocess
import sys
from pathlib import Path


def run_command(cmd, check=True):
    """Run a shell command."""
    print(f"Running: {cmd}")
    result = subprocess.run(cmd, shell=True, check=check)
    return result.returncode == 0


def main():
    """Main setup function."""
    print("=" * 60)
    print("Customer Emotion Detection - Setup")
    print("=" * 60)
    
    # Check Python version
    print("\n1. Checking Python version...")
    if sys.version_info < (3, 8):
        print("✗ Python 3.8+ is required!")
        sys.exit(1)
    print(f"✓ Python {sys.version_info.major}.{sys.version_info.minor}")
    
    # Install dependencies
    print("\n2. Installing dependencies...")
    if not run_command(f"{sys.executable} -m pip install --upgrade pip"):
        print("⚠ Warning: Failed to upgrade pip")
    
    if not run_command(f"{sys.executable} -m pip install -r requirements.txt"):
        print("✗ Failed to install dependencies!")
        sys.exit(1)
    print("✓ Dependencies installed")
    
    # Check for dataset
    print("\n3. Checking dataset...")
    dataset_tar = Path("datasets/Customer_Emotion.tar")
    if dataset_tar.exists():
        print(f"✓ Found dataset: {dataset_tar}")
        print("  To extract dataset, run: python extract_dataset.py datasets/Customer_Emotion.tar")
    else:
        print("⚠ Dataset not found. You can add Customer_Emotion.tar to datasets/ folder")
    
    # Check for weights
    print("\n4. Checking model weights...")
    weights_file = Path("weights/emotion_resnet.pt")
    if weights_file.exists():
        print(f"✓ Found model weights: {weights_file}")
    else:
        print("⚠ Model weights not found.")
        print("  The app will run in demo mode with random weights.")
        print("  To train model, run: python train.py")
    
    print("\n" + "=" * 60)
    print("✓ Setup complete!")
    print("\nNext steps:")
    print("1. Run the Streamlit app: streamlit run app/streamlit_app.py")
    if not dataset_tar.exists():
        print("2. (Optional) Add Customer_Emotion.tar to datasets/ and extract it")
    if not weights_file.exists():
        print("3. (Optional) Train model: python train.py")
    print("=" * 60)


if __name__ == "__main__":
    main()

