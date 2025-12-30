"""Training script for Customer Emotion Detection model."""

import argparse
import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import time
from tqdm import tqdm

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.models.emotion_resnet import EmotionResNet
from src.utils.config import (
    EMOTION_CLASSES,
    NUM_CLASSES,
    MODEL_NAME,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    WEIGHTS_DIR
)


class EmotionDataset(Dataset):
    """Dataset for emotion classification."""
    
    def __init__(self, data_dir: Path, split: str = "train", transform=None):
        """
        Initialize dataset.
        
        Args:
            data_dir: Root directory of dataset
            split: 'train', 'val', or 'test'
            transform: Image transforms
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        
        # Try different dataset structures
        split_dir = self.data_dir / split
        if not split_dir.exists():
            # Try flat structure (all classes in root)
            split_dir = self.data_dir
        
        self.images = []
        self.labels = []
        
        # Load images from class directories
        for class_idx, class_name in enumerate(EMOTION_CLASSES):
            class_dir = split_dir / class_name
            if not class_dir.exists():
                print(f"⚠ Warning: Class directory not found: {class_dir}")
                continue
            
            # Find all image files
            image_files = (
                list(class_dir.glob("*.jpg")) +
                list(class_dir.glob("*.jpeg")) +
                list(class_dir.glob("*.png"))
            )
            
            for img_path in image_files:
                self.images.append(img_path)
                self.labels.append(class_idx)
        
        print(f"✓ Loaded {len(self.images)} images for {split} split")
        print(f"  Classes: {dict(zip(EMOTION_CLASSES, [self.labels.count(i) for i in range(NUM_CLASSES)]))}")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        
        # Load image
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"⚠ Error loading {img_path}: {e}")
            # Return a black image as fallback
            image = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE))
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return image, label


def get_transforms(is_training: bool = True):
    """Get data transforms."""
    if is_training:
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE + 32, IMAGE_SIZE + 32)),
            transforms.RandomCrop(IMAGE_SIZE),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])
    else:
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc="Training")
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100 * correct / total:.2f}%'
        })
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc


def validate(model, dataloader, criterion, device):
    """Validate model."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Validation")
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100 * correct / total:.2f}%'
            })
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc


def main():
    parser = argparse.ArgumentParser(description="Train Emotion Detection Model")
    parser.add_argument("--data_dir", type=str, default="data", help="Dataset directory")
    parser.add_argument("--epochs", type=int, default=20, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--model", type=str, default=MODEL_NAME, choices=["resnet18", "resnet50"], help="Model architecture")
    parser.add_argument("--device", type=str, default=None, help="Device (cpu/cuda)")
    parser.add_argument("--output", type=str, default=None, help="Output weights path")
    
    args = parser.parse_args()
    
    # Device
    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    
    print("=" * 60)
    print("Customer Emotion Detection - Training")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Model: {args.model}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print("=" * 60)
    
    # Dataset paths
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"✗ Dataset directory not found: {data_dir}")
        print("\nPlease extract the dataset first:")
        print("  python extract_dataset.py Customer_Emotion.tar")
        sys.exit(1)
    
    # Create datasets
    print("\nLoading datasets...")
    train_dataset = EmotionDataset(data_dir, split="train", transform=get_transforms(is_training=True))
    val_dataset = EmotionDataset(data_dir, split="val", transform=get_transforms(is_training=False))
    
    if len(train_dataset) == 0:
        print("✗ No training images found!")
        print("Please check dataset structure. Expected: data/train/class_name/*.jpg")
        sys.exit(1)
    
    # Data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True if device.type == "cuda" else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True if device.type == "cuda" else False
    ) if len(val_dataset) > 0 else None
    
    # Model
    print(f"\nInitializing {args.model} model...")
    model = EmotionResNet(
        model_name=args.model,
        num_classes=NUM_CLASSES,
        pretrained=True
    ).to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    
    # Training loop
    print("\nStarting training...")
    best_val_acc = 0.0
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        print("-" * 60)
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        
        # Validate
        if val_loader:
            val_loss, val_acc = validate(model, val_loader, criterion, device)
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                print(f"✓ New best validation accuracy: {best_val_acc:.2f}%")
        else:
            val_acc = 0.0
        
        scheduler.step()
    
    # Save final model
    WEIGHTS_DIR.mkdir(exist_ok=True)
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = WEIGHTS_DIR / "emotion_resnet.pt"
    
    print(f"\nSaving model to {output_path}...")
    torch.save(model.state_dict(), output_path)
    print("✓ Training complete!")
    print(f"✓ Model saved to: {output_path.absolute()}")


if __name__ == "__main__":
    main()

