"""Model loading utilities."""

from pathlib import Path
import torch
from typing import Optional, Tuple

from src.models.emotion_resnet import EmotionResNet
from src.utils.config import (
    WEIGHTS_PATH,
    MODEL_NAME,
    NUM_CLASSES,
    EMOTION_CLASSES
)


def load_model(
    weights_path: Optional[Path] = None,
    model_name: str = MODEL_NAME,
    num_classes: int = NUM_CLASSES,
    device: str = "cpu",
    use_random_weights: bool = False
) -> Tuple[EmotionResNet, bool]:
    """
    Load emotion classification model.
    
    Args:
        weights_path: Path to model weights file
        model_name: ResNet architecture name
        num_classes: Number of emotion classes
        device: Device to load model on
        use_random_weights: If True, use random weights even if weights file exists
        
    Returns:
        Tuple of (model, has_real_weights)
        - model: Loaded EmotionResNet model
        - has_real_weights: True if real weights were loaded, False if using random weights
    """
    # Initialize model
    model = EmotionResNet(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=True  # Use ImageNet pretrained as base
    )
    
    has_real_weights = False
    
    # Try to load weights
    if weights_path is None:
        weights_path = WEIGHTS_PATH
    
    if not use_random_weights and weights_path.exists():
        try:
            checkpoint = torch.load(weights_path, map_location=device)
            
            # Handle different checkpoint formats
            if isinstance(checkpoint, dict):
                if "model_state_dict" in checkpoint:
                    model.load_state_dict(checkpoint["model_state_dict"])
                elif "state_dict" in checkpoint:
                    model.load_state_dict(checkpoint["state_dict"])
                else:
                    model.load_state_dict(checkpoint)
            else:
                model.load_state_dict(checkpoint)
            
            model.eval()
            has_real_weights = True
            print(f"✓ Loaded weights from {weights_path}")
        except Exception as e:
            print(f"⚠ Warning: Failed to load weights from {weights_path}: {e}")
            print("⚠ Using random weights (model not fine-tuned)")
            has_real_weights = False
    else:
        if use_random_weights:
            print("⚠ Using random weights (demo mode)")
        else:
            print(f"⚠ Weights file not found: {weights_path}")
            print("⚠ Using random weights (model not fine-tuned)")
        has_real_weights = False
    
    # Move model to device
    model = model.to(device)
    model.eval()
    
    return model, has_real_weights


def get_emotion_label(class_idx: int) -> str:
    """
    Get emotion label from class index.
    
    Args:
        class_idx: Class index (0-5)
        
    Returns:
        Emotion label string
    """
    if 0 <= class_idx < len(EMOTION_CLASSES):
        return EMOTION_CLASSES[class_idx]
    else:
        return "Unknown"

