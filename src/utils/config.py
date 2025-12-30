"""Configuration settings for the emotion detection system."""

from pathlib import Path
from typing import List


def get_device() -> str:
    """Get available device (cuda or cpu)."""
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
WEIGHTS_DIR = PROJECT_ROOT / "weights"
SAMPLE_IMAGES_DIR = PROJECT_ROOT / "sample_images"

# Model configuration
EMOTION_CLASSES: List[str] = [
    "Happy",
    "Neutral",
    "Angry",
    "Sad",
    "Surprise",
    "Disgust"
]

NUM_CLASSES = len(EMOTION_CLASSES)

# Model architecture
MODEL_NAME = "resnet18"  # or "resnet50"
WEIGHTS_PATH = WEIGHTS_DIR / "emotion_resnet.pt"

# Image preprocessing
IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Face detection
MTCNN_MIN_FACE_SIZE = 40
MTCNN_THRESHOLDS = [0.6, 0.7, 0.7]
MTCNN_FACTOR = 0.709

# Visualization
BBOX_COLOR = (0, 255, 0)  # Green
BBOX_THICKNESS = 2
TEXT_COLOR = (255, 255, 255)  # White
TEXT_BG_COLOR = (0, 0, 0)  # Black
TEXT_FONT_SCALE = 0.6
TEXT_THICKNESS = 2

