"""Emotion classification models."""

from src.models.emotion_resnet import EmotionResNet
from src.models.model_loader import load_model, get_emotion_label

__all__ = ["EmotionResNet", "load_model", "get_emotion_label"]

