"""Inference pipeline for emotion detection."""

import time
from typing import List, Tuple, Dict
import numpy as np
import torch

from src.models.emotion_resnet import EmotionResNet
from src.models.model_loader import get_emotion_label
from src.pipeline.preprocess import preprocess_faces


def predict_emotions(
    model: EmotionResNet,
    face_images: List[np.ndarray],
    device: str = "cpu"
) -> List[Dict[str, any]]:
    """
    Predict emotions for a list of face images.
    
    Args:
        model: EmotionResNet model
        face_images: List of face images as numpy arrays
        device: Device to run inference on
        
    Returns:
        List of prediction dictionaries, each containing:
        - 'label': Emotion label string
        - 'confidence': Confidence score (float)
        - 'probabilities': Dictionary of all class probabilities
    """
    if len(face_images) == 0:
        return []
    
    # Preprocess faces
    batch_tensor = preprocess_faces(face_images)
    batch_tensor = batch_tensor.to(device)
    
    # Run inference
    with torch.no_grad():
        probabilities = model.predict_proba(batch_tensor)
    
    # Convert to CPU numpy
    probabilities = probabilities.cpu().numpy()
    
    # Extract predictions
    predictions = []
    for probs in probabilities:
        class_idx = np.argmax(probs)
        confidence = float(probs[class_idx])
        label = get_emotion_label(class_idx)
        
        # Create probabilities dictionary
        prob_dict = {
            get_emotion_label(i): float(probs[i])
            for i in range(len(probs))
        }
        
        predictions.append({
            'label': label,
            'confidence': confidence,
            'probabilities': prob_dict,
            'class_idx': int(class_idx)
        })
    
    return predictions


def run_emotion_detection_pipeline(
    image: np.ndarray,
    face_detector,
    emotion_model: EmotionResNet,
    device: str = "cpu"
) -> Tuple[List[np.ndarray], List[Tuple[int, int, int, int]], List[Dict], float]:
    """
    Run complete emotion detection pipeline.
    
    Args:
        image: Input image as numpy array
        face_detector: Face detector instance (MTCNN or OpenCV)
        emotion_model: Emotion classification model
        device: Device to run inference on
        
    Returns:
        Tuple of:
        - face_images: List of cropped face images
        - bounding_boxes: List of (x1, y1, x2, y2) coordinates
        - predictions: List of prediction dictionaries
        - inference_time: Time taken for inference (seconds)
    """
    start_time = time.time()
    
    # Step 1: Detect faces
    face_images, bounding_boxes = face_detector.detect_faces(image)
    
    if len(face_images) == 0:
        return [], [], [], 0.0
    
    # Step 2: Predict emotions
    predictions = predict_emotions(emotion_model, face_images, device)
    
    inference_time = time.time() - start_time
    
    return face_images, bounding_boxes, predictions, inference_time

