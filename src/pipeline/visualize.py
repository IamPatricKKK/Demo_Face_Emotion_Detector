"""Visualization utilities for emotion detection results."""

import numpy as np
import cv2
from typing import List, Tuple, Dict

from src.utils.config import (
    BBOX_COLOR,
    BBOX_THICKNESS,
    TEXT_COLOR,
    TEXT_BG_COLOR,
    TEXT_FONT_SCALE,
    TEXT_THICKNESS
)


def draw_emotion_results(
    image: np.ndarray,
    bounding_boxes: List[Tuple[int, int, int, int]],
    predictions: List[Dict],
    show_confidence: bool = True,
    show_face_id: bool = True
) -> np.ndarray:
    """
    Draw bounding boxes and emotion labels on image.
    
    Args:
        image: Input image as numpy array (RGB format)
        bounding_boxes: List of (x1, y1, x2, y2) coordinates
        predictions: List of prediction dictionaries
        show_confidence: Whether to show confidence scores
        show_face_id: Whether to show face ID
        
    Returns:
        Image with drawn bounding boxes and labels
    """
    # Make a copy to avoid modifying original
    result_image = image.copy()
    
    # Convert RGB to BGR for OpenCV drawing
    if len(result_image.shape) == 3 and result_image.shape[2] == 3:
        result_image = cv2.cvtColor(result_image, cv2.COLOR_RGB2BGR)
    
    for i, (bbox, pred) in enumerate(zip(bounding_boxes, predictions)):
        x1, y1, x2, y2 = bbox
        label = pred['label']
        confidence = pred['confidence']
        face_id = i + 1
        
        # Draw bounding box
        cv2.rectangle(
            result_image,
            (x1, y1),
            (x2, y2),
            BBOX_COLOR,
            BBOX_THICKNESS
        )
        
        # Prepare emotion label text
        if show_confidence:
            emotion_text = f"{label}: {confidence:.2f}"
        else:
            emotion_text = label
        
        # Prepare face ID text
        face_id_text = f"Face {face_id}"
        
        # Get text sizes for background rectangles
        (emotion_width, emotion_height), emotion_baseline = cv2.getTextSize(
            emotion_text,
            cv2.FONT_HERSHEY_SIMPLEX,
            TEXT_FONT_SCALE,
            TEXT_THICKNESS
        )
        
        (face_id_width, face_id_height), face_id_baseline = cv2.getTextSize(
            face_id_text,
            cv2.FONT_HERSHEY_SIMPLEX,
            TEXT_FONT_SCALE,
            TEXT_THICKNESS
        )
        
        # Get image dimensions
        img_height, img_width = result_image.shape[:2]
        
        # Calculate positions
        # Emotion label at top of bounding box
        emotion_y = y1 - emotion_baseline - 2
        emotion_bg_y1 = y1 - emotion_height - emotion_baseline - 5
        emotion_bg_y2 = y1
        
        # Face ID below bounding box (or above if not enough space below)
        face_id_y = y2 + face_id_height + face_id_baseline + 2
        face_id_bg_y1 = y2 + 2
        face_id_bg_y2 = y2 + face_id_height + face_id_baseline + 5
        
        # Check if there's enough space below, if not, place it above the emotion label
        if face_id_bg_y2 >= img_height - 5:
            # Place Face ID above emotion label
            face_id_y = emotion_bg_y1 - face_id_baseline - 2
            face_id_bg_y1 = emotion_bg_y1 - face_id_height - face_id_baseline - 5
            face_id_bg_y2 = emotion_bg_y1
        
        # Draw emotion label background and text (at top)
        cv2.rectangle(
            result_image,
            (x1, emotion_bg_y1),
            (x1 + emotion_width, emotion_bg_y2),
            TEXT_BG_COLOR,
            -1
        )
        cv2.putText(
            result_image,
            emotion_text,
            (x1, emotion_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            TEXT_FONT_SCALE,
            TEXT_COLOR,
            TEXT_THICKNESS,
            cv2.LINE_AA
        )
        
        # Draw face ID background and text (below bounding box)
        if show_face_id:
            cv2.rectangle(
                result_image,
                (x1, face_id_bg_y1),
                (x1 + face_id_width, face_id_bg_y2),
                TEXT_BG_COLOR,
                -1
            )
            cv2.putText(
                result_image,
                face_id_text,
                (x1, face_id_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                TEXT_FONT_SCALE,
                TEXT_COLOR,
                TEXT_THICKNESS,
                cv2.LINE_AA
            )
    
    # Convert back to RGB
    result_image = cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB)
    
    return result_image


def create_results_table(
    bounding_boxes: List[Tuple[int, int, int, int]],
    predictions: List[Dict]
) -> List[Dict]:
    """
    Create a structured results table.
    
    Args:
        bounding_boxes: List of (x1, y1, x2, y2) coordinates
        predictions: List of prediction dictionaries
        
    Returns:
        List of dictionaries with face_id, bbox, label, confidence
    """
    results = []
    for i, (bbox, pred) in enumerate(zip(bounding_boxes, predictions)):
        x1, y1, x2, y2 = bbox
        results.append({
            'face_id': i + 1,
            'x1': x1,
            'y1': y1,
            'x2': x2,
            'y2': y2,
            'label': pred['label'],
            'confidence': f"{pred['confidence']:.4f}"
        })
    
    return results

