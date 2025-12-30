"""OpenCV Haar Cascade face detector (fallback option)."""

from typing import List, Tuple, Optional
import numpy as np
import cv2
from pathlib import Path


class OpenCVFaceDetector:
    """Face detector using OpenCV Haar Cascade (fallback)."""
    
    def __init__(self, cascade_path: Optional[str] = None):
        """
        Initialize OpenCV face detector.
        
        Args:
            cascade_path: Path to Haar cascade XML file.
                         If None, uses default OpenCV frontal face cascade.
        """
        if cascade_path is None:
            # Try to use OpenCV's built-in cascade
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        
        cascade_path = Path(cascade_path)
        if not cascade_path.exists():
            raise FileNotFoundError(f"Cascade file not found: {cascade_path}")
        
        self.detector = cv2.CascadeClassifier(str(cascade_path))
        if self.detector.empty():
            raise RuntimeError(f"Failed to load cascade: {cascade_path}")
    
    def detect_faces(
        self,
        image: np.ndarray,
        scale_factor: float = 1.1,
        min_neighbors: int = 5,
        min_size: Tuple[int, int] = (30, 30)
    ) -> Tuple[List[np.ndarray], List[Tuple[int, int, int, int]]]:
        """
        Detect faces in an image.
        
        Args:
            image: Input image as numpy array (RGB or BGR format)
            scale_factor: Parameter specifying how much the image size is reduced
            min_neighbors: Minimum number of neighbors for detection
            min_size: Minimum face size (width, height)
            
        Returns:
            Tuple of (face_images, bounding_boxes)
            - face_images: List of cropped face images
            - bounding_boxes: List of (x1, y1, x2, y2) coordinates
        """
        # Convert RGB to grayscale for detection
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Detect faces
        faces = self.detector.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=min_size
        )
        
        if len(faces) == 0:
            return [], []
        
        face_images = []
        bounding_boxes = []
        
        for (x, y, w, h) in faces:
            x1, y1 = x, y
            x2, y2 = x + w, y + h
            
            # Ensure coordinates are within image bounds
            img_h, img_w = image.shape[:2]
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(img_w, x2)
            y2 = min(img_h, y2)
            
            # Crop face
            face_crop = image[y1:y2, x1:x2]
            
            if face_crop.size > 0:
                face_images.append(face_crop)
                bounding_boxes.append((x1, y1, x2, y2))
        
        return face_images, bounding_boxes
    
    def is_available(self) -> bool:
        """Check if OpenCV detector is available."""
        return True

