"""MTCNN face detector implementation."""

from typing import List, Tuple, Optional
import numpy as np
from PIL import Image

try:
    from facenet_pytorch import MTCNN
    MTCNN_AVAILABLE = True
except ImportError:
    MTCNN_AVAILABLE = False

from src.utils.config import (
    MTCNN_MIN_FACE_SIZE,
    MTCNN_THRESHOLDS,
    MTCNN_FACTOR
)


class MTCNNFaceDetector:
    """Face detector using MTCNN from facenet-pytorch."""
    
    def __init__(
        self,
        min_face_size: int = MTCNN_MIN_FACE_SIZE,
        thresholds: List[float] = None,
        factor: float = MTCNN_FACTOR,
        device: str = "cpu"
    ):
        """
        Initialize MTCNN detector.
        
        Args:
            min_face_size: Minimum face size to detect
            thresholds: Detection thresholds for 3 stages
            factor: Scale factor for image pyramid
            device: Device to run on ('cpu' or 'cuda')
        """
        if not MTCNN_AVAILABLE:
            raise ImportError(
                "MTCNN not available. Install with: pip install facenet-pytorch"
            )
        
        if thresholds is None:
            thresholds = MTCNN_THRESHOLDS
        
        self.detector = MTCNN(
            min_face_size=min_face_size,
            thresholds=thresholds,
            factor=factor,
            device=device
        )
        self.device = device
    
    def detect_faces(
        self,
        image: np.ndarray
    ) -> Tuple[List[np.ndarray], List[Tuple[int, int, int, int]]]:
        """
        Detect faces in an image.
        
        Args:
            image: Input image as numpy array (RGB format)
            
        Returns:
            Tuple of (face_images, bounding_boxes)
            - face_images: List of cropped face images
            - bounding_boxes: List of (x1, y1, x2, y2) coordinates
        """
        # Convert numpy array to PIL Image
        if isinstance(image, np.ndarray):
            pil_image = Image.fromarray(image)
        else:
            pil_image = image
        
        # Detect faces and landmarks
        boxes, probs, landmarks = self.detector.detect(pil_image, landmarks=True)
        
        if boxes is None or len(boxes) == 0:
            return [], []
        
        face_images = []
        bounding_boxes = []
        
        for box in boxes:
            x1, y1, x2, y2 = box.astype(int)
            # Ensure coordinates are within image bounds
            h, w = image.shape[:2]
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)
            
            # Crop face
            face_crop = image[y1:y2, x1:x2]
            
            if face_crop.size > 0:
                face_images.append(face_crop)
                bounding_boxes.append((x1, y1, x2, y2))
        
        return face_images, bounding_boxes
    
    def is_available(self) -> bool:
        """Check if MTCNN is available."""
        return MTCNN_AVAILABLE

