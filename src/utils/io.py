"""I/O utilities for loading and saving images."""

from pathlib import Path
from typing import Optional, Union
import numpy as np
from PIL import Image
import cv2


def load_image(image_path: Union[str, Path]) -> np.ndarray:
    """
    Load an image from file path.
    
    Args:
        image_path: Path to the image file
        
    Returns:
        Image as numpy array in RGB format
    """
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    # Load with PIL to ensure RGB format
    pil_image = Image.open(image_path).convert("RGB")
    return np.array(pil_image)


def load_image_from_bytes(image_bytes: bytes) -> np.ndarray:
    """
    Load an image from bytes (e.g., from Streamlit upload).
    
    Args:
        image_bytes: Image data as bytes
        
    Returns:
        Image as numpy array in RGB format
    """
    import io
    pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return np.array(pil_image)


def save_image(image: np.ndarray, output_path: Union[str, Path]) -> None:
    """
    Save an image to file.
    
    Args:
        image: Image as numpy array
        output_path: Path to save the image
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert RGB to BGR for OpenCV if needed
    if len(image.shape) == 3 and image.shape[2] == 3:
        # Assume RGB, convert to BGR for OpenCV
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    else:
        image_bgr = image
    
    cv2.imwrite(str(output_path), image_bgr)


def ensure_rgb(image: np.ndarray) -> np.ndarray:
    """
    Ensure image is in RGB format.
    
    Args:
        image: Image as numpy array
        
    Returns:
        Image in RGB format
    """
    if len(image.shape) == 2:
        # Grayscale, convert to RGB
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        # RGBA, convert to RGB
        return cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    elif image.shape[2] == 3:
        # Check if BGR, convert to RGB
        # For safety, we'll assume it's already RGB if it's 3-channel
        return image
    else:
        raise ValueError(f"Unsupported image format with shape: {image.shape}")

