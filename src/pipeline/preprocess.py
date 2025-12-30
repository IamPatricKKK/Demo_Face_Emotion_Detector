"""Image preprocessing utilities for emotion detection."""

import numpy as np
import torch
from torchvision import transforms
from PIL import Image
from typing import Union, List

from src.utils.config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD


def get_preprocess_transform() -> transforms.Compose:
    """
    Get preprocessing transform for emotion classification.
    
    Returns:
        torchvision transform pipeline
    """
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])


def preprocess_face(
    face_image: Union[np.ndarray, Image.Image],
    transform: transforms.Compose = None
) -> torch.Tensor:
    """
    Preprocess a single face image for model input.
    
    Args:
        face_image: Face image as numpy array or PIL Image
        transform: Optional transform pipeline (uses default if None)
        
    Returns:
        Preprocessed tensor of shape (1, 3, 224, 224)
    """
    if transform is None:
        transform = get_preprocess_transform()
    
    # Convert numpy array to PIL Image if needed
    if isinstance(face_image, np.ndarray):
        # Ensure RGB format
        if len(face_image.shape) == 3 and face_image.shape[2] == 3:
            pil_image = Image.fromarray(face_image)
        else:
            raise ValueError(f"Unsupported image format: {face_image.shape}")
    else:
        pil_image = face_image
    
    # Apply transforms
    tensor = transform(pil_image)
    
    # Add batch dimension
    tensor = tensor.unsqueeze(0)
    
    return tensor


def preprocess_faces(
    face_images: List[np.ndarray],
    transform: transforms.Compose = None
) -> torch.Tensor:
    """
    Preprocess multiple face images for batch inference.
    
    Args:
        face_images: List of face images as numpy arrays
        transform: Optional transform pipeline (uses default if None)
        
    Returns:
        Preprocessed tensor of shape (batch_size, 3, 224, 224)
    """
    if transform is None:
        transform = get_preprocess_transform()
    
    tensors = []
    for face_image in face_images:
        # Convert numpy array to PIL Image
        if isinstance(face_image, np.ndarray):
            if len(face_image.shape) == 3 and face_image.shape[2] == 3:
                pil_image = Image.fromarray(face_image)
            else:
                raise ValueError(f"Unsupported image format: {face_image.shape}")
        else:
            pil_image = face_image
        
        # Apply transforms
        tensor = transform(pil_image)
        tensors.append(tensor)
    
    # Stack into batch
    batch_tensor = torch.stack(tensors)
    
    return batch_tensor

