"""ResNet-based emotion classification model."""

import torch
import torch.nn as nn
from torchvision import models
from typing import Optional

from src.utils.config import NUM_CLASSES, MODEL_NAME


class EmotionResNet(nn.Module):
    """ResNet model fine-tuned for emotion classification."""
    
    def __init__(
        self,
        model_name: str = MODEL_NAME,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True
    ):
        """
        Initialize ResNet model for emotion classification.
        
        Args:
            model_name: ResNet architecture ('resnet18' or 'resnet50')
            num_classes: Number of emotion classes
            pretrained: Whether to use ImageNet pretrained weights
        """
        super(EmotionResNet, self).__init__()
        
        # Load pretrained ResNet
        if model_name == "resnet18":
            resnet = models.resnet18(pretrained=pretrained)
            num_features = resnet.fc.in_features
        elif model_name == "resnet50":
            resnet = models.resnet50(pretrained=pretrained)
            num_features = resnet.fc.in_features
        else:
            raise ValueError(f"Unsupported model: {model_name}")
        
        # Replace the final fully connected layer
        resnet.fc = nn.Linear(num_features, num_classes)
        
        self.model = resnet
        self.model_name = model_name
        self.num_classes = num_classes
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, 3, 224, 224)
            
        Returns:
            Logits tensor of shape (batch_size, num_classes)
        """
        return self.model(x)
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict class probabilities.
        
        Args:
            x: Input tensor of shape (batch_size, 3, 224, 224)
            
        Returns:
            Probability tensor of shape (batch_size, num_classes)
        """
        with torch.no_grad():
            logits = self.forward(x)
            probs = torch.softmax(logits, dim=1)
        return probs
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict class labels.
        
        Args:
            x: Input tensor of shape (batch_size, 3, 224, 224)
            
        Returns:
            Predicted class indices of shape (batch_size,)
        """
        with torch.no_grad():
            logits = self.forward(x)
            preds = torch.argmax(logits, dim=1)
        return preds

