"""UI utility functions for Streamlit app."""

import streamlit as st
from typing import Optional
import numpy as np


def get_device() -> str:
    """Get available device (cuda or cpu)."""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def initialize_session_state():
    """Initialize Streamlit session state variables."""
    if "model_loaded" not in st.session_state:
        st.session_state.model_loaded = False
    if "model" not in st.session_state:
        st.session_state.model = None
    if "has_real_weights" not in st.session_state:
        st.session_state.has_real_weights = False
    if "device" not in st.session_state:
        st.session_state.device = get_device()


def load_model_if_needed(detector_type: str, device: str):
    """Load model if not already loaded or if settings changed."""
    from src.models.model_loader import load_model
    from src.utils.config import MODEL_NAME, NUM_CLASSES
    
    # Check if we need to reload
    need_reload = (
        not st.session_state.model_loaded or
        st.session_state.device != device
    )
    
    if need_reload:
        with st.spinner("Loading emotion model..."):
            model, has_weights = load_model(
                model_name=MODEL_NAME,
                num_classes=NUM_CLASSES,
                device=device,
                use_random_weights=False
            )
            st.session_state.model = model
            st.session_state.has_real_weights = has_weights
            st.session_state.model_loaded = True
            st.session_state.device = device


def get_detector(detector_type: str, device: str):
    """Get face detector instance."""
    if detector_type == "MTCNN":
        try:
            from src.detectors.mtcnn_detector import MTCNNFaceDetector
            return MTCNNFaceDetector(device=device)
        except ImportError:
            st.warning("⚠ MTCNN not available. Falling back to OpenCV detector.")
            from src.detectors.opencv_detector import OpenCVFaceDetector
            return OpenCVFaceDetector()
    else:  # OpenCV
        from src.detectors.opencv_detector import OpenCVFaceDetector
        return OpenCVFaceDetector()

