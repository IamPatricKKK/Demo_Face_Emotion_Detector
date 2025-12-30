"""Streamlit UI for Customer Emotion Detection."""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import streamlit as st
import numpy as np
from PIL import Image

from app.ui_utils import (
    initialize_session_state,
    load_model_if_needed,
    get_detector,
    get_device
)
from src.pipeline.inference import run_emotion_detection_pipeline
from src.pipeline.visualize import draw_emotion_results, create_results_table
from src.utils.io import load_image_from_bytes, ensure_rgb
from src.utils.config import EMOTION_CLASSES


# Page configuration
st.set_page_config(
    page_title="Customer Emotion Detection",
    page_icon="😊",
    layout="wide"
)

# Initialize session state
initialize_session_state()

# Title and description
st.title("😊 Customer Emotion Detection")
st.markdown("""
Upload an image to detect emotions in all faces. The system will:
1. Detect all faces in the image
2. Classify emotions for each face
3. Display results with bounding boxes and labels
""")

# Sidebar for settings
st.sidebar.header("⚙️ Settings")

# Device selection
available_device = get_device()
device_options = ["cpu"]
if available_device == "cuda":
    device_options.append("cuda")

selected_device = st.sidebar.selectbox(
    "Device",
    device_options,
    index=0 if available_device == "cpu" else 1
)

# Detector selection
detector_type = st.sidebar.selectbox(
    "Face Detector",
    ["MTCNN", "OpenCV"],
    help="MTCNN is more accurate but requires facenet-pytorch. OpenCV is a fallback option."
)

# Load model
load_model_if_needed(detector_type, selected_device)

# Show model status
if st.session_state.has_real_weights:
    st.sidebar.success("✓ Model weights loaded")
else:
    st.sidebar.warning("⚠ Using random weights (demo mode)")

# Main content area
col1, col2 = st.columns(2)

with col1:
    st.subheader("📤 Upload Image")
    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=["jpg", "jpeg", "png"],
        help="Upload an image containing one or more faces"
    )
    
    if uploaded_file is not None:
        # Display uploaded image
        image_bytes = uploaded_file.read()
        image = load_image_from_bytes(image_bytes)
        image = ensure_rgb(image)
        
        st.image(image, caption="Uploaded Image", use_container_width=True)
        
        # Run button
        if st.button("🔍 Run Emotion Detection", type="primary"):
            if st.session_state.model is None:
                st.error("Model not loaded. Please check the settings.")
            else:
                with st.spinner("Processing image..."):
                    # Get detector
                    detector = get_detector(detector_type, selected_device)
                    
                    # Run pipeline
                    face_images, bounding_boxes, predictions, inference_time = \
                        run_emotion_detection_pipeline(
                            image,
                            detector,
                            st.session_state.model,
                            selected_device
                        )
                    
                    # Display results
                    if len(face_images) == 0:
                        st.warning("⚠️ No faces detected in the image.")
                    else:
                        # Draw results on image
                        result_image = draw_emotion_results(
                            image,
                            bounding_boxes,
                            predictions,
                            show_confidence=True
                        )
                        
                        # Display result image
                        st.subheader("📊 Results")
                        st.image(result_image, caption="Detection Results", use_container_width=True)
                        
                        # Display statistics
                        st.success(f"✓ Detected {len(face_images)} face(s) in {inference_time:.2f} seconds")
                        
                        # Create results table
                        results_table = create_results_table(bounding_boxes, predictions)
                        
                        # Display table
                        st.subheader("📋 Detailed Results")
                        import pandas as pd
                        df = pd.DataFrame(results_table)
                        st.dataframe(df, use_container_width=True)
                        
                        # Display emotion distribution
                        st.subheader("📈 Emotion Distribution")
                        emotion_counts = {}
                        for pred in predictions:
                            label = pred['label']
                            emotion_counts[label] = emotion_counts.get(label, 0) + 1
                        
                        if emotion_counts:
                            emotion_df = pd.DataFrame({
                                'Emotion': list(emotion_counts.keys()),
                                'Count': list(emotion_counts.values())
                            })
                            st.bar_chart(emotion_df.set_index('Emotion'))

with col2:
    st.subheader("ℹ️ Information")
    st.markdown("""
    ### Supported Emotions
    - 😊 Happy
    - 😐 Neutral
    - 😠 Angry
    - 😢 Sad
    - 😲 Surprise
    - 🤢 Disgust
    
    ### How to Use
    1. Upload an image (JPG/PNG)
    2. Select face detector (MTCNN recommended)
    3. Select device (CPU/CUDA)
    4. Click "Run Emotion Detection"
    5. View results with bounding boxes and labels
    
    ### Model Weights
    To use fine-tuned weights:
    1. Place your model file at `weights/emotion_resnet.pt`
    2. The model should be a ResNet18/50 with 6 output classes
    3. Reload the page to load the weights
    """)
    
    # Show system info
    with st.expander("🔧 System Information"):
        st.code(f"""
Device: {selected_device}
Detector: {detector_type}
Model: ResNet18
Classes: {len(EMOTION_CLASSES)}
Weights Loaded: {st.session_state.has_real_weights}
        """)

# Footer
st.markdown("---")
st.markdown("**Customer Emotion Detection System** | Built with Streamlit & PyTorch")

