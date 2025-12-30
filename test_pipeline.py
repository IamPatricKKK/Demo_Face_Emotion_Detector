"""Simple test script to verify the pipeline works."""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

import numpy as np
from PIL import Image

from src.detectors.opencv_detector import OpenCVFaceDetector
from src.models.model_loader import load_model
from src.pipeline.inference import run_emotion_detection_pipeline
from src.utils.config import get_device


def test_pipeline():
    """Test the emotion detection pipeline with a dummy image."""
    print("Testing Emotion Detection Pipeline...")
    print("=" * 50)
    
    # Create a dummy test image (random RGB image)
    print("1. Creating dummy test image...")
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    print(f"   ✓ Test image created: {test_image.shape}")
    
    # Initialize detector
    print("\n2. Initializing face detector...")
    try:
        detector = OpenCVFaceDetector()
        print("   ✓ OpenCV detector initialized")
    except Exception as e:
        print(f"   ✗ Failed to initialize detector: {e}")
        return False
    
    # Load model
    print("\n3. Loading emotion model...")
    try:
        device = get_device()
        model, has_weights = load_model(device=device)
        print(f"   ✓ Model loaded on {device}")
        print(f"   {'  ⚠ Using random weights (demo mode)' if not has_weights else '  ✓ Using fine-tuned weights'}")
    except Exception as e:
        print(f"   ✗ Failed to load model: {e}")
        return False
    
    # Run pipeline
    print("\n4. Running emotion detection pipeline...")
    try:
        face_images, bounding_boxes, predictions, inference_time = \
            run_emotion_detection_pipeline(
                test_image,
                detector,
                model,
                device
            )
        
        print(f"   ✓ Pipeline completed in {inference_time:.2f}s")
        print(f"   ✓ Detected {len(face_images)} face(s)")
        
        if len(face_images) > 0:
            print("\n5. Predictions:")
            for i, (bbox, pred) in enumerate(zip(bounding_boxes, predictions)):
                x1, y1, x2, y2 = bbox
                print(f"   Face {i+1}:")
                print(f"     BBox: ({x1}, {y1}, {x2}, {y2})")
                print(f"     Emotion: {pred['label']}")
                print(f"     Confidence: {pred['confidence']:.4f}")
        else:
            print("   ⚠ No faces detected (expected for random image)")
        
    except Exception as e:
        print(f"   ✗ Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n" + "=" * 50)
    print("✓ Pipeline test completed successfully!")
    print("\nNote: This test uses a random image, so no faces may be detected.")
    print("To test with real images, use the Streamlit app:")
    print("  streamlit run app/streamlit_app.py")
    
    return True


if __name__ == "__main__":
    success = test_pipeline()
    sys.exit(0 if success else 1)

