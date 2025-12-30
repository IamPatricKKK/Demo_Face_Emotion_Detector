"""Face detection modules."""

from src.detectors.mtcnn_detector import MTCNNFaceDetector
from src.detectors.opencv_detector import OpenCVFaceDetector

__all__ = ["MTCNNFaceDetector", "OpenCVFaceDetector"]

