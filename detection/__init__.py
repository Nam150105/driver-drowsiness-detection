"""Detection package."""

from .face_detector import FaceDetector
from .eye_detector import EyeDetector
from .mouth_detector import MouthDetector

__all__ = ["FaceDetector", "EyeDetector", "MouthDetector"]
