"""
Face Detection Module — PHASE 2

Detects faces in OpenCV frames using face-recognition library.

Features:
- Detects single or multiple faces
- Handles NO_FACE cases
- Selects largest face if multiple faces detected
- Returns face locations as dict with bounding box coordinates

Input: BGR frame from OpenCV
Output: List of face locations (top, right, bottom, left)
"""

from __future__ import annotations

import numpy as np
from typing import Any, Dict, List, Optional
import face_recognition


class FaceDetector:
    """
    Face detection using face-recognition library (dlib-based).
    
    Uses HOG (Histogram of Oriented Gradients) for CPU-based detection.
    For GPU support, would need to use `model="cnn"` (requires CUDA).
    """

    def __init__(self, model: str = "hog"):
        """
        Initialize face detector.

        Args:
            model: Detection model - "hog" (CPU, fast) or "cnn" (GPU, accurate)
                  MVP uses "hog" for compatibility
        """
        self.model = model
        if model not in ("hog", "cnn"):
            raise ValueError(f"Invalid model: {model}. Use 'hog' or 'cnn'")

    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect faces in a frame.

        Args:
            frame: OpenCV frame (BGR, numpy array)

        Returns:
            List of face locations. Each face is a dict with:
            {
                "top": int,
                "right": int,
                "bottom": int,
                "left": int,
                "width": int,
                "height": int,
                "area": int
            }
            Empty list if no faces detected (NO_FACE).
        """
        if frame is None or frame.size == 0:
            return []

        try:
            # Convert BGR to RGB for face-recognition (expects RGB)
            rgb_frame = frame[:, :, ::-1]

            # Detect faces using face-recognition
            # Returns list of tuples: (top, right, bottom, left)
            face_locations = face_recognition.face_locations(rgb_frame, model=self.model)

            if not face_locations:
                return []

            # Convert to dict format and calculate dimensions
            faces = []
            for top, right, bottom, left in face_locations:
                width = right - left
                height = bottom - top
                area = width * height

                face_dict = {
                    "top": int(top),
                    "right": int(right),
                    "bottom": int(bottom),
                    "left": int(left),
                    "width": width,
                    "height": height,
                    "area": area,
                }
                faces.append(face_dict)

            # If multiple faces, sort by area (largest first)
            if len(faces) > 1:
                faces.sort(key=lambda f: f["area"], reverse=True)

            return faces

        except Exception as e:
            print(f"[ERROR] Face detection failed: {e}")
            return []

    def get_largest_face(self, frame: np.ndarray) -> Optional[Dict[str, Any]]:
        """
        Get the largest face in frame.

        Useful for MVP where we focus on one person.

        Args:
            frame: OpenCV frame

        Returns:
            Largest face dict or None if no faces detected
        """
        faces = self.detect(frame)
        return faces[0] if faces else None

    def get_face_count(self, frame: np.ndarray) -> int:
        """
        Get number of faces detected.

        Args:
            frame: OpenCV frame

        Returns:
            Number of faces
        """
        return len(self.detect(frame))

    def get_eye_state(self, face: Dict[str, Any]) -> Dict[str, Any]:
        """
        Placeholder for eye-related metrics.
        
        Implemented in PHASE 4 (EAR) and PHASE 5 (eye state).
        """
        return {"ear": 0.0, "blink_state": False}

    def get_mouth_state(self, face: Dict[str, Any]) -> Dict[str, Any]:
        """
        Placeholder for mouth-related metrics.
        
        Implemented in PHASE 7 (MAR).
        """
        return {"mar": 0.0}
