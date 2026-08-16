"""
Facial Landmark Detection Module — PHASE 3

Detects 68 facial landmarks using dlib.

Landmarks include:
- Left eye: 36-41 (6 points)
- Right eye: 42-47 (6 points)
- Nose: 27-35 (9 points)
- Mouth: 48-67 (20 points)
- Jaw: 0-16 (17 points)

Input: BGR frame + face bounding box
Output: 68 landmark coordinates, eye regions, mouth region
"""

from __future__ import annotations

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import face_recognition
import dlib


class LandmarkDetector:
    """
    Facial landmark detection using dlib (68-point model).

    Detects 68 facial landmarks for:
    - Eye region extraction
    - Mouth region extraction
    - Head pose estimation
    - Facial expression analysis
    """

    # Landmark indices for different facial regions
    LEFT_EYE_INDICES = list(range(36, 42))      # 36-41
    RIGHT_EYE_INDICES = list(range(42, 48))     # 42-47
    MOUTH_INDICES = list(range(48, 68))         # 48-67
    NOSE_INDICES = list(range(27, 36))          # 27-35
    JAW_INDICES = list(range(0, 17))            # 0-16

    def __init__(self):
        """Initialize landmark detector with dlib model."""
        try:
            self.predictor = dlib.shape_predictor(
                face_recognition.api.face_recognition_models.models.mmod_human_face_detector.model_path
            )
        except:
            # Fallback: use face_recognition's internal predictor
            self.predictor = None
            self._use_face_recognition = True

    def detect(self, frame: np.ndarray, face: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Detect 68 facial landmarks for a given face.

        Args:
            frame: BGR frame (numpy array)
            face: Face dict with keys: top, right, bottom, left

        Returns:
            Dict with landmarks and regions, or None if detection fails
            {
                "landmarks": np.ndarray (68, 2),
                "left_eye": np.ndarray (6, 2),
                "right_eye": np.ndarray (6, 2),
                "mouth": np.ndarray (20, 2),
                "nose": np.ndarray (9, 2),
                "jaw": np.ndarray (17, 2),
            }
        """
        if frame is None or face is None:
            return None

        try:
            # Convert BGR to RGB
            rgb_frame = frame[:, :, ::-1]

            # Extract landmarks using face_recognition (which uses dlib internally)
            landmarks_list = face_recognition.face_landmarks(rgb_frame)

            if not landmarks_list:
                return None

            # Get first face (should match our face)
            landmarks_dict = landmarks_list[0]

            # Convert to numpy array format (68, 2)
            landmarks = self._dict_to_landmarks_array(landmarks_dict)

            if landmarks is None or len(landmarks) == 0:
                return None

            # Extract regions
            result = {
                "landmarks": landmarks,
                "left_eye": landmarks[self.LEFT_EYE_INDICES],
                "right_eye": landmarks[self.RIGHT_EYE_INDICES],
                "mouth": landmarks[self.MOUTH_INDICES],
                "nose": landmarks[self.NOSE_INDICES],
                "jaw": landmarks[self.JAW_INDICES],
            }

            return result

        except Exception as e:
            print(f"[ERROR] Landmark detection failed: {e}")
            return None

    def _dict_to_landmarks_array(self, landmarks_dict: Dict[str, List[Tuple[int, int]]]) -> np.ndarray:
        """
        Convert face_recognition landmarks dict to 68-point array.

        face_recognition returns landmarks as dict:
        {
            'chin': [...],
            'left_eyebrow': [...],
            'right_eyebrow': [...],
            'nose_bridge': [...],
            'nose_tip': [...],
            'left_eye': [...],
            'right_eye': [...],
            'top_lip': [...],
            'bottom_lip': [...]
        }

        Convert to 68-point dlib format.
        """
        try:
            landmarks = []

            # Chin: 0-16 (17 points)
            landmarks.extend(landmarks_dict.get("chin", []))

            # Left eyebrow: 17-21 (5 points)
            landmarks.extend(landmarks_dict.get("left_eyebrow", []))

            # Right eyebrow: 22-26 (5 points)
            landmarks.extend(landmarks_dict.get("right_eyebrow", []))

            # Nose bridge: 27-30 (4 points)
            landmarks.extend(landmarks_dict.get("nose_bridge", []))

            # Nose tip: 31-35 (5 points)
            landmarks.extend(landmarks_dict.get("nose_tip", []))

            # Left eye: 36-41 (6 points)
            landmarks.extend(landmarks_dict.get("left_eye", []))

            # Right eye: 42-47 (6 points)
            landmarks.extend(landmarks_dict.get("right_eye", []))

            # Top lip: 48-60 (13 points)
            top_lip = landmarks_dict.get("top_lip", [])
            landmarks.extend(top_lip)

            # Bottom lip: 61-67 (7 points)
            bottom_lip = landmarks_dict.get("bottom_lip", [])
            # Reverse bottom lip to match dlib order
            landmarks.extend(bottom_lip[::-1] if len(bottom_lip) > 0 else [])

            # Convert to numpy array
            if len(landmarks) >= 68:
                return np.array(landmarks[:68], dtype=np.float32)
            else:
                print(f"[WARNING] Only {len(landmarks)} landmarks detected (expected 68)")
                return np.array(landmarks, dtype=np.float32) if landmarks else None

        except Exception as e:
            print(f"[ERROR] Converting landmarks to array: {e}")
            return None

    def get_eye_regions(self, frame: np.ndarray, landmarks: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """
        Extract eye region images.

        Args:
            frame: BGR frame
            landmarks: Landmarks dict from detect()

        Returns:
            {
                "left_eye": image,
                "right_eye": image,
            }
        """
        try:
            left_eye_points = landmarks["left_eye"]
            right_eye_points = landmarks["right_eye"]

            # Get bounding boxes
            left_bbox = self._get_bbox(left_eye_points)
            right_bbox = self._get_bbox(right_eye_points)

            # Extract regions
            left_eye_img = self._extract_region(frame, left_bbox)
            right_eye_img = self._extract_region(frame, right_bbox)

            return {
                "left_eye": left_eye_img,
                "right_eye": right_eye_img,
                "left_bbox": left_bbox,
                "right_bbox": right_bbox,
            }

        except Exception as e:
            print(f"[ERROR] Extracting eye regions: {e}")
            return {}

    def get_mouth_region(self, frame: np.ndarray, landmarks: Dict[str, Any]) -> Optional[np.ndarray]:
        """
        Extract mouth region image.

        Args:
            frame: BGR frame
            landmarks: Landmarks dict from detect()

        Returns:
            Mouth region image or None
        """
        try:
            mouth_points = landmarks["mouth"]
            bbox = self._get_bbox(mouth_points)
            mouth_img = self._extract_region(frame, bbox)
            return mouth_img

        except Exception as e:
            print(f"[ERROR] Extracting mouth region: {e}")
            return None

    def _get_bbox(self, points: np.ndarray) -> Tuple[int, int, int, int]:
        """
        Get bounding box from landmark points.

        Returns:
            (x_min, y_min, x_max, y_max)
        """
        x_min = int(points[:, 0].min())
        y_min = int(points[:, 1].min())
        x_max = int(points[:, 0].max())
        y_max = int(points[:, 1].max())

        return (x_min, y_min, x_max, y_max)

    def _extract_region(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """
        Extract image region from frame.

        Args:
            frame: BGR frame
            bbox: (x_min, y_min, x_max, y_max)

        Returns:
            Region image
        """
        x_min, y_min, x_max, y_max = bbox
        return frame[y_min:y_max, x_min:x_max]

    def visualize_landmarks(self, frame: np.ndarray, landmarks: Dict[str, Any]) -> np.ndarray:
        """
        Draw landmarks on frame for visualization.

        Args:
            frame: BGR frame
            landmarks: Landmarks dict

        Returns:
            Frame with landmarks drawn
        """
        import cv2

        frame_vis = frame.copy()
        points = landmarks["landmarks"]

        # Draw all landmarks
        for i, (x, y) in enumerate(points):
            cv2.circle(frame_vis, (int(x), int(y)), 2, (0, 255, 0), -1)
            # Optionally draw index
            # cv2.putText(frame_vis, str(i), (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 0, 0))

        # Draw eye regions in blue
        left_eye = landmarks["left_eye"]
        right_eye = landmarks["right_eye"]

        for eye in [left_eye, right_eye]:
            for i in range(len(eye)):
                p1 = tuple(eye[i].astype(int))
                p2 = tuple(eye[(i + 1) % len(eye)].astype(int))
                cv2.line(frame_vis, p1, p2, (255, 0, 0), 2)

        # Draw mouth region in red
        mouth = landmarks["mouth"]
        for i in range(len(mouth)):
            p1 = tuple(mouth[i].astype(int))
            p2 = tuple(mouth[(i + 1) % len(mouth)].astype(int))
            cv2.line(frame_vis, p1, p2, (0, 0, 255), 2)

        return frame_vis
