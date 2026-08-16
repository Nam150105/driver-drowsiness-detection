"""
Drowsiness Processor

Main computer vision pipeline:
- Face detection
- Landmark extraction
- EAR / MAR / PERCLOS calculation
- Drowsiness scoring
- State management
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Dict, Tuple
import numpy as np
from detection.face_detector import FaceDetector
from detection.landmark_detector import LandmarkDetector
from config.settings import get_settings


@dataclass
class DrowsinessResult:
    """Result of drowsiness analysis."""

    face_detected: bool
    face_count: int
    ear_left: float
    ear_right: float
    ear_avg: float
    eye_state: str  # OPEN, CLOSED
    eye_closure_duration: float  # seconds
    mar: float
    mouth_state: str  # OPEN, CLOSED, NORMAL
    perclos: float  # percent
    pitch: float  # degrees
    yaw: float
    roll: float
    score: int  # 0-100
    status: str  # NORMAL, WARNING, DANGER, NO_FACE
    reasons: List[str]
    timestamp: str

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "face_detected": self.face_detected,
            "face_count": self.face_count,
            "ear_left": round(self.ear_left, 3),
            "ear_right": round(self.ear_right, 3),
            "ear_avg": round(self.ear_avg, 3),
            "eye_state": self.eye_state,
            "eye_closure_duration": round(self.eye_closure_duration, 2),
            "mar": round(self.mar, 3),
            "mouth_state": self.mouth_state,
            "perclos": round(self.perclos, 1),
            "pitch": round(self.pitch, 1),
            "yaw": round(self.yaw, 1),
            "roll": round(self.roll, 1),
            "score": self.score,
            "status": self.status,
            "reasons": self.reasons,
            "timestamp": self.timestamp,
        }


class DrowsinessProcessor:
    """
    Main CV processing pipeline.

    Orchestrates face detection, landmarks, measurements, and scoring.
    """

    def __init__(self):
        """Initialize processor."""
        self.face_detector = FaceDetector(model="hog")
        self.landmark_detector = LandmarkDetector()
        self.settings = get_settings()

        # State tracking for temporal analysis
        self.last_eye_state = "OPEN"
        self.eye_closure_start_time = None
        self.eye_closure_duration = 0.0

        # PERCLOS tracking
        self.perclos_window = []  # List of (timestamp, is_closed)
        self.perclos_observation_time = 60.0  # seconds

    def process_frame(self, frame: np.ndarray) -> DrowsinessResult:
        """
        Process a single frame through the full pipeline.

        Args:
            frame: BGR image from camera

        Returns:
            DrowsinessResult with all metrics
        """
        from datetime import datetime
        import time

        timestamp = datetime.now().isoformat()

        # Default result
        result = DrowsinessResult(
            face_detected=False,
            face_count=0,
            ear_left=0.0,
            ear_right=0.0,
            ear_avg=0.0,
            eye_state="UNKNOWN",
            eye_closure_duration=0.0,
            mar=0.0,
            mouth_state="UNKNOWN",
            perclos=0.0,
            pitch=0.0,
            yaw=0.0,
            roll=0.0,
            score=0,
            status="NO_FACE",
            reasons=[],
            timestamp=timestamp,
        )

        # Detect faces
        try:
            faces = self.face_detector.detect(frame)
        except Exception as e:
            print(f"[ERROR] Face detection failed: {e}")
            return result

        if not faces:
            return result

        result.face_detected = True
        result.face_count = len(faces)

        # Use largest face
        largest_face = max(faces, key=lambda f: f.get("area", 0))

        # Detect landmarks
        try:
            landmarks_result = self.landmark_detector.detect(frame, largest_face)
            if landmarks_result is None:
                return result

            landmarks = landmarks_result.get("landmarks")
            if landmarks is None or len(landmarks) == 0:
                return result

        except Exception as e:
            print(f"[ERROR] Landmark detection failed: {e}")
            return result

        # Extract eye regions and calculate EAR
        try:
            eye_regions = self.landmark_detector.get_eye_regions(frame, landmarks)
            left_eye_points = landmarks[36:42]  # Left eye indices
            right_eye_points = landmarks[42:48]  # Right eye indices

            # Calculate EAR (placeholder - import from analysis module)
            result.ear_left = self._calculate_ear(left_eye_points)
            result.ear_right = self._calculate_ear(right_eye_points)
            result.ear_avg = (result.ear_left + result.ear_right) / 2.0

        except Exception as e:
            print(f"[ERROR] EAR calculation failed: {e}")

        # Extract mouth region and calculate MAR
        try:
            mouth_points = landmarks[48:68]  # Mouth indices
            result.mar = self._calculate_mar(mouth_points)
        except Exception as e:
            print(f"[ERROR] MAR calculation failed: {e}")

        # Calculate head pose
        try:
            result.pitch, result.yaw, result.roll = self._calculate_head_pose(
                landmarks, frame.shape
            )
        except Exception as e:
            print(f"[ERROR] Head pose calculation failed: {e}")

        # Update eye state and closure duration
        ear_threshold = self.settings.get("detection", "ear_threshold", 0.25)
        if result.ear_avg < ear_threshold:
            result.eye_state = "CLOSED"
            if self.last_eye_state == "OPEN":
                self.eye_closure_start_time = time.time()
            result.eye_closure_duration = (
                time.time() - self.eye_closure_start_time
                if self.eye_closure_start_time
                else 0.0
            )
        else:
            result.eye_state = "OPEN"
            self.eye_closure_duration = 0.0
            self.eye_closure_start_time = None

        self.last_eye_state = result.eye_state

        # Update PERCLOS
        current_time = time.time()
        self.perclos_window.append((current_time, result.eye_state == "CLOSED"))
        # Remove old entries outside observation window
        self.perclos_window = [
            (t, is_closed)
            for t, is_closed in self.perclos_window
            if current_time - t <= self.perclos_observation_time
        ]

        if self.perclos_window:
            closed_count = sum(1 for _, is_closed in self.perclos_window if is_closed)
            result.perclos = (closed_count / len(self.perclos_window)) * 100.0
        else:
            result.perclos = 0.0

        # Calculate mouth state
        mar_threshold = self.settings.get("detection", "mar_threshold", 0.60)
        if result.mar > mar_threshold:
            result.mouth_state = "OPEN"
        else:
            result.mouth_state = "NORMAL"

        # Calculate drowsiness score
        result.score, result.status, result.reasons = self._calculate_score(result)

        return result

    def _calculate_ear(self, eye_points: np.ndarray) -> float:
        """
        Calculate Eye Aspect Ratio.

        Args:
            eye_points: 6 points of eye (2D coordinates)

        Returns:
            EAR value
        """
        try:
            if len(eye_points) < 6:
                return 0.0

            # Distance between eye points
            # EAR = (||P2-P6|| + ||P3-P5||) / (2 * ||P1-P4||)
            p1 = eye_points[0]  # Inner corner
            p2 = eye_points[1]  # Top
            p3 = eye_points[2]  # Outer top
            p4 = eye_points[3]  # Outer corner
            p5 = eye_points[4]  # Outer bottom
            p6 = eye_points[5]  # Bottom

            dist_vertical_1 = np.linalg.norm(p2 - p6)
            dist_vertical_2 = np.linalg.norm(p3 - p5)
            dist_horizontal = np.linalg.norm(p1 - p4)

            if dist_horizontal == 0:
                return 0.0

            ear = (dist_vertical_1 + dist_vertical_2) / (2.0 * dist_horizontal)
            return float(ear)

        except Exception as e:
            print(f"[ERROR] EAR calculation error: {e}")
            return 0.0

    def _calculate_mar(self, mouth_points: np.ndarray) -> float:
        """
        Calculate Mouth Aspect Ratio.

        Args:
            mouth_points: Points describing mouth

        Returns:
            MAR value
        """
        try:
            if len(mouth_points) < 20:
                return 0.0

            # Simplified MAR calculation
            # Using key mouth points
            top_points = mouth_points[2:4]  # Top of mouth
            bottom_points = mouth_points[6:8]  # Bottom of mouth
            left_points = mouth_points[0]  # Left corner
            right_points = mouth_points[6]  # Right corner

            vertical_dist = np.mean([np.linalg.norm(t - b) for t, b in zip(top_points, bottom_points)])
            horizontal_dist = np.linalg.norm(left_points - right_points)

            if horizontal_dist == 0:
                return 0.0

            mar = vertical_dist / horizontal_dist
            return float(mar)

        except Exception as e:
            print(f"[ERROR] MAR calculation error: {e}")
            return 0.0

    def _calculate_head_pose(
        self, landmarks: np.ndarray, frame_shape: Tuple[int, int, int]
    ) -> Tuple[float, float, float]:
        """
        Calculate head pose (pitch, yaw, roll) in degrees.

        Simplified using eye and nose positions.

        Args:
            landmarks: 68 facial landmarks
            frame_shape: (height, width, channels)

        Returns:
            (pitch, yaw, roll) in degrees
        """
        try:
            if len(landmarks) < 36:
                return 0.0, 0.0, 0.0

            # Nose tip
            nose = landmarks[30]
            # Left eye center
            left_eye = np.mean(landmarks[36:42], axis=0)
            # Right eye center
            right_eye = np.mean(landmarks[42:48], axis=0)

            # Calculate angles (simplified)
            eye_center = (left_eye + right_eye) / 2.0
            dx = right_eye[0] - left_eye[0]
            dy = right_eye[1] - left_eye[1]

            # Yaw (horizontal head rotation)
            yaw = np.degrees(np.arctan2(dx, np.linalg.norm([dx, dy])))

            # Pitch (vertical head tilt) - use nose vs eye center
            nose_to_eyes_dy = eye_center[1] - nose[1]
            nose_to_eyes_dx = eye_center[0] - nose[0]
            pitch = np.degrees(np.arctan2(nose_to_eyes_dy, np.linalg.norm([nose_to_eyes_dx, nose_to_eyes_dy])))

            # Roll (head tilt) - simplified
            roll = 0.0

            return float(pitch), float(yaw), float(roll)

        except Exception as e:
            print(f"[ERROR] Head pose calculation error: {e}")
            return 0.0, 0.0, 0.0

    def _calculate_score(self, result: DrowsinessResult) -> Tuple[int, str, List[str]]:
        """
        Calculate drowsiness score.

        Args:
            result: Current drowsiness result

        Returns:
            (score, status, reasons)
        """
        score = 0
        reasons = []

        # Get weights from settings
        ear_weight = self.settings.get("scoring", "eye_closure_weight", 40)
        perclos_weight = self.settings.get("scoring", "perclos_weight", 30)
        yawning_weight = self.settings.get("scoring", "yawning_weight", 15)
        pose_weight = self.settings.get("scoring", "head_pose_weight", 15)

        # EAR - eye closure
        ear_threshold = self.settings.get("detection", "ear_threshold", 0.25)
        if result.ear_avg < ear_threshold:
            ear_score = min(ear_weight, int(ear_weight * (1.0 - result.ear_avg / ear_threshold)))
            score += ear_score
            reasons.append("eyes_closed")

        # PERCLOS
        perclos_threshold = self.settings.get("detection", "perclos_threshold", 20.0)
        if result.perclos > perclos_threshold:
            perclos_score = min(
                perclos_weight, int(perclos_weight * (result.perclos / 100.0))
            )
            score += perclos_score
            reasons.append("high_perclos")

        # MAR - yawning
        mar_threshold = self.settings.get("detection", "mar_threshold", 0.60)
        if result.mar > mar_threshold:
            yaw_score = min(yawning_weight, int(yawning_weight * (result.mar / 1.0)))
            score += yaw_score
            reasons.append("yawning")

        # Head pose
        if abs(result.pitch) > 30 or abs(result.yaw) > 30:
            pose_score = min(pose_weight, int(pose_weight * 0.5))
            score += pose_score
            reasons.append("abnormal_head_pose")

        # Clamp score to 0-100
        score = min(100, max(0, score))

        # Determine status
        warning_threshold = self.settings.get("scoring", "warning_score", 31)
        danger_threshold = self.settings.get("scoring", "danger_score", 61)

        if score >= danger_threshold:
            status = "DANGER"
        elif score >= warning_threshold:
            status = "WARNING"
        else:
            status = "NORMAL"

        return score, status, reasons

    def reset_temporal_state(self) -> None:
        """Reset temporal tracking state (for when STOP is pressed)."""
        self.last_eye_state = "OPEN"
        self.eye_closure_start_time = None
        self.eye_closure_duration = 0.0
        self.perclos_window = []
