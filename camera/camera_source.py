"""
Camera Source Abstraction

Allows different camera input sources (webcam, network, video file)
to work with the same interface.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Tuple, Optional
import cv2
import numpy as np


class CameraSource(ABC):
    """
    Abstract base class for camera sources.

    All camera sources must implement this interface.
    """

    @abstractmethod
    def open(self) -> bool:
        """
        Open the camera source.

        Returns:
            True if successful, False otherwise
        """
        pass

    @abstractmethod
    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read a frame from camera.

        Returns:
            Tuple of (success, frame)
            - success: True if frame was read
            - frame: BGR image array or None
        """
        pass

    @abstractmethod
    def release(self) -> None:
        """Release/close the camera."""
        pass

    @abstractmethod
    def is_opened(self) -> bool:
        """Check if camera is open."""
        pass

    @abstractmethod
    def get_name(self) -> str:
        """Get camera name/identifier."""
        pass

    @abstractmethod
    def get_fps(self) -> float:
        """Get camera FPS."""
        pass

    @abstractmethod
    def set_resolution(self, width: int, height: int) -> bool:
        """
        Set camera resolution.

        Args:
            width: Image width
            height: Image height

        Returns:
            True if successful
        """
        pass

    @abstractmethod
    def get_resolution(self) -> Tuple[int, int]:
        """
        Get current resolution.

        Returns:
            (width, height)
        """
        pass


class WebcamSource(CameraSource):
    """
    Webcam / USB camera input.

    Uses OpenCV VideoCapture with device index.
    """

    def __init__(self, device_index: int = 0):
        """
        Initialize webcam source.

        Args:
            device_index: Camera device index (0 = default webcam)
        """
        self.device_index = device_index
        self.camera = None
        self.name = f"Camera {device_index}"

    def open(self) -> bool:
        """Open camera."""
        try:
            self.camera = cv2.VideoCapture(self.device_index)
            if not self.camera.isOpened():
                return False

            # Set preferred resolution
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.camera.set(cv2.CAP_PROP_FPS, 30)

            print(f"[INFO] Webcam opened: {self.name}")
            return True
        except Exception as e:
            print(f"[ERROR] Failed to open webcam: {e}")
            return False

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read frame from webcam."""
        if not self.is_opened():
            return False, None

        try:
            success, frame = self.camera.read()
            return success, frame
        except Exception as e:
            print(f"[ERROR] Failed to read from webcam: {e}")
            return False, None

    def release(self) -> None:
        """Release camera."""
        if self.camera is not None:
            self.camera.release()
            print(f"[INFO] Webcam released: {self.name}")

    def is_opened(self) -> bool:
        """Check if camera is opened."""
        return self.camera is not None and self.camera.isOpened()

    def get_name(self) -> str:
        """Get camera name."""
        return self.name

    def get_fps(self) -> float:
        """Get camera FPS."""
        if not self.is_opened():
            return 0.0
        return self.camera.get(cv2.CAP_PROP_FPS)

    def set_resolution(self, width: int, height: int) -> bool:
        """Set camera resolution."""
        if not self.is_opened():
            return False

        try:
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            return True
        except Exception as e:
            print(f"[ERROR] Failed to set resolution: {e}")
            return False

    def get_resolution(self) -> Tuple[int, int]:
        """Get current resolution."""
        if not self.is_opened():
            return (0, 0)

        width = int(self.camera.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (width, height)


class NetworkStreamSource(CameraSource):
    """
    Network stream camera (MJPEG, RTSP, etc.).

    Useful for iPhone cameras via network, IP cameras, etc.
    """

    def __init__(self, url: str):
        """
        Initialize network stream source.

        Args:
            url: Stream URL (e.g., 'http://...', 'rtsp://...')
        """
        self.url = url
        self.camera = None
        self.name = f"Stream: {url[:40]}..."

    def open(self) -> bool:
        """Open network stream."""
        try:
            self.camera = cv2.VideoCapture(self.url)
            if not self.camera.isOpened():
                return False

            print(f"[INFO] Network stream opened: {self.url}")
            return True
        except Exception as e:
            print(f"[ERROR] Failed to open network stream: {e}")
            return False

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read frame from stream."""
        if not self.is_opened():
            return False, None

        try:
            success, frame = self.camera.read()
            return success, frame
        except Exception as e:
            print(f"[ERROR] Failed to read from network stream: {e}")
            return False, None

    def release(self) -> None:
        """Release stream."""
        if self.camera is not None:
            self.camera.release()
            print(f"[INFO] Network stream released: {self.url}")

    def is_opened(self) -> bool:
        """Check if stream is opened."""
        return self.camera is not None and self.camera.isOpened()

    def get_name(self) -> str:
        """Get stream name."""
        return self.name

    def get_fps(self) -> float:
        """Get stream FPS."""
        if not self.is_opened():
            return 0.0
        return self.camera.get(cv2.CAP_PROP_FPS)

    def set_resolution(self, width: int, height: int) -> bool:
        """Network streams don't support resolution setting."""
        return False

    def get_resolution(self) -> Tuple[int, int]:
        """Get current resolution."""
        if not self.is_opened():
            return (0, 0)

        width = int(self.camera.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (width, height)


class VideoFileSource(CameraSource):
    """
    Video file input (MP4, AVI, MOV, etc.).

    Useful for testing with recorded video.
    """

    def __init__(self, file_path: str):
        """
        Initialize video file source.

        Args:
            file_path: Path to video file
        """
        self.file_path = Path(file_path)
        self.camera = None
        self.name = f"Video: {self.file_path.name}"

    def open(self) -> bool:
        """Open video file."""
        try:
            if not self.file_path.exists():
                print(f"[ERROR] Video file not found: {self.file_path}")
                return False

            self.camera = cv2.VideoCapture(str(self.file_path))
            if not self.camera.isOpened():
                return False

            print(f"[INFO] Video file opened: {self.file_path}")
            return True
        except Exception as e:
            print(f"[ERROR] Failed to open video file: {e}")
            return False

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read frame from video."""
        if not self.is_opened():
            return False, None

        try:
            success, frame = self.camera.read()
            return success, frame
        except Exception as e:
            print(f"[ERROR] Failed to read from video file: {e}")
            return False, None

    def release(self) -> None:
        """Release video file."""
        if self.camera is not None:
            self.camera.release()
            print(f"[INFO] Video file released: {self.file_path}")

    def is_opened(self) -> bool:
        """Check if video is opened."""
        return self.camera is not None and self.camera.isOpened()

    def get_name(self) -> str:
        """Get video name."""
        return self.name

    def get_fps(self) -> float:
        """Get video FPS."""
        if not self.is_opened():
            return 0.0
        return self.camera.get(cv2.CAP_PROP_FPS)

    def set_resolution(self, width: int, height: int) -> bool:
        """Video files don't support resolution setting."""
        return False

    def get_resolution(self) -> Tuple[int, int]:
        """Get current resolution."""
        if not self.is_opened():
            return (0, 0)

        width = int(self.camera.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (width, height)
