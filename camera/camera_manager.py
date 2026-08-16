"""
Camera Manager

High-level interface for managing camera sources.
Handles camera enumeration, selection, and error handling.
"""

from __future__ import annotations
from typing import List, Optional, Tuple
import cv2
import numpy as np
from camera.camera_source import CameraSource, WebcamSource, NetworkStreamSource, VideoFileSource


class CameraManager:
    """
    Manages camera source selection and operation.

    Abstracts away camera-specific details.
    """

    def __init__(self):
        """Initialize camera manager."""
        self.current_source: Optional[CameraSource] = None
        self.available_webcams: List[int] = []
        self.scan_webcams()

    def scan_webcams(self) -> List[int]:
        """
        Scan for available webcam devices.

        Returns:
            List of available device indices
        """
        self.available_webcams = []
        # Try devices 0-9
        for i in range(10):
            try:
                cap = cv2.VideoCapture(i)
                if cap.isOpened():
                    self.available_webcams.append(i)
                    cap.release()
                else:
                    break
            except Exception:
                break

        print(f"[INFO] Found {len(self.available_webcams)} webcam(s): {self.available_webcams}")
        return self.available_webcams

    def get_available_webcams(self) -> List[int]:
        """
        Get list of available webcam device indices.

        Returns:
            List of device indices
        """
        return self.available_webcams

    def create_webcam_source(self, device_index: int) -> CameraSource:
        """
        Create a webcam source.

        Args:
            device_index: Device index

        Returns:
            WebcamSource instance
        """
        return WebcamSource(device_index)

    def create_network_source(self, url: str) -> CameraSource:
        """
        Create a network stream source.

        Args:
            url: Stream URL

        Returns:
            NetworkStreamSource instance
        """
        return NetworkStreamSource(url)

    def create_video_file_source(self, file_path: str) -> CameraSource:
        """
        Create a video file source.

        Args:
            file_path: Path to video file

        Returns:
            VideoFileSource instance
        """
        return VideoFileSource(file_path)

    def open_source(self, source: CameraSource) -> bool:
        """
        Open a camera source.

        Closes current source if one is open.

        Args:
            source: CameraSource to open

        Returns:
            True if successful
        """
        # Close current source
        if self.current_source is not None:
            self.current_source.release()

        # Open new source
        if source.open():
            self.current_source = source
            print(f"[INFO] Camera source opened: {source.get_name()}")
            return True
        else:
            print(f"[ERROR] Failed to open camera source: {source.get_name()}")
            self.current_source = None
            return False

    def close_source(self) -> None:
        """Close current camera source."""
        if self.current_source is not None:
            self.current_source.release()
            self.current_source = None
            print("[INFO] Camera source closed")

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read a frame from current camera source.

        Returns:
            Tuple of (success, frame)
        """
        if self.current_source is None:
            return False, None

        return self.current_source.read()

    def is_opened(self) -> bool:
        """Check if a camera source is currently open."""
        return self.current_source is not None and self.current_source.is_opened()

    def get_current_source_name(self) -> str:
        """Get name of current camera source."""
        if self.current_source is None:
            return "No camera"
        return self.current_source.get_name()

    def get_current_fps(self) -> float:
        """Get FPS of current camera source."""
        if self.current_source is None:
            return 0.0
        return self.current_source.get_fps()

    def get_current_resolution(self) -> Tuple[int, int]:
        """Get resolution of current camera source."""
        if self.current_source is None:
            return (0, 0)
        return self.current_source.get_resolution()

    def set_resolution(self, width: int, height: int) -> bool:
        """
        Set resolution of current camera source.

        Args:
            width: Image width
            height: Image height

        Returns:
            True if successful
        """
        if self.current_source is None:
            return False
        return self.current_source.set_resolution(width, height)

    def test_camera(self, source: CameraSource, timeout_ms: int = 3000) -> bool:
        """
        Test if a camera source can read frames.

        Does not modify current source.

        Args:
            source: CameraSource to test
            timeout_ms: Timeout in milliseconds

        Returns:
            True if camera can read frames
        """
        if not source.open():
            return False

        try:
            success, frame = source.read()
            if success and frame is not None:
                source.release()
                return True
        except Exception as e:
            print(f"[ERROR] Camera test failed: {e}")

        source.release()
        return False

    def __repr__(self) -> str:
        """String representation."""
        current = self.get_current_source_name() if self.is_opened() else "closed"
        return f"CameraManager(current={current}, available_webcams={self.available_webcams})"
