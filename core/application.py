"""
Application Controller

High-level orchestration of camera, processing, and alerts.
Manages application state and coordinates between components.
"""

from __future__ import annotations
from typing import Optional, Callable
import numpy as np
from camera.camera_manager import CameraManager
from camera.camera_source import CameraSource, WebcamSource
from core.drowsiness_processor import DrowsinessProcessor, DrowsinessResult
from config.settings import get_settings


class ApplicationController:
    """
    Main application controller.

    Coordinates:
    - Camera management
    - CV processing
    - State management
    - Error handling
    """

    def __init__(self):
        """Initialize application controller."""
        self.camera_manager = CameraManager()
        self.processor = DrowsinessProcessor()
        self.settings = get_settings()

        self.is_running = False
        self.last_result: Optional[DrowsinessResult] = None

        # Callbacks
        self.on_result_callback: Optional[Callable[[DrowsinessResult], None]] = None
        self.on_error_callback: Optional[Callable[[str], None]] = None

        print("[INFO] ApplicationController initialized")

    def select_default_camera(self) -> bool:
        """
        Select and open default camera.

        Returns:
            True if successful
        """
        webcams = self.camera_manager.get_available_webcams()
        if not webcams:
            error_msg = "No cameras found on system"
            self._on_error(error_msg)
            return False

        # Use first available camera
        device_index = webcams[0]
        source = self.camera_manager.create_webcam_source(device_index)
        return self.camera_manager.open_source(source)

    def select_webcam(self, device_index: int) -> bool:
        """
        Select and open a specific webcam.

        Args:
            device_index: Camera device index

        Returns:
            True if successful
        """
        source = self.camera_manager.create_webcam_source(device_index)
        return self.camera_manager.open_source(source)

    def select_network_camera(self, url: str) -> bool:
        """
        Select and open a network stream camera.

        Args:
            url: Stream URL (http://, rtsp://, etc.)

        Returns:
            True if successful
        """
        source = self.camera_manager.create_network_source(url)
        return self.camera_manager.open_source(source)

    def select_video_file(self, file_path: str) -> bool:
        """
        Select and open a video file.

        Args:
            file_path: Path to video file

        Returns:
            True if successful
        """
        source = self.camera_manager.create_video_file_source(file_path)
        return self.camera_manager.open_source(source)

    def test_camera(self, source: Optional[CameraSource] = None) -> bool:
        """
        Test if camera can read frames.

        Args:
            source: Camera source to test (None = current)

        Returns:
            True if camera is working
        """
        if source is None:
            # Test current camera
            if not self.camera_manager.is_opened():
                return False
            success, frame = self.camera_manager.read_frame()
            return success and frame is not None

        # Test specific source
        return self.camera_manager.test_camera(source)

    def start(self) -> bool:
        """
        Start drowsiness detection.

        Returns:
            True if successful
        """
        if self.is_running:
            print("[WARNING] Already running")
            return False

        if not self.camera_manager.is_opened():
            error_msg = "No camera selected or camera not open"
            self._on_error(error_msg)
            return False

        self.is_running = True
        self.processor.reset_temporal_state()
        print("[INFO] Drowsiness detection started")
        return True

    def stop(self) -> None:
        """Stop drowsiness detection."""
        self.is_running = False
        self.processor.reset_temporal_state()
        print("[INFO] Drowsiness detection stopped")

    def process_frame(self) -> Optional[DrowsinessResult]:
        """
        Read and process a single frame.

        Should be called repeatedly by worker thread.

        Returns:
            DrowsinessResult or None if failed
        """
        if not self.is_running or not self.camera_manager.is_opened():
            return None

        try:
            # Read frame
            success, frame = self.camera_manager.read_frame()
            if not success or frame is None:
                self._on_error("Failed to read camera frame")
                return None

            # Process frame
            result = self.processor.process_frame(frame)
            self.last_result = result

            # Trigger callback
            if self.on_result_callback:
                self.on_result_callback(result)

            return result

        except Exception as e:
            error_msg = f"Frame processing error: {e}"
            self._on_error(error_msg)
            return None

    def get_last_result(self) -> Optional[DrowsinessResult]:
        """Get last processing result."""
        return self.last_result

    def set_ear_threshold(self, value: float) -> None:
        """
        Update EAR threshold.

        Args:
            value: New threshold
        """
        self.settings.set("detection", "ear_threshold", value)
        self.settings.save()

    def set_perclos_threshold(self, value: float) -> None:
        """
        Update PERCLOS threshold.

        Args:
            value: New threshold (percent)
        """
        self.settings.set("detection", "perclos_threshold", value)
        self.settings.save()

    def set_mar_threshold(self, value: float) -> None:
        """
        Update MAR threshold.

        Args:
            value: New threshold
        """
        self.settings.set("detection", "mar_threshold", value)
        self.settings.save()

    def set_warning_score(self, value: int) -> None:
        """Update warning score threshold."""
        self.settings.set("scoring", "warning_score", value)
        self.settings.save()

    def set_danger_score(self, value: int) -> None:
        """Update danger score threshold."""
        self.settings.set("scoring", "danger_score", value)
        self.settings.save()

    def get_camera_list(self) -> list[int]:
        """Get available camera device indices."""
        return self.camera_manager.get_available_webcams()

    def get_current_camera_name(self) -> str:
        """Get name of current camera."""
        return self.camera_manager.get_current_source_name()

    def get_current_camera_resolution(self) -> tuple[int, int]:
        """Get resolution of current camera."""
        return self.camera_manager.get_current_resolution()

    def get_current_camera_fps(self) -> float:
        """Get FPS of current camera."""
        return self.camera_manager.get_current_fps()

    def set_result_callback(self, callback: Callable[[DrowsinessResult], None]) -> None:
        """
        Set callback for processing results.

        Args:
            callback: Function to call with DrowsinessResult
        """
        self.on_result_callback = callback

    def set_error_callback(self, callback: Callable[[str], None]) -> None:
        """
        Set callback for errors.

        Args:
            callback: Function to call with error message
        """
        self.on_error_callback = callback

    def _on_error(self, message: str) -> None:
        """Trigger error callback."""
        print(f"[ERROR] {message}")
        if self.on_error_callback:
            self.on_error_callback(message)

    def close(self) -> None:
        """Clean up resources."""
        self.stop()
        self.camera_manager.close_source()
        print("[INFO] ApplicationController closed")

    def __repr__(self) -> str:
        """String representation."""
        return f"ApplicationController(running={self.is_running}, camera={self.get_current_camera_name()})"
