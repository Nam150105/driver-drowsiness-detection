"""Camera access module for video stream input."""

from __future__ import annotations

from typing import Optional

import cv2


class Camera:
    """Wrapper around OpenCV video capture."""

    def __init__(self, source: int = 0, width: int = 640, height: int = 480):
        self.source = source
        self.width = width
        self.height = height
        self.cap: Optional[cv2.VideoCapture] = None

    def start(self) -> bool:
        """Open the camera device."""
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera source: {self.source}")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        return True

    def read(self):
        """Capture a single frame."""
        if self.cap is None:
            return None
        return self.cap.read()[1]

    def stop(self) -> None:
        """Release the camera resource."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
