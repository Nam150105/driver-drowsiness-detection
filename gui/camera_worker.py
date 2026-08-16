"""
Camera Worker Thread

Runs camera + CV processing in background thread.
Communicates with GUI via Qt Signals.
"""

from __future__ import annotations
from typing import Optional
import time
from PyQt5.QtCore import QThread, pyqtSignal
import numpy as np
from core.drowsiness_processor import DrowsinessResult
from core.application import ApplicationController


class CameraWorker(QThread):
    """
    Worker thread for camera and CV processing.

    Emits signals for GUI updates.
    """

    # Signals
    frame_ready = pyqtSignal(np.ndarray)  # Camera frame
    result_ready = pyqtSignal(DrowsinessResult)  # Processing result
    error_occurred = pyqtSignal(str)  # Error message
    fps_updated = pyqtSignal(float)  # FPS value

    def __init__(self, controller: ApplicationController):
        """
        Initialize worker.

        Args:
            controller: ApplicationController instance
        """
        super().__init__()
        self.controller = controller
        self.is_running = False
        self.target_fps = 30

        # Connect controller callbacks
        self.controller.set_result_callback(self._on_result)
        self.controller.set_error_callback(self._on_error)

        # FPS tracking
        self.frame_count = 0
        self.last_fps_time = time.time()

    def run(self) -> None:
        """
        Main worker loop (runs in background thread).

        Called when thread starts.
        """
        print("[INFO] CameraWorker started")
        self.is_running = True

        # Start controller
        if not self.controller.start():
            self.error_occurred.emit("Failed to start camera")
            return

        frame_delay = 1.0 / self.target_fps

        try:
            while self.is_running:
                start_time = time.time()

                # Process one frame
                result = self.controller.process_frame()

                # Update FPS
                self.frame_count += 1
                current_time = time.time()
                if current_time - self.last_fps_time >= 1.0:
                    fps = self.frame_count / (current_time - self.last_fps_time)
                    self.fps_updated.emit(fps)
                    self.frame_count = 0
                    self.last_fps_time = current_time

                # Maintain target FPS
                elapsed = time.time() - start_time
                if elapsed < frame_delay:
                    time.sleep(frame_delay - elapsed)

        except Exception as e:
            print(f"[ERROR] Worker thread error: {e}")
            self.error_occurred.emit(f"Worker error: {e}")

        finally:
            self.controller.stop()
            print("[INFO] CameraWorker stopped")

    def stop(self) -> None:
        """Stop worker thread."""
        self.is_running = False
        self.wait()  # Wait for thread to finish

    def _on_result(self, result: DrowsinessResult) -> None:
        """Called when processing result is ready."""
        self.result_ready.emit(result)

    def _on_error(self, message: str) -> None:
        """Called when error occurs."""
        self.error_occurred.emit(message)
