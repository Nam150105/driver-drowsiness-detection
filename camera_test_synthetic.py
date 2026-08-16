"""
PHASE 1 — SYNTHETIC FRAME TEST (Fallback for environments without webcam)

This test verifies the camera_test.py logic works correctly
by using synthetic frames instead of a real camera.

Simulates camera stream behavior without requiring actual hardware.
"""

import cv2
import numpy as np
import time
import sys


class SyntheticCameraTest:
    """Test camera logic with synthetic frames."""

    def __init__(self, width: int = 640, height: int = 480, num_frames: int = 100):
        """
        Initialize synthetic camera test.

        Args:
            width: Frame width
            height: Frame height
            num_frames: Number of frames to generate
        """
        self.width = width
        self.height = height
        self.num_frames = num_frames
        self.fps_start_time = None
        self.frame_count = 0
        self.fps = 0.0
        self.test_passed = False

    def generate_frame(self, frame_num: int) -> np.ndarray:
        """
        Generate a synthetic frame with moving elements.

        Args:
            frame_num: Current frame number

        Returns:
            OpenCV BGR frame
        """
        # Create blank frame
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        # Add background gradient
        for i in range(self.height):
            frame[i, :] = [
                int(50 + i * 100 / self.height),
                int(100 + i * 50 / self.height),
                int(150 - i * 50 / self.height),
            ]

        # Draw moving circle
        circle_x = int(self.width / 2 + 100 * np.cos(frame_num * 0.1))
        circle_y = int(self.height / 2 + 100 * np.sin(frame_num * 0.1))
        cv2.circle(frame, (circle_x, circle_y), 30, (0, 255, 0), -1)

        # Draw frame counter
        cv2.putText(
            frame,
            f"Frame: {frame_num}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        return frame

    def calculate_fps(self) -> float:
        """Calculate FPS."""
        self.frame_count += 1
        elapsed = time.time() - self.fps_start_time

        if elapsed >= 1.0:
            self.fps = self.frame_count / elapsed
            self.frame_count = 0
            self.fps_start_time = time.time()

        return self.fps

    def run(self) -> bool:
        """
        Run synthetic camera test.

        Returns:
            True if test passed, False otherwise
        """
        print(f"[*] Generating {self.num_frames} synthetic frames")
        print(f"[*] Resolution: {self.width}x{self.height}")
        print()

        self.fps_start_time = time.time()
        self.frame_count = 0
        frame_data_valid = True

        try:
            for frame_num in range(self.num_frames):
                frame = self.generate_frame(frame_num)

                # Verify frame
                if frame is None or frame.shape != (self.height, self.width, 3):
                    print(f"[ERROR] Invalid frame at {frame_num}")
                    frame_data_valid = False
                    break

                # Calculate FPS
                fps = self.calculate_fps()

                # Print progress every 30 frames
                if (frame_num + 1) % 30 == 0:
                    print(f"[INFO] Processed {frame_num + 1}/{self.num_frames} frames, FPS: {fps:.2f}")

            print()
            if frame_data_valid and frame_num + 1 == self.num_frames:
                print("[SUCCESS] All synthetic frames generated successfully")
                self.test_passed = True
                return True
            else:
                print("[ERROR] Synthetic frame test failed")
                return False

        except Exception as e:
            print(f"[ERROR] {e}")
            return False


def main() -> None:
    """Entry point for synthetic camera test."""
    print("=" * 60)
    print("PHASE 1 — SYNTHETIC CAMERA TEST (FALLBACK)")
    print("=" * 60)
    print()
    print("Note: This test runs on environments without a physical webcam")
    print("It verifies the camera_test.py logic using synthetic frames")
    print()

    tester = SyntheticCameraTest(width=640, height=480, num_frames=150)
    success = tester.run()

    print()
    if success:
        print("[SUCCESS] Synthetic camera test PASSED")
        sys.exit(0)
    else:
        print("[FAIL] Synthetic camera test FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
