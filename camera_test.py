"""
PHASE 1 — WEBCAM TEST

Simple camera test to verify:
- Webcam is accessible
- OpenCV can read frames
- Realtime display works
- FPS calculation
- Proper cleanup on exit

No face detection, no GUI, no face_recognition.
Just raw camera stream with FPS counter.
"""

import cv2
import time
import sys
import argparse


class WebcamTester:
    """Simple webcam tester without dependencies."""

    def __init__(self, camera_source: int = 0, headless: bool = False):
        """
        Initialize webcam tester.

        Args:
            camera_source: Camera source ID (default 0 for built-in webcam)
            headless: If True, don't show GUI (for testing in terminal)
        """
        self.camera_source = camera_source
        self.cap = None
        self.fps_start_time = None
        self.frame_count = 0
        self.fps = 0.0
        self.headless = headless

    def open_camera(self) -> bool:
        """
        Open camera and verify it's accessible.

        Returns:
            True if camera opened successfully, False otherwise
        """
        print(f"[*] Attempting to open camera source: {self.camera_source}")

        self.cap = cv2.VideoCapture(self.camera_source)

        # Give camera time to initialize
        time.sleep(0.5)

        if not self.cap.isOpened():
            print(f"[ERROR] Failed to open camera source {self.camera_source}")
            return False

        # Try to read one frame to verify camera works
        ret, frame = self.cap.read()
        if not ret or frame is None:
            print("[ERROR] Camera opened but cannot read frame")
            self.cap.release()
            return False

        # Get camera properties
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self.cap.get(cv2.CAP_PROP_FPS)

        print(f"[SUCCESS] Camera opened successfully")
        print(f"[INFO] Resolution: {width}x{height}")
        print(f"[INFO] Camera FPS: {fps}")
        print(f"[INFO] Press 'Q' to exit\n")

        # Reset FPS counter
        self.fps_start_time = time.time()
        self.frame_count = 0

        return True

    def calculate_fps(self) -> float:
        """
        Calculate FPS based on frame count and elapsed time.

        Returns:
            Current FPS
        """
        self.frame_count += 1

        elapsed = time.time() - self.fps_start_time
        if elapsed >= 1.0:  # Update FPS every second
            self.fps = self.frame_count / elapsed
            self.frame_count = 0
            self.fps_start_time = time.time()

        return self.fps

    def display_frame(self, frame) -> None:
        """
        Display frame with FPS counter.

        Args:
            frame: OpenCV frame to display
        """
        fps = self.calculate_fps()

        if self.headless:
            # In headless mode, just print FPS to console
            if int(fps) % 30 == 0:  # Print every ~30 frames
                print(f"[INFO] FPS: {fps:.2f}")
        else:
            # Add FPS text to frame and display
            cv2.putText(
                frame,
                f"FPS: {fps:.2f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),  # Green
                2,
            )

            cv2.imshow("Webcam Test - Press Q to Exit", frame)

    def run(self) -> None:
        """Main loop: capture frames and display."""
        if not self.open_camera():
            sys.exit(1)

        max_frames = 300 if self.headless else None  # 300 frames = ~10s at 30 FPS
        frame_num = 0

        try:
            while True:
                ret, frame = self.cap.read()

                if not ret or frame is None:
                    print("[WARNING] Failed to read frame")
                    break

                frame_num += 1

                # Display frame with FPS
                self.display_frame(frame)

                # Exit if we've processed max_frames in headless mode
                if self.headless and max_frames and frame_num >= max_frames:
                    print(f"[INFO] Processed {frame_num} frames in headless mode")
                    break

                # Check for exit key (Q or ESC) - only in GUI mode
                if not self.headless:
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q") or key == ord("Q") or key == 27:  # Q, q, or ESC
                        print("[*] Exit signal received")
                        break
                else:
                    # Small sleep to avoid CPU spinning in headless mode
                    time.sleep(0.01)

        except KeyboardInterrupt:
            print("\n[*] Interrupted by user")
        except Exception as e:
            print(f"[ERROR] {e}")
        finally:
            self.cleanup()

    def cleanup(self) -> None:
        """Release camera and close windows."""
        print("[*] Cleaning up...")

        if self.cap is not None:
            self.cap.release()
            print("[INFO] Camera released")

        cv2.destroyAllWindows()
        print("[INFO] OpenCV windows closed")
        print("[SUCCESS] Cleanup complete")


def main() -> None:
    """Entry point for camera test."""
    parser = argparse.ArgumentParser(
        description="PHASE 1 — WEBCAM TEST: Simple camera stream tester"
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run in headless mode (no GUI, for automated testing)",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera source ID (default: 0)",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("PHASE 1 — WEBCAM TEST")
    print("=" * 60)
    print()

    tester = WebcamTester(camera_source=args.camera, headless=args.headless)
    tester.run()


if __name__ == "__main__":
    main()
