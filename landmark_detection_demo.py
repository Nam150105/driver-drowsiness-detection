"""
PHASE 3 — LANDMARK DETECTION DEMO

Complete demo: Camera → Face Detection → Landmark Detection

Usage:
  python landmark_detection_demo.py --headless  # Synthetic frames
  python landmark_detection_demo.py              # Real camera (if available)
"""

import argparse
import sys
import time
import numpy as np
from detection.face_detector import FaceDetector
from detection.landmark_detector import LandmarkDetector


def create_synthetic_demo_frame(frame_num: int, width: int = 640, height: int = 480) -> np.ndarray:
    """Create a synthetic demo frame."""
    import math

    frame = np.zeros((height, width, 3), dtype=np.uint8)

    # Gradient background
    for i in range(height):
        frame[i, :] = [
            int(50 + i * 100 / height),
            int(100 + i * 50 / height),
            int(150 - i * 50 / height),
        ]

    # Moving circle
    circle_x = int(width / 2 + 100 * math.cos(frame_num * 0.1))
    circle_y = int(height / 2 + 100 * math.sin(frame_num * 0.1))

    import cv2

    cv2.circle(frame, (circle_x, circle_y), 50, (200, 180, 170), -1)

    # Frame info
    cv2.putText(
        frame,
        f"Frame: {frame_num} (Synthetic)",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )

    return frame


class LandmarkDetectionDemo:
    """Demo: Camera → Face Detection → Landmark Detection."""

    def __init__(self, headless: bool = False, camera_source: int = 0):
        """Initialize demo."""
        self.face_detector = FaceDetector(model="hog")
        self.landmark_detector = LandmarkDetector()
        self.headless = headless
        self.camera_source = camera_source
        self.cap = None
        self.stats = {
            "frames_processed": 0,
            "faces_detected": 0,
            "landmarks_detected": 0,
            "eye_regions_extracted": 0,
            "mouth_regions_extracted": 0,
        }

    def open_camera(self) -> bool:
        """Open real camera."""
        import cv2

        self.cap = cv2.VideoCapture(self.camera_source)
        if not self.cap.isOpened():
            print(f"[ERROR] Cannot open camera source {self.camera_source}")
            return False

        print(f"[SUCCESS] Camera opened")
        return True

    def process_frame(self, frame: np.ndarray) -> dict:
        """
        Process a frame through complete pipeline.

        Returns detailed analysis of frame.
        """
        result = {
            "frame": frame,
            "status": "NO_FACE",
            "faces_detected": 0,
            "landmarks": None,
            "eye_regions": None,
            "mouth_region": None,
        }

        # Step 1: Face detection
        faces = self.face_detector.detect(frame)
        self.stats["frames_processed"] += 1

        if not faces:
            return result

        self.stats["faces_detected"] += len(faces)
        result["faces_detected"] = len(faces)

        # Use largest face
        face = faces[0]

        # Step 2: Landmark detection
        landmarks = self.landmark_detector.detect(frame, face)

        if landmarks:
            self.stats["landmarks_detected"] += 1
            result["landmarks"] = landmarks
            result["status"] = "LANDMARKS_DETECTED"

            # Step 3: Extract regions
            eye_regions = self.landmark_detector.get_eye_regions(frame, landmarks)
            if eye_regions and "left_eye" in eye_regions:
                self.stats["eye_regions_extracted"] += 1
                result["eye_regions"] = eye_regions

            # Step 4: Extract mouth region
            mouth_region = self.landmark_detector.get_mouth_region(frame, landmarks)
            if mouth_region is not None:
                self.stats["mouth_regions_extracted"] += 1
                result["mouth_region"] = mouth_region

        else:
            result["status"] = "FACE_NO_LANDMARKS"

        return result

    def run_synthetic_demo(self, duration: int = 10) -> bool:
        """Run demo with synthetic frames."""
        print("[*] Running SYNTHETIC demo")
        print(f"[*] Duration: {duration} seconds")
        print()

        import cv2

        frame_num = 0
        start_time = time.time()
        fps_counter = {"frames": 0, "start": time.time()}

        try:
            while time.time() - start_time < duration:
                frame = create_synthetic_demo_frame(frame_num)
                result = self.process_frame(frame)

                # Update FPS counter
                fps_counter["frames"] += 1
                elapsed_fps = time.time() - fps_counter["start"]
                if elapsed_fps >= 1.0:
                    fps = fps_counter["frames"] / elapsed_fps
                    print(
                        f"[INFO] FPS: {fps:.2f} | Status: {result['status']} | "
                        f"Faces: {result['faces_detected']} | "
                        f"Eye regions: {1 if result['eye_regions'] else 0} | "
                        f"Mouth region: {1 if result['mouth_region'] else 0}"
                    )
                    fps_counter = {"frames": 0, "start": time.time()}

                frame_num += 1

                # Display frame (if not pure headless)
                if not self.headless:
                    # Visualize landmarks if available
                    if result["landmarks"]:
                        frame = self.landmark_detector.visualize_landmarks(frame, result["landmarks"])

                    cv2.imshow("Landmark Detection Demo - Press Q to Exit", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q") or key == ord("Q"):
                        print("[*] Exit signal received")
                        break

        except KeyboardInterrupt:
            print("\n[*] Interrupted by user")
        except Exception as e:
            print(f"[ERROR] {e}")
            return False
        finally:
            if not self.headless:
                cv2.destroyAllWindows()

        return True

    def run_camera_demo(self) -> bool:
        """Run demo with real camera."""
        print("[*] Running CAMERA demo")
        print("[*] Press Q to exit")
        print()

        if not self.open_camera():
            return False

        import cv2

        fps_counter = {"frames": 0, "start": time.time()}

        try:
            while True:
                ret, frame = self.cap.read()

                if not ret or frame is None:
                    print("[ERROR] Failed to read frame")
                    break

                result = self.process_frame(frame)

                # Update FPS counter
                fps_counter["frames"] += 1
                elapsed_fps = time.time() - fps_counter["start"]
                if elapsed_fps >= 1.0:
                    fps = fps_counter["frames"] / elapsed_fps
                    print(
                        f"[INFO] FPS: {fps:.2f} | Status: {result['status']} | "
                        f"Faces: {result['faces_detected']} | "
                        f"Eye regions: {1 if result['eye_regions'] else 0} | "
                        f"Mouth region: {1 if result['mouth_region'] else 0}"
                    )
                    fps_counter = {"frames": 0, "start": time.time()}

                # Visualize landmarks
                if result["landmarks"]:
                    frame = self.landmark_detector.visualize_landmarks(frame, result["landmarks"])

                cv2.imshow("Landmark Detection Demo - Press Q to Exit", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == ord("Q"):
                    print("[*] Exit signal received")
                    break

        except KeyboardInterrupt:
            print("\n[*] Interrupted by user")
        except Exception as e:
            print(f"[ERROR] {e}")
            return False
        finally:
            if self.cap:
                self.cap.release()
            cv2.destroyAllWindows()

        return True

    def print_stats(self) -> None:
        """Print processing statistics."""
        print()
        print("=" * 60)
        print("STATISTICS:")
        print(f"  Frames processed: {self.stats['frames_processed']}")
        print(f"  Faces detected: {self.stats['faces_detected']}")
        print(f"  Landmarks detected: {self.stats['landmarks_detected']}")
        print(f"  Eye regions extracted: {self.stats['eye_regions_extracted']}")
        print(f"  Mouth regions extracted: {self.stats['mouth_regions_extracted']}")

        if self.stats["frames_processed"] > 0:
            face_rate = (self.stats["faces_detected"] / self.stats["frames_processed"]) * 100
            print(f"  Face detection rate: {face_rate:.1f}%")

        if self.stats["faces_detected"] > 0:
            landmark_rate = (self.stats["landmarks_detected"] / self.stats["faces_detected"]) * 100
            print(f"  Landmark detection rate: {landmark_rate:.1f}%")

        print("=" * 60)


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(
        description="PHASE 3 — Landmark Detection Demo: Complete pipeline integration"
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run with synthetic frames (no camera needed)",
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=10,
        help="Duration for synthetic demo (seconds, default 10)",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera source ID (default 0)",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("PHASE 3 — LANDMARK DETECTION DEMO")
    print("=" * 60)
    print()

    demo = LandmarkDetectionDemo(headless=args.headless, camera_source=args.camera)

    if args.headless:
        success = demo.run_synthetic_demo(duration=args.duration)
    else:
        success = demo.run_camera_demo()

    demo.print_stats()

    if success:
        print("\n✓ Demo completed successfully")
        sys.exit(0)
    else:
        print("\n✗ Demo failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
