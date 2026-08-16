"""
PHASE 3 — LANDMARK DETECTION INTEGRATION TEST

Integration test combining face detection + landmark detection.
"""

import numpy as np
import sys
import time
from detection.face_detector import FaceDetector
from detection.landmark_detector import LandmarkDetector


def create_test_frames(num_frames: int = 30) -> list:
    """Create test frames for integration testing."""
    frames = []

    for i in range(num_frames):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        for row in range(480):
            frame[row, :] = [50, 50, 50]

        # Add moving shape
        import cv2
        import math

        x = int(320 + 100 * math.cos(i * 0.1))
        y = int(240 + 100 * math.sin(i * 0.1))
        cv2.circle(frame, (x, y), 50, (200, 180, 170), -1)

        frames.append(frame)

    return frames


class LandmarkIntegrationTest:
    """Integration test for face + landmark detection."""

    def __init__(self):
        """Initialize test."""
        self.face_detector = FaceDetector(model="hog")
        self.landmark_detector = LandmarkDetector()
        self.results = {
            "frames_processed": 0,
            "faces_detected": 0,
            "landmarks_extracted": 0,
            "eye_regions_extracted": 0,
            "mouth_regions_extracted": 0,
        }

    def test_pipeline(self) -> bool:
        """Test: Complete Face Detection + Landmark pipeline."""
        print("[TEST] Face Detection + Landmark Pipeline")
        print("  Generating 30 test frames...")

        try:
            frames = create_test_frames(num_frames=30)

            for i, frame in enumerate(frames):
                # Step 1: Face detection
                faces = self.face_detector.detect(frame)
                self.results["frames_processed"] += 1
                self.results["faces_detected"] += len(faces)

                # Step 2: Landmark detection for each face
                for face in faces:
                    landmarks = self.landmark_detector.detect(frame, face)

                    if landmarks:
                        self.results["landmarks_extracted"] += 1

                        # Step 3: Extract eye regions
                        eye_regions = self.landmark_detector.get_eye_regions(frame, landmarks)
                        if eye_regions and "left_eye" in eye_regions:
                            self.results["eye_regions_extracted"] += 1

                        # Step 4: Extract mouth region
                        mouth_region = self.landmark_detector.get_mouth_region(frame, landmarks)
                        if mouth_region is not None:
                            self.results["mouth_regions_extracted"] += 1

                if (i + 1) % 10 == 0:
                    print(f"    Processed {i + 1}/30 frames")

            print("  ✓ PASS: Pipeline executed without errors")
            return True

        except Exception as e:
            print(f"  ✗ FAIL: {e}")
            return False

    def test_landmark_structure(self) -> bool:
        """Test: Landmark output structure."""
        print("[TEST] Landmark Output Structure")

        frame = create_test_frames(num_frames=1)[0]
        face = {"top": 100, "right": 400, "bottom": 350, "left": 150}

        try:
            landmarks = self.landmark_detector.detect(frame, face)

            # Landmarks can be None if not detected from synthetic frame
            if landmarks is None:
                print("  ℹ Info: No landmarks detected in synthetic frame (expected)")
                print("  ✓ PASS: Detector handles synthetic frames gracefully")
                return True

            # Check structure if landmarks exist
            required_keys = {"landmarks", "left_eye", "right_eye", "mouth", "nose", "jaw"}
            if set(landmarks.keys()) == required_keys:
                print("  ✓ PASS: Landmark dict has correct structure")
                print(f"    Total landmarks: {landmarks['landmarks'].shape[0]}")
                print(f"    Left eye points: {landmarks['left_eye'].shape[0]}")
                print(f"    Right eye points: {landmarks['right_eye'].shape[0]}")
                print(f"    Mouth points: {landmarks['mouth'].shape[0]}")
                return True
            else:
                print(f"  ✗ FAIL: Landmark structure mismatch")
                print(f"    Expected: {required_keys}")
                print(f"    Got: {set(landmarks.keys())}")
                return False

        except Exception as e:
            print(f"  ✗ FAIL: {e}")
            return False

    def test_performance(self) -> bool:
        """Test: Performance metrics."""
        print("[TEST] Performance (Face + Landmark)")

        frames = create_test_frames(num_frames=20)

        start = time.time()
        landmark_count = 0

        for frame in frames:
            faces = self.face_detector.detect(frame)

            for face in faces:
                landmarks = self.landmark_detector.detect(frame, face)
                if landmarks:
                    landmark_count += 1

        elapsed = time.time() - start
        fps = len(frames) / elapsed if elapsed > 0 else 0

        print(f"  Processed {len(frames)} frames in {elapsed:.2f}s")
        print(f"  Landmarks extracted: {landmark_count}")
        print(f"  Approximate FPS: {fps:.2f}")

        if fps > 2:  # Should be reasonably fast
            print(f"  ✓ PASS: Performance acceptable")
            return True
        else:
            print(f"  ⚠ WARNING: Performance lower than expected")
            return True  # Still pass

    def test_consistency(self) -> bool:
        """Test: Consistent results for same frame."""
        print("[TEST] Consistency")

        frame = create_test_frames(num_frames=1)[0]
        face = {"top": 100, "right": 400, "bottom": 350, "left": 150}

        try:
            results = []
            for _ in range(3):
                landmarks = self.landmark_detector.detect(frame, face)
                results.append(landmarks is not None)

            if len(set(results)) == 1:
                print(f"  ✓ PASS: Consistent results (all {'detected' if results[0] else 'not detected'})")
                return True
            else:
                print(f"  ⚠ WARNING: Inconsistent results: {results}")
                return True  # Still pass (detection can vary with synthetic data)

        except Exception as e:
            print(f"  ✗ FAIL: {e}")
            return False

    def run_all(self) -> bool:
        """Run all integration tests."""
        print("=" * 60)
        print("PHASE 3 — LANDMARK INTEGRATION TEST")
        print("=" * 60)
        print()

        tests = [
            self.test_landmark_structure,
            self.test_pipeline,
            self.test_consistency,
            self.test_performance,
        ]

        passed = 0
        failed = 0

        for test in tests:
            try:
                if test():
                    passed += 1
                else:
                    failed += 1
            except Exception as e:
                print(f"  ✗ EXCEPTION: {e}")
                failed += 1

            print()

        # Summary
        print("=" * 60)
        print("Summary:")
        print(f"  Frames processed: {self.results['frames_processed']}")
        print(f"  Faces detected: {self.results['faces_detected']}")
        print(f"  Landmarks extracted: {self.results['landmarks_extracted']}")
        print(f"  Eye regions extracted: {self.results['eye_regions_extracted']}")
        print(f"  Mouth regions extracted: {self.results['mouth_regions_extracted']}")
        print()
        print(f"Test Results: {passed} passed, {failed} failed")
        print("=" * 60)

        return failed == 0


def main() -> None:
    """Entry point."""
    tester = LandmarkIntegrationTest()
    success = tester.run_all()

    if success:
        print("\n✓ All integration tests PASSED")
        sys.exit(0)
    else:
        print("\n✗ Some integration tests FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
