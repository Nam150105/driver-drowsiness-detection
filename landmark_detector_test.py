"""
PHASE 3 — FACIAL LANDMARK DETECTION TEST

Unit tests for landmark detection without real camera.
"""

import numpy as np
import sys
from detection.landmark_detector import LandmarkDetector


def create_synthetic_frame(width: int = 640, height: int = 480) -> np.ndarray:
    """Create a synthetic frame for testing."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    for i in range(height):
        frame[i, :] = [50, 50, 50]
    return frame


class LandmarkDetectorTest:
    """Test landmark detection."""

    def __init__(self):
        """Initialize test."""
        self.detector = LandmarkDetector()
        self.tests_passed = 0
        self.tests_failed = 0

    def test_initialization(self) -> bool:
        """Test: Landmark detector initializes."""
        print("[TEST] Initialization")

        try:
            detector = LandmarkDetector()
            print("  ✓ PASS: LandmarkDetector initialized")
            return True
        except Exception as e:
            print(f"  ✗ FAIL: {e}")
            return False

    def test_none_input(self) -> bool:
        """Test: Handle None inputs."""
        print("[TEST] None Input Handling")

        result = self.detector.detect(None, None)
        if result is None:
            print("  ✓ PASS: None inputs handled correctly")
            return True
        else:
            print("  ✗ FAIL: Expected None result")
            return False

    def test_invalid_frame(self) -> bool:
        """Test: Handle invalid frames."""
        print("[TEST] Invalid Frame")

        frame = np.array([])
        face = {"top": 0, "right": 100, "bottom": 100, "left": 0}

        result = self.detector.detect(frame, face)
        # Should not crash
        print("  ✓ PASS: Invalid frame handled without crash")
        return True

    def test_landmark_indices(self) -> bool:
        """Test: Verify landmark index definitions."""
        print("[TEST] Landmark Indices")

        expected = {
            "LEFT_EYE": 6,
            "RIGHT_EYE": 6,
            "MOUTH": 20,
            "NOSE": 9,
            "JAW": 17,
        }

        actual = {
            "LEFT_EYE": len(LandmarkDetector.LEFT_EYE_INDICES),
            "RIGHT_EYE": len(LandmarkDetector.RIGHT_EYE_INDICES),
            "MOUTH": len(LandmarkDetector.MOUTH_INDICES),
            "NOSE": len(LandmarkDetector.NOSE_INDICES),
            "JAW": len(LandmarkDetector.JAW_INDICES),
        }

        if actual == expected:
            print("  ✓ PASS: All landmark indices correct")
            for key, count in actual.items():
                print(f"    {key}: {count} points")
            return True
        else:
            print(f"  ✗ FAIL: Landmark indices mismatch")
            print(f"    Expected: {expected}")
            print(f"    Got: {actual}")
            return False

    def test_eye_regions_extraction(self) -> bool:
        """Test: Eye regions extraction structure."""
        print("[TEST] Eye Regions Extraction")

        # Create synthetic landmarks
        landmarks = {
            "left_eye": np.array([[100, 100], [110, 100], [115, 110], [110, 120], [100, 120], [95, 110]]),
            "right_eye": np.array([[200, 100], [210, 100], [215, 110], [210, 120], [200, 120], [195, 110]]),
            "mouth": np.array([[150, 150]] * 20),
            "nose": np.array([[150, 120]] * 9),
            "jaw": np.array([[150, 150]] * 17),
        }

        frame = create_synthetic_frame()

        try:
            regions = self.detector.get_eye_regions(frame, landmarks)

            if "left_eye" in regions and "right_eye" in regions:
                print("  ✓ PASS: Eye regions extracted")
                print(f"    Left eye shape: {regions['left_eye'].shape}")
                print(f"    Right eye shape: {regions['right_eye'].shape}")
                return True
            else:
                print("  ✗ FAIL: Eye regions missing keys")
                return False

        except Exception as e:
            print(f"  ✗ FAIL: {e}")
            return False

    def test_mouth_region_extraction(self) -> bool:
        """Test: Mouth region extraction."""
        print("[TEST] Mouth Region Extraction")

        landmarks = {
            "mouth": np.array([[140, 140], [150, 135], [160, 140]] * 7 + [[155, 145]]),
        }

        frame = create_synthetic_frame()

        try:
            mouth_img = self.detector.get_mouth_region(frame, landmarks)

            if mouth_img is not None and mouth_img.size > 0:
                print("  ✓ PASS: Mouth region extracted")
                print(f"    Mouth region shape: {mouth_img.shape}")
                return True
            else:
                print("  ✗ FAIL: Mouth region is empty")
                return False

        except Exception as e:
            print(f"  ✗ FAIL: {e}")
            return False

    def test_bbox_calculation(self) -> bool:
        """Test: Bounding box calculation."""
        print("[TEST] Bounding Box Calculation")

        points = np.array([
            [100, 50],
            [150, 60],
            [120, 80],
            [110, 70],
        ])

        bbox = self.detector._get_bbox(points)
        x_min, y_min, x_max, y_max = bbox

        if x_min == 100 and y_min == 50 and x_max == 150 and y_max == 80:
            print("  ✓ PASS: Bounding box calculated correctly")
            print(f"    BBox: ({x_min}, {y_min}, {x_max}, {y_max})")
            return True
        else:
            print(f"  ✗ FAIL: BBox incorrect: {bbox}")
            return False

    def test_region_extraction(self) -> bool:
        """Test: Region extraction from frame."""
        print("[TEST] Region Extraction")

        frame = np.ones((480, 640, 3), dtype=np.uint8) * 100
        bbox = (100, 50, 200, 150)

        try:
            region = self.detector._extract_region(frame, bbox)

            expected_height = 150 - 50
            expected_width = 200 - 100

            if region.shape[0] == expected_height and region.shape[1] == expected_width:
                print("  ✓ PASS: Region extracted with correct dimensions")
                print(f"    Region shape: {region.shape}")
                return True
            else:
                print(f"  ✗ FAIL: Region shape incorrect: {region.shape}")
                return False

        except Exception as e:
            print(f"  ✗ FAIL: {e}")
            return False

    def test_visualization(self) -> bool:
        """Test: Landmark visualization doesn't crash."""
        print("[TEST] Visualization")

        landmarks = {
            "landmarks": np.array([[100 + i * 5, 100 + i * 3] for i in range(68)]),
            "left_eye": np.array([[100, 100], [110, 100], [115, 110], [110, 120], [100, 120], [95, 110]]),
            "right_eye": np.array([[200, 100], [210, 100], [215, 110], [210, 120], [200, 120], [195, 110]]),
            "mouth": np.array([[150, 150]] * 20),
        }

        frame = create_synthetic_frame()

        try:
            frame_vis = self.detector.visualize_landmarks(frame, landmarks)

            if frame_vis is not None and frame_vis.shape == frame.shape:
                print("  ✓ PASS: Visualization works correctly")
                print(f"    Output shape: {frame_vis.shape}")
                return True
            else:
                print(f"  ✗ FAIL: Visualization output invalid")
                return False

        except Exception as e:
            print(f"  ✗ FAIL: {e}")
            return False

    def run_all(self) -> bool:
        """Run all tests."""
        print("=" * 60)
        print("PHASE 3 — LANDMARK DETECTOR TEST")
        print("=" * 60)
        print()

        tests = [
            self.test_initialization,
            self.test_landmark_indices,
            self.test_none_input,
            self.test_invalid_frame,
            self.test_bbox_calculation,
            self.test_region_extraction,
            self.test_eye_regions_extraction,
            self.test_mouth_region_extraction,
            self.test_visualization,
        ]

        for test in tests:
            try:
                if test():
                    self.tests_passed += 1
                else:
                    self.tests_failed += 1
            except Exception as e:
                print(f"  ✗ EXCEPTION: {e}")
                self.tests_failed += 1

            print()

        # Summary
        print("=" * 60)
        print(f"Results: {self.tests_passed} passed, {self.tests_failed} failed")
        print("=" * 60)

        return self.tests_failed == 0


def main() -> None:
    """Entry point."""
    tester = LandmarkDetectorTest()
    success = tester.run_all()

    if success:
        print("\n✓ All tests PASSED")
        sys.exit(0)
    else:
        print("\n✗ Some tests FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
