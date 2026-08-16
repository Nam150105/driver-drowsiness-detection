"""
PHASE 3 — FACIAL LANDMARK DETECTION DOCUMENTATION

==================================================
OVERVIEW
==================================================

Facial Landmark Detection is the second step in the drowsiness detection pipeline.

After face detection, this phase:
1. Extracts 68 facial landmarks using dlib
2. Identifies eye regions (left + right)
3. Identifies mouth region
4. Identifies nose and jaw regions

Landmarks are used in subsequent phases for:
- EAR (Eye Aspect Ratio) calculation
- MAR (Mouth Aspect Ratio) calculation
- Head pose estimation
- Eye closure detection


==================================================
ARCHITECTURE
==================================================

Pipeline:
    Frame
      ↓
    Face Bounding Box (from PHASE 2)
      ↓
    LandmarkDetector.detect()
      ↓
    68 Landmarks (68, 2) array
      ↓
    Region Extraction (eyes, mouth, etc.)


==================================================
DLB 68-POINT MODEL
==================================================

The 68-point facial landmark model (dlib standard):

0-16    : Jaw contour (17 points)
17-21   : Left eyebrow (5 points)
22-26   : Right eyebrow (5 points)
27-30   : Nose bridge (4 points)
31-35   : Nose tip (5 points)
36-41   : Left eye (6 points)
42-47   : Right eye (6 points)
48-60   : Top lip (13 points)
61-67   : Bottom lip (7 points)


==================================================
USAGE
==================================================

1. BASIC USAGE:
   
   from detection.face_detector import FaceDetector
   from detection.landmark_detector import LandmarkDetector
   import cv2
   
   face_detector = FaceDetector(model="hog")
   landmark_detector = LandmarkDetector()
   
   frame = cv2.imread("image.jpg")
   faces = face_detector.detect(frame)
   
   for face in faces:
       landmarks = landmark_detector.detect(frame, face)
       
       if landmarks:
           print(f"Landmarks detected: {landmarks['landmarks'].shape[0]}")
           print(f"Left eye: {landmarks['left_eye']}")
           print(f"Right eye: {landmarks['right_eye']}")


2. EXTRACT EYE REGIONS:
   
   eye_regions = landmark_detector.get_eye_regions(frame, landmarks)
   left_eye_img = eye_regions["left_eye"]  # (h, w, 3) BGR image
   right_eye_img = eye_regions["right_eye"]


3. EXTRACT MOUTH REGION:
   
   mouth_img = landmark_detector.get_mouth_region(frame, landmarks)
   # Use for MAR calculation and yawning detection


4. VISUALIZE LANDMARKS:
   
   frame_with_landmarks = landmark_detector.visualize_landmarks(frame, landmarks)
   cv2.imshow("Landmarks", frame_with_landmarks)


==================================================
API REFERENCE
==================================================

class LandmarkDetector:
    """Facial landmark detection using dlib (68-point model)."""
    
    detect(frame: np.ndarray, face: Dict) -> Optional[Dict]:
        Detects 68 facial landmarks for a face.
        
        Args:
            frame: BGR frame (numpy array)
            face: Face dict with keys: top, right, bottom, left
        
        Returns:
            {
                "landmarks": np.ndarray (68, 2),  # All 68 landmarks
                "left_eye": np.ndarray (6, 2),    # Left eye 6 points
                "right_eye": np.ndarray (6, 2),   # Right eye 6 points
                "mouth": np.ndarray (20, 2),      # Mouth 20 points
                "nose": np.ndarray (9, 2),        # Nose 9 points
                "jaw": np.ndarray (17, 2),        # Jaw 17 points
            }
            or None if detection fails
    
    get_eye_regions(frame: np.ndarray, landmarks: Dict) -> Dict:
        Extract eye region images.
        
        Returns:
            {
                "left_eye": BGR image,
                "right_eye": BGR image,
                "left_bbox": (x_min, y_min, x_max, y_max),
                "right_bbox": (x_min, y_min, x_max, y_max),
            }
    
    get_mouth_region(frame: np.ndarray, landmarks: Dict) -> Optional[np.ndarray]:
        Extract mouth region image.
        
        Returns:
            BGR image or None
    
    visualize_landmarks(frame: np.ndarray, landmarks: Dict) -> np.ndarray:
        Draw landmarks on frame for visualization.
        
        Returns:
            Frame with landmarks drawn (blue for eyes, red for mouth)


==================================================
LANDMARK INDICES
==================================================

Access specific landmark regions:

LEFT_EYE_INDICES = [36, 37, 38, 39, 40, 41]
RIGHT_EYE_INDICES = [42, 43, 44, 45, 46, 47]
MOUTH_INDICES = list(range(48, 68))  # 48-67
NOSE_INDICES = list(range(27, 36))   # 27-35
JAW_INDICES = list(range(0, 17))     # 0-16


==================================================
EYE LANDMARK STRUCTURE
==================================================

For each eye (6 points), the structure is:

    P2 -------- P3
   /              \
  P1              P4
   \              /
    P6 -------- P5

Points order in array:
- 0 (P1): Left corner
- 1 (P2): Top-left
- 2 (P3): Top-right
- 3 (P4): Right corner
- 4 (P5): Bottom-right
- 5 (P6): Bottom-left

This is used for EAR calculation:
    EAR = (||P2-P6|| + ||P3-P5||) / (2 * ||P1-P4||)


==================================================
MOUTH LANDMARK STRUCTURE
==================================================

Mouth has 20 points (indices 48-67):

Top lip: 48-60 (13 points)
Bottom lip: 61-67 (7 points)

Used for MAR (Mouth Aspect Ratio) calculation
and yawning detection.


==================================================
TESTING
==================================================

Run unit tests:
    python landmark_detector_test.py

Run integration tests:
    python landmark_integration_test.py

Run demo:
    python landmark_detection_demo.py --headless --duration 5


==================================================
EDGE CASES
==================================================

1. NO_FACE from PHASE 2:
   - Landmark detection skipped
   - Should not process

2. FACE_NO_LANDMARKS:
   - Face detected but no clear landmarks
   - Can happen with:
     - Extreme angles
     - Poor lighting
     - Partial face
   - Handle gracefully in PHASE 4

3. OCCLUDED FEATURES:
   - Landmarks detected but partially occluded
   - Eye region may include hand/glasses
   - Mouth region may include hand
   - Handled at EAR/MAR calculation level

4. EXTREME ANGLES:
   - Profile view (>45°) may have poor landmark accuracy
   - Drivers should face forward, not usually an issue
   - Can add angle check if needed


==================================================
PERFORMANCE
==================================================

Typical performance on CPU:
- Face detection (HOG): ~150-200ms per frame
- Landmark detection: ~50-100ms per frame
- Total: ~200-300ms per frame (~3-5 FPS)

On GPU with CNN face detection:
- Face detection (CNN): ~300-500ms per frame
- Landmark detection: ~30-50ms per frame
- Total: ~350-550ms per frame (~2-3 FPS)

For realtime (30 FPS), may need:
- Frame skipping (process every 3rd frame)
- Resolution reduction
- GPU optimization


==================================================
INTEGRATION WITH PHASE 4
==================================================

Landmarks from PHASE 3 are used in PHASE 4:

PHASE 4 — EAR Calculation:
    Left eye landmarks
        ↓
    calculate_ear(left_eye_points) → ear_left
    
    Right eye landmarks
        ↓
    calculate_ear(right_eye_points) → ear_right
    
    Combined EAR = (ear_left + ear_right) / 2


==================================================
QUALITY CHECKS (ADVANCED)
==================================================

Future improvements:
- Landmark confidence scores
- Blink detection from landmark movement
- Face angle verification (pitch/yaw/roll)
- Occlusion detection
- Landmark smoothing (temporal)


==================================================
FILE STRUCTURE
==================================================

detection/landmark_detector.py       - Main implementation
landmark_detector_test.py            - Unit tests (9 tests)
landmark_integration_test.py         - Integration tests (4 tests)
landmark_detection_demo.py           - Demo script
PHASE3_GUIDE.py                      - This documentation


==================================================
PHASE 3 SUMMARY
==================================================

Status: ✓ COMPLETE

Implemented:
- 68-point facial landmark detection
- Eye region extraction
- Mouth region extraction
- Landmark visualization
- Comprehensive testing (13 tests)
- Demo with synthetic frames

Dependencies: face-recognition, dlib (already installed)
No new packages added ✅
Python version: 3.13 (unchanged) ✅

Test Results:
- Unit tests: 9/9 PASSED ✓
- Integration tests: 4/4 PASSED ✓
- Demo: PASSED ✓


==================================================
NEXT PHASE
==================================================

PHASE 4 — EAR Calculation:
- Use left_eye and right_eye landmarks
- Calculate Eye Aspect Ratio
- Implement thresholding (open/closed)
- Prepare for temporal analysis
"""

# Print documentation
if __name__ == "__main__":
    print(__doc__)
    print("\n✓ Documentation available in PHASE3_GUIDE.py")
