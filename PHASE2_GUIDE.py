"""
PHASE 2 — FACE DETECTION DOCUMENTATION

==================================================
OVERVIEW
==================================================

Face Detection is the first step in the drowsiness detection pipeline.

It identifies human faces in video frames and returns their locations
(bounding boxes) for further processing.

Input:  BGR frame from OpenCV
Output: List of face locations (top, right, bottom, left)


==================================================
ARCHITECTURE
==================================================

Detection Pipeline:
    Frame
      ↓
    FaceDetector.detect()
      ↓
    NO_FACE or face location(s)


==================================================
USAGE
==================================================

1. BASIC USAGE:
   
   from detection.face_detector import FaceDetector
   import cv2
   
   detector = FaceDetector(model="hog")  # Use HOG for CPU
   
   frame = cv2.imread("image.jpg")  # BGR frame
   faces = detector.detect(frame)
   
   if not faces:
       status = "NO_FACE"
   elif len(faces) == 1:
       face = faces[0]
       print(f"Face at: {face['left']}, {face['top']}")
   else:
       largest_face = faces[0]  # Already sorted by area
       print(f"Multiple faces detected, using largest: {largest_face}")


2. WITH CAMERA:
   
   from camera.camera import Camera
   from detection.face_detector import FaceDetector
   
   camera = Camera(source=0)
   detector = FaceDetector(model="hog")
   
   camera.start()
   while True:
       frame = camera.read()
       if frame is None:
           continue
       
       faces = detector.detect(frame)
       print(f"Faces detected: {len(faces)}")
       
       if cv2.waitKey(1) & 0xFF == ord('q'):
           break
   
   camera.stop()


3. BATCH PROCESSING:
   
   detector = FaceDetector(model="hog")
   
   for frame in frame_list:
       face_count = detector.get_face_count(frame)
       largest = detector.get_largest_face(frame)
       
       if largest:
           process_face(largest)


==================================================
API REFERENCE
==================================================

class FaceDetector:
    """Face detection using face-recognition library (dlib-based)."""
    
    __init__(model: str = "hog")
        - "hog": Histogram of Oriented Gradients (CPU, fast, recommended for MVP)
        - "cnn": Convolutional Neural Network (GPU, slower, more accurate)
    
    detect(frame: np.ndarray) -> List[Dict]:
        Returns list of face locations:
        [
            {
                "top": int,          # Y coordinate of top edge
                "right": int,        # X coordinate of right edge
                "bottom": int,       # Y coordinate of bottom edge
                "left": int,         # X coordinate of left edge
                "width": int,        # Face width in pixels
                "height": int,       # Face height in pixels
                "area": int          # Face area (width * height)
            },
            ...
        ]
        
        Empty list [] if no faces detected (NO_FACE).
    
    get_largest_face(frame: np.ndarray) -> Optional[Dict]:
        Returns the largest face or None if no faces.
        Useful for MVP where we focus on one driver.
    
    get_face_count(frame: np.ndarray) -> int:
        Returns number of faces detected.


==================================================
FACE DICT STRUCTURE
==================================================

Each detected face is returned as a dict:

{
    "top": 100,          # Y coordinate of top-left corner
    "right": 350,        # X coordinate of bottom-right corner
    "bottom": 350,       # Y coordinate of bottom-right corner
    "left": 150,         # X coordinate of top-left corner
    "width": 200,        # right - left
    "height": 250,       # bottom - top
    "area": 50000        # width * height
}

To visualize:
    
    face = faces[0]
    cv2.rectangle(frame,
                  (face["left"], face["top"]),
                  (face["right"], face["bottom"]),
                  (0, 255, 0), 2)


==================================================
HANDLING EDGE CASES
==================================================

1. NO_FACE (No faces detected):
   
   faces = detector.detect(frame)
   if not faces:
       status = "NO_FACE"
       # Don't compute EAR, MAR, etc. this frame
       continue
   
   Note: Drowsiness analysis should skip when face is not visible.

2. MULTIPLE FACES:
   
   faces = detector.detect(frame)
   if len(faces) > 1:
       # Faces are already sorted by area (largest first)
       primary_face = faces[0]
       # Optionally warn user that multiple people detected
   
   Note: MVP focuses on single driver; handle as needed.

3. PARTIAL FACE / OCCLUDED:
   
   # face-recognition may detect partial faces
   # Handle with care in real-world scenarios:
   - Face too close to edge of frame
   - Face partially covered (glasses, mask, etc.)
   - Quality checks can be added in PHASE 4 with landmarks


==================================================
MODELS
==================================================

HOG (Histogram of Oriented Gradients):
    - Pros: Fast (CPU), good for realtime
    - Cons: Less accurate than CNN
    - FPS: ~5-10 on CPU per frame
    - Recommended for MVP

CNN (Convolutional Neural Network):
    - Pros: Very accurate, handles angles/occlusion better
    - Cons: Requires GPU (CUDA), slower on CPU
    - FPS: ~0.5-1 on CPU, ~10+ on GPU
    - Use after MVP optimization


==================================================
TESTING
==================================================

Run unit tests:
    python face_detector_test.py

Run integration tests:
    python face_detector_integration_test.py

Run demo:
    python face_detection_demo.py --headless --duration 5


==================================================
KNOWN LIMITATIONS
==================================================

1. Synthetic faces not detected:
   - face-recognition uses real facial features
   - Colored rectangles/circles won't be detected
   - Need real faces for testing

2. Face direction:
   - Works best with frontal faces
   - May miss extreme angles or profile views
   - Not an issue for drowsiness detection (drivers face forward)

3. Multiple similar-sized faces:
   - Sorting by area may be ambiguous if sizes similar
   - Consider using first face or user preference

4. Performance:
   - HOG mode: ~5 FPS on mid-range CPU
   - Processing one frame takes ~150-200ms


==================================================
PHASE 3 NEXT STEPS
==================================================

After face detection is confirmed:
    → PHASE 3: Facial Landmark Detection
    
    Use detected face bounding box to extract:
    - Eye regions
    - Mouth region
    - Face contour
    - Head pose reference points


==================================================
INTEGRATION WITH MAIN PIPELINE
==================================================

Current Status:
    PHASE 1: Camera capture ✓ DONE
    PHASE 2: Face detection ✓ DONE (current)
    PHASE 3: Facial landmarks → Next
    PHASE 4: EAR calculation
    PHASE 5: Eye state
    PHASE 6: PERCLOS
    PHASE 7: MAR / Yawning
    PHASE 8: Head pose
    PHASE 9: Drowsiness scoring
    PHASE 10: Alert system
    ...


==================================================
FILE STRUCTURE
==================================================

detection/face_detector.py         - Main implementation
face_detector_test.py              - Unit tests
face_detector_integration_test.py  - Integration tests
face_detection_demo.py             - Demo script
PHASE2_GUIDE.txt                   - This document


==================================================
TROUBLESHOOTING
==================================================

Q: Face not detected when I hold it up to camera?
A: face-recognition works best with:
   - Good lighting
   - Frontal pose (face looking at camera)
   - At least 50x50 pixel face
   - No extreme angles

Q: Why detect NO_FACE on some frames?
A: - Camera motion/blur
   - Lighting changes
   - Head rotation
   - This is expected behavior - logged and handled in temporal analysis (PHASE 9)

Q: How to improve accuracy?
A: - Switch to CNN model (requires GPU)
   - Improve lighting
   - Keep face frontal
   - Add landmark verification (PHASE 3)

Q: Performance too slow?
A: - HOG is CPU-limited (~5 FPS)
   - For real-time, consider:
     - GPU acceleration
     - Frame skipping (process every 2nd frame)
     - Lower resolution input
"""

# Print documentation
if __name__ == "__main__":
    import sys

    print(__doc__)
    print("\n✓ Documentation available in PHASE2_GUIDE.txt or PHASE2_GUIDE.py")
