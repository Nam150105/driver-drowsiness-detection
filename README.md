# Driver Drowsiness Detection System

A **complete desktop application** for real-time drowsiness detection using computer vision.

## 📋 Features

✅ **Real-time Detection**
- Webcam/USB camera input
- Network stream support (IP cameras, iPhone cameras)
- Video file playback for testing

✅ **Drowsiness Metrics**
- Eye Aspect Ratio (EAR)
- Mouth Aspect Ratio (MAR)
- PERCLOS (Percentage of eye closure)
- Head pose estimation (Pitch, Yaw, Roll)
- Drowsiness Score (0-100)

✅ **User-Friendly GUI**
- Dashboard with real-time metrics display
- Camera selection dialog
- Settings dialog for threshold adjustment
- History tracking (coming soon)

✅ **Alert System**
- Audio alerts (sound)
- Text-to-Speech (TTS) warnings
- Configurable alert cooldown

✅ **Robust Architecture**
- Strict separation of concerns
- Multi-threaded processing (GUI + CV pipeline)
- Comprehensive error handling
- Configuration management

## 🚀 Quick Start

### 1. Activate Virtual Environment

```powershell
cd C:\Users\admin\Documents\CANHBAOBUONNGU\drowsiness_detection

# If first time:
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
Y

# Activate:
.venv\Scripts\Activate.ps1
```

Expected output:
```
(.venv) PS C:\...\drowsiness_detection>
```

### 2. Verify Python & Dependencies

```powershell
python --version
python -c "import cv2, numpy, dlib, face_recognition, PyQt5; print('All libraries OK')"
```

### 3. Run Application

```powershell
python main.py
```

The **PyQt5 desktop GUI** will open automatically.

## 📱 Using the Application

### First Launch

1. **Application opens with Dashboard**
   - Status shows "WAITING FOR CAMERA"
   - Metrics panel displays dashes

2. **Select Camera**
   - Click `CAMERA` button
   - Choose camera source:
     - `Webcam` - USB/built-in camera
     - `Network Stream` - IP camera or iPhone
     - `Video File` - For testing
   - Click `Test Camera` to verify
   - Click `Apply` to confirm

3. **Start Detection**
   - Click `START` button
   - System begins processing
   - Camera preview displays in real-time
   - Metrics update continuously

4. **Monitor Drowsiness**
   - **NORMAL** (Green) - Alert and awake
   - **WARNING** (Orange) - Signs of drowsiness
   - **DANGER** (Red) - Active drowsiness detected
   - Score: 0-30 = Normal, 31-60 = Warning, 61-100 = Danger

5. **Stop Detection**
   - Click `STOP` button
   - Processing stops
   - Camera released

### Settings

Click `SETTINGS` to adjust:
- **EAR Threshold** - Sensitivity for eye detection
- **PERCLOS Threshold** - Percentage of eye closure
- **MAR Threshold** - Mouth opening sensitivity
- **Warning/Danger Scores** - Alert thresholds
- **Audio/Voice Alerts** - Enable/disable notifications

Changes are saved automatically.

## 🏗️ Project Structure

```
drowsiness_detection/
│
├── main.py                  ← Entry point (launch GUI here)
├── requirements.txt         ← Dependencies
├── document.md             ← Complete specification
│
├── config/
│   └── settings.py         ← Configuration management
│
├── camera/
│   ├── camera.py           ← Basic camera wrapper (PHASE 1)
│   ├── camera_source.py    ← Camera abstraction layer
│   └── camera_manager.py   ← Camera selection & management
│
├── detection/
│   ├── face_detector.py    ← Face detection (PHASE 2)
│   ├── landmark_detector.py ← Facial landmarks (PHASE 3)
│   └── region_utils.py     ← Utility functions
│
├── analysis/
│   ├── ear.py              ← Eye Aspect Ratio
│   ├── perclos.py          ← PERCLOS calculation
│   ├── mar.py              ← Mouth Aspect Ratio
│   ├── head_pose.py        ← Head pose estimation
│   └── drowsiness.py       ← Drowsiness scoring
│
├── core/
│   ├── application.py      ← Application controller
│   └── drowsiness_processor.py ← CV pipeline orchestrator
│
├── gui/
│   ├── main_window.py      ← Main GUI window
│   └── camera_worker.py    ← Background worker thread
│
├── alert/
│   ├── sound.py            ← Audio alerts
│   └── voice.py            ← TTS alerts
│
├── database/
│   └── database.py         ← Event logging (SQLite)
│
├── tests/
│   ├── face_detector_test.py
│   ├── landmark_detector_test.py
│   └── [other test files]
│
└── assets/
    ├── sounds/             ← Alert sounds
    └── icons/              ← UI icons
```

## 📊 Architecture

```
PyQt5 GUI (Main Thread)
    ↓ (QThread + Signals/Slots)
CameraWorker (Background Thread)
    ↓
ApplicationController
    ├── CameraManager
    │   ├── WebcamSource
    │   ├── NetworkStreamSource
    │   └── VideoFileSource
    └── DrowsinessProcessor
        ├── Face Detection (PHASE 2)
        ├── Landmarks (PHASE 3)
        ├── EAR Calculation
        ├── PERCLOS Tracking
        ├── MAR Calculation
        ├── Head Pose Estimation
        └── Drowsiness Scoring
            ↓
            Results (via Qt Signals)
            ↓
        GUI Updates (real-time metrics, status)
```

## 🧪 Testing

### Unit Tests

Run individual test files:

```powershell
# PHASE 2 - Face Detection
python face_detector_test.py

# PHASE 3 - Landmarks
python landmark_detector_test.py

# Integration tests
python face_detector_integration_test.py
python landmark_integration_test.py
```

### All Tests

```powershell
pytest
```

## ⚙️ Configuration

Settings are stored in `config/settings.json`.

Modify via **Settings Dialog** in GUI, or edit JSON directly:

```json
{
  "detection": {
    "ear_threshold": 0.25,
    "perclos_threshold": 20.0,
    "mar_threshold": 0.60
  },
  "scoring": {
    "warning_score": 31,
    "danger_score": 61
  },
  "alert": {
    "enable_sound": true,
    "enable_voice": true,
    "alert_cooldown": 5
  }
}
```

## 🔧 Development

### Adding New Features

1. Implement feature in appropriate module
2. Add unit tests
3. Integrate with GUI if user-facing
4. Update `document.md`

### Code Style

- Follow PEP 8
- Type hints for all functions
- Docstrings for all classes/functions
- Meaningful variable names

## 📝 Requirements

- **Python:** 3.13.x
- **OS:** Windows
- **Camera:** USB/Webcam
- **GPU:** Optional (CPU works, slower)

### Dependencies

See `requirements.txt`. Key packages:
- OpenCV (cv2)
- face-recognition
- dlib-bin
- PyQt5
- numpy
- pygame (audio)
- pyttsx3 (text-to-speech)

## 🚨 Troubleshooting

### "No cameras found"
- Check camera connection
- Try different USB port
- Test with other applications first

### "Failed to import dlib"
- Do NOT run `pip install dlib`
- Project uses `dlib-bin==20.0.1`
- Run: `python -m pip install dlib-bin==20.0.1`

### GUI not responding
- Check System Diagnostics (in About)
- Ensure camera is working
- Try reducing camera resolution

### Low FPS
- Reduce camera resolution
- Use HOG model instead of CNN
- Close other applications

## 📚 Documentation

- `document.md` - Complete specification (44 sections)
- `PHASE2_GUIDE.py` - Face detection API reference
- `PHASE3_GUIDE.py` - Landmarks API reference

## 📞 Support

For issues or questions:
1. Check `document.md` Section 39 (Debug Rules)
2. Run diagnostics from GUI Settings
3. Check application logs in `logs/` directory

## 📄 License

Academic research project for Computer Vision course.

---

**Last Updated:** 2026-08-16  
**Status:** PHASE 1-3 Complete + GUI Foundation Built  
**Ready for:** PHASE 4+ (EAR/PERCLOS/Drowsiness Integration)
