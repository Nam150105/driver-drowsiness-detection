# HỆ THỐNG CẢNH BÁO BUỒN NGỦ CHO TÀI XẾ
## Python + OpenCV + face-recognition — Computer Vision Project

> Tài liệu nguồn/specification của project. AI/code assistant phải đọc tài liệu này trước khi tạo hoặc sửa code.

---

## 1. Thông tin project

- **Tên đề tài:** Hệ thống cảnh báo buồn ngủ cho tài xế
- **Môn:** Thị giác máy tính
- **Ngôn ngữ:** Python
- **Nền tảng:** Windows
- **Python:** 3.13.x
- **Virtual environment:** `.venv`
- **Camera input:** Webcam / USB camera / iPhone camera qua IP stream (mở rộng) / video file test (mở rộng)
- **GUI:** PyQt5
- **Database:** SQLite (giai đoạn mở rộng)

Kỹ thuật chính:
- Face detection
- Facial landmarks
- EAR — Eye Aspect Ratio
- Eye closure duration
- PERCLOS
- MAR — Mouth Aspect Ratio
- Head pose
- Drowsiness Score
- Audio/TTS alert
- Temporal analysis

> Đây là project nghiên cứu/đồ án môn học, không phải thiết bị chứng nhận an toàn lái xe hoặc thiết bị chẩn đoán y khoa.

---

## 2. Mục tiêu chức năng

Hệ thống cần:
1. Mở webcam và xử lý frame realtime.
2. Phát hiện khuôn mặt.
3. Trích xuất facial landmarks.
4. Xác định mắt và miệng.
5. Tính EAR.
6. Phát hiện mắt nhắm kéo dài.
7. Tính PERCLOS.
8. Tính MAR và hỗ trợ phát hiện ngáp.
9. Theo dõi tư thế đầu.
10. Tổng hợp tín hiệu thành Drowsiness Score.
11. Phân loại `NO_FACE`, `NORMAL`, `WARNING`, `DANGER`.
12. Phát cảnh báo âm thanh/giọng nói.
13. Hiển thị thông tin realtime.
14. Lưu lịch sử sự kiện.
15. Đánh giá bằng test cases và metrics.

---

## 3. Kiến trúc tổng thể

```text
WEBCAM
  ↓
Frame Capture (OpenCV)
  ↓
Face Detection
  ↓
Facial Landmarks
  ├── EAR ───────────────┐
  ├── MAR ───────────────┤
  └── Head Pose ─────────┤
                         ↓
                      PERCLOS
                         ↓
                Drowsiness Score
                         ↓
             NORMAL / WARNING / DANGER
                         ↓
                    Audio / TTS
                         ↓
                    GUI / SQLite
```

---

## 4. Quy tắc bắt buộc cho AI/code assistant

1. Không viết toàn bộ project vào một file.
2. Không đặt toàn bộ thuật toán trong `main.py`.
3. Mỗi module chỉ có một trách nhiệm chính.
4. Không tự ý đổi Python version.
5. Không tự ý thêm dependency nếu chưa cần.
6. Trên Windows hiện tại dùng `dlib-bin`; **không tự ý chạy `pip install dlib`**.
7. Không để pip kéo `dlib` source và build bằng CMake/Visual Studio nếu không có yêu cầu.
8. Không hard-code threshold rải rác trong code.
9. Threshold/weight đặt trong configuration.
10. Mỗi phase phải chạy được trước khi sang phase tiếp theo.
11. Dependency mới phải cập nhật `requirements.txt`.
12. Không commit `.venv`.
13. Không kết luận buồn ngủ từ một frame duy nhất.
14. Tách rõ Detection → Measurement → Temporal Analysis → Decision → Alert.
15. Threshold/weight là tham số thực nghiệm, không trình bày như tiêu chuẩn y khoa.
16. Khi debug, sửa lỗi nhỏ nhất có thể và kiểm tra lại.
17. Ưu tiên code dễ giải thích, dễ test và phù hợp báo cáo môn học.

---

## 5. Cấu trúc project mục tiêu

```text
drowsiness_detection/
├── .venv/
├── main.py
├── requirements.txt
├── document.md
├── README.md
├── .gitignore
│
├── config/
│   └── settings.py
├── camera/
│   ├── camera.py
│   ├── camera_source.py
│   └── camera_manager.py
├── detection/
│   ├── face_detector.py
│   ├── landmark_detector.py
│   └── region_utils.py
├── analysis/
│   ├── ear.py
│   ├── eye_state.py
│   ├── perclos.py
│   ├── mar.py
│   ├── head_pose.py
│   └── drowsiness.py
├── alert/
│   ├── sound.py
│   ├── voice.py
│   └── alert_manager.py
├── gui/
│   ├── main_window.py
│   ├── widgets.py
│   ├── camera_selector.py
│   ├── status_panel.py
│   ├── metrics_panel.py
│   ├── settings_dialog.py
│   └── history_dialog.py
├── database/
│   └── database.py
├── utils/
│   ├── geometry.py
│   ├── logger.py
│   └── fps.py
├── tests/
│   ├── test_ear.py
│   ├── test_perclos.py
│   └── test_drowsiness.py
├── assets/
│   ├── sounds/
│   └── icons/
├── data/
│   └── drowsiness.db
└── logs/
```

Không cần tạo toàn bộ thư mục ngay từ đầu; tạo theo từng phase.

---

# 6. Setup môi trường từ đầu

## 6.1. Python

Project sử dụng **Python 3.13.x**. Có thể giữ Python 3.14 trên máy; `.venv` phải được tạo bằng Python 3.13.

```powershell
python --version
where.exe python
```

Nếu cần chỉ rõ Python 3.13:

```text
C:\Users\admin\AppData\Local\Programs\Python\Python313\python.exe
```

## 6.2. Tạo virtual environment

Đứng tại:

```text
C:\Users\admin\Documents\CANHBAOBUONNGU\drowsiness_detection
```

Xóa môi trường cũ nếu cần:

```powershell
if (Test-Path .venv) { Remove-Item -Recurse -Force .venv }
```

Tạo `.venv`:

```powershell
& "C:\Users\admin\AppData\Local\Programs\Python\Python313\python.exe" -m venv .venv
```

## 6.3. Kích hoạt

```powershell
.venv\Scripts\Activate.ps1
```

Nếu PowerShell báo `running scripts is disabled on this system`:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Chọn `Y`, sau đó:

```powershell
.venv\Scripts\Activate.ps1
```

Terminal phải có:

```text
(.venv) PS C:\...\drowsiness_detection>
```

## 6.4. Xác nhận `.venv`

```powershell
python --version
where.exe python
python -m pip --version
```

`where.exe python` phải ưu tiên:

```text
...\drowsiness_detection\.venv\Scripts\python.exe
```

Nếu chưa đúng, không tiếp tục cài dependency.

---

# 7. Cài dependency

## 7.1. Công cụ package

```powershell
python -m pip install --upgrade pip
python -m pip install "setuptools<81" wheel
```

`setuptools<81` được giữ vì `face_recognition_models` sử dụng `pkg_resources`. Warning `pkg_resources is deprecated` có thể xuất hiện; trong môi trường hiện tại đó là warning, không phải lỗi runtime.

## 7.2. Thư viện chính

```powershell
python -m pip install opencv-python numpy PyQt5 pygame pyttsx3 Pillow pytest
```

---

# 8. Dlib — dependency đặc biệt trên Windows

Không dùng:

```powershell
python -m pip install dlib
```

vì pip có thể tải `dlib-*.tar.gz` và cố build source bằng CMake/Visual Studio.

Dùng wheel đã dựng sẵn:

```powershell
python -m pip install dlib-bin==20.0.1
```

Kiểm tra:

```powershell
python -c "import dlib; print('dlib:', dlib.__version__)"
```

Kết quả môi trường hiện tại đã xác nhận:

```text
dlib: 20.0.1
```

**Không tự ý cài lại `dlib` source.**

---

# 9. Face-recognition

Do `face-recognition` khai báo dependency `dlib`, cài bình thường có thể khiến pip lại cố build `dlib`. Vì vậy cài không kéo dependency:

```powershell
python -m pip install face-recognition==1.3.0 --no-deps
```

Cài model:

```powershell
python -m pip install face-recognition-models==0.3.0
```

Nếu cần cài từ GitHub:

```powershell
python -m pip install git+https://github.com/ageitgey/face_recognition_models
```

Kiểm tra:

```powershell
python -c "import face_recognition; print('face_recognition OK')"
```

---

# 10. Click và pkg_resources

Nếu thiếu Click:

```powershell
python -m pip install "Click>=6.0"
```

Nếu gặp:

```text
ModuleNotFoundError: No module named 'pkg_resources'
```

cài:

```powershell
python -m pip install "setuptools<81"
```

Kiểm tra:

```powershell
python -c "import pkg_resources; print('pkg_resources OK')"
```

---

# 11. requirements.txt

Nội dung mục tiêu:

```text
# Computer Vision
opencv-python
numpy

# Face Recognition
dlib-bin==20.0.1
face-recognition==1.3.0
face-recognition-models==0.3.0

# GUI
PyQt5

# Audio / TTS
pygame
pyttsx3

# Image
Pillow

# Testing
pytest

# Compatibility
setuptools<81
```

### Lưu ý

Do `face-recognition` khai báo `dlib` trong metadata nhưng project dùng `dlib-bin`, việc dựng môi trường chuẩn không nên phụ thuộc vào:

```powershell
python -m pip install -r requirements.txt
```

Nếu pip hiện:

```text
Collecting dlib
Using cached dlib-*.tar.gz
Building wheel for dlib
```

thì **dừng lại**. Môi trường chuẩn là:

```text
dlib-bin
    ↓
face-recognition --no-deps
    ↓
face-recognition-models
```

---

# 12. Kiểm tra toàn bộ môi trường

```powershell
python -c "import cv2; print('OpenCV:', cv2.__version__)"
python -c "import numpy; print('NumPy:', numpy.__version__)"
python -c "import dlib; print('dlib:', dlib.__version__)"
python -c "import face_recognition; print('face_recognition OK')"
```

Kiểm tra toàn bộ:

```powershell
python -c "import cv2, numpy, dlib, face_recognition, face_recognition_models, PyQt5, pygame, pyttsx3, PIL; print('ALL LIBRARIES OK')"
```

Kết quả mục tiêu:

```text
ALL LIBRARIES OK
```

Môi trường đã xác nhận:

```text
Python 3.13.15
OpenCV             OK
NumPy              OK
dlib 20.0.1        OK
face-recognition   OK
face-recognition-models OK
PyQt5              OK
pygame 2.6.1       OK
pyttsx3            OK
Pillow             OK
```

---

# 13. Vai trò thư viện

| Thư viện | Vai trò |
|---|---|
| OpenCV | Webcam, frame, image processing |
| face-recognition | Face processing/detection |
| dlib | Facial landmark processing |
| dlib-bin | Wheel dlib cho Windows hiện tại |
| face-recognition-models | Model files |
| NumPy | Tính toán hình học/vector |
| PyQt5 | Desktop GUI |
| pygame | Audio alert |
| pyttsx3 | Text-to-Speech |
| Pillow | Image utilities |
| pytest | Unit tests |

---

# 14. Sáu tầng xử lý

```text
Detection
    ↓
Landmark
    ↓
Measurement
    ↓
Temporal Analysis
    ↓
Decision
    ↓
Alert
```

- **Detection:** Frame → Face Bounding Box
- **Landmark:** Face → Facial Landmarks
- **Measurement:** Landmarks → EAR / MAR / Head Pose
- **Temporal Analysis:** chuỗi EAR → Eye Closure / PERCLOS
- **Decision:** Measurements → Drowsiness Score → Status
- **Alert:** Status → Audio / TTS / GUI

Không trộn tất cả thành một function.

---

# 15. Face detection

Input:

```text
BGR frame từ OpenCV
```

Output:

```text
face locations / bounding boxes
```

MVP:
- hỗ trợ ít nhất một khuôn mặt;
- không có mặt → `NO_FACE`;
- nhiều mặt → có thể chọn khuôn mặt lớn nhất.

Không tính score như bình thường khi không có khuôn mặt.

---

# 16. Facial landmarks

Cần xác định:
- mắt trái;
- mắt phải;
- miệng;
- các điểm cần cho head pose.

Landmark detector độc lập với drowsiness scoring.

---

# 17. EAR — Eye Aspect Ratio

Với 6 điểm mắt:

```text
        P2 -------- P3
      /                \
    P1                    P4
      \                /
        P6 -------- P5
```

Công thức:

```text
EAR = (||P2-P6|| + ||P3-P5||) / (2 * ||P1-P4||)
```

Function:

```python
calculate_ear(eye_points) -> float
```

Không đặt threshold trong function.

---

# 18. Eye state và eye closure duration

Ví dụ:

```text
EAR >= EAR_THRESHOLD → OPEN
EAR < EAR_THRESHOLD  → CLOSED
```

Một frame `CLOSED` không đồng nghĩa với buồn ngủ.

Theo dõi chuỗi:

```text
OPEN → CLOSED → OPEN
```

thường là chớp mắt; trong khi:

```text
OPEN → CLOSED → CLOSED → CLOSED → ... → OPEN
```

có thể là dấu hiệu buồn ngủ.

Duration là tham số thực nghiệm.

---

# 19. PERCLOS

```text
PERCLOS = closed-eye time / observation time × 100%
```

Ví dụ:

```text
Observation = 60 giây
Closed = 15 giây
PERCLOS = 25%
```

Kiến trúc:

```text
Eye state
   ↓
Timestamped samples
   ↓
Observation window
   ↓
PERCLOS
```

Không tính PERCLOS từ một frame.

---

# 20. MAR — Mouth Aspect Ratio

MAR hỗ trợ phát hiện ngáp:

```text
MAR thấp → miệng đóng/bình thường
MAR cao  → miệng mở
```

Một lần mở miệng không đồng nghĩa với ngáp. Phải xét độ mở + duration + pattern.

```python
calculate_mar(mouth_points) -> float
```

---

# 21. Head pose

Theo dõi:
- Pitch
- Yaw
- Roll

Mục đích:
- hỗ trợ phát hiện cúi đầu;
- hỗ trợ phát hiện gật đầu;
- bổ sung tín hiệu cho drowsiness engine.

Không dùng head pose một mình để kết luận buồn ngủ.

---

# 22. Drowsiness Score

Mô hình MVP ban đầu:

| Tín hiệu | Điểm tối đa |
|---|---:|
| Eye closure | 40 |
| PERCLOS | 30 |
| Yawning | 15 |
| Head pose | 15 |
| **Tổng** | **100** |

Phân loại thử nghiệm:

```text
0 - 30     NORMAL
31 - 60    WARNING
61 - 100   DANGER
```

Đây là **mô hình thực nghiệm của project**, không phải tiêu chuẩn y khoa.

Đặt trong `config/settings.py`:

```python
EAR_THRESHOLD = ...
EYE_CLOSED_DURATION = ...
PERCLOS_THRESHOLD = ...
MAR_THRESHOLD = ...
WARNING_SCORE = ...
DANGER_SCORE = ...
```

---

# 23. Temporal smoothing và state machine

Realtime phải tránh:

```text
NORMAL → WARNING → NORMAL → WARNING → ...
```

Có thể dùng:
- rolling window;
- moving average;
- consecutive frames;
- state machine;
- cooldown.

State:

```text
NO_FACE
NORMAL
WARNING
DANGER
```

Không chuyển sang `DANGER` chỉ vì một frame bất thường.

---

# 24. Alert

`NORMAL`: không cảnh báo.

`WARNING`:

```text
Bạn đang có dấu hiệu buồn ngủ.
```

`DANGER`:

```text
Cảnh báo! Bạn đang buồn ngủ.
Hãy dừng xe nghỉ ngơi.
```

Có `cooldown` để tránh phát liên tục.

---

# 25. GUI / UX UI SPECIFICATION

GUI sử dụng **PyQt5**. Đây là ứng dụng desktop phục vụ giám sát buồn ngủ realtime.

## 25.1. Nguyên tắc UX/UI

Mục tiêu giao diện:

- Người dùng nhìn vào màn hình chính và biết ngay hệ thống đang hoạt động hay không.
- Trạng thái buồn ngủ phải nổi bật hơn các thông số kỹ thuật.
- Nút `START`, `STOP`, `CAMERA`, `SETTINGS`, `HISTORY` phải dễ nhận biết.
- Không đưa quá nhiều thông tin kỹ thuật lên màn hình chính.
- Không để GUI chứa thuật toán EAR/PERCLOS/scoring.
- GUI chỉ nhận dữ liệu từ processing pipeline và gửi command xuống application layer.
- Không làm giao diện quá giống dashboard doanh nghiệp; đây là ứng dụng giám sát realtime.
- Ưu tiên dark theme, độ tương phản cao và hiển thị tốt trong điều kiện ánh sáng thấp.
- Màu trạng thái chỉ dùng để biểu diễn trạng thái:
  - NORMAL
  - WARNING
  - DANGER
  - NO_FACE
  - CAMERA_ERROR

## 25.2. Luồng người dùng

```text
MỞ ỨNG DỤNG
    ↓
MAIN SCREEN
    ↓
Kiểm tra camera
    ↓
Chưa chọn camera?
    ├── YES → CAMERA SELECTION
    └── NO  → CAMERA PREVIEW
                    ↓
                 START
                    ↓
             REALTIME ANALYSIS
                    ↓
        NORMAL / WARNING / DANGER
                    ↓
             AUDIO / TTS ALERT
                    ↓
             HISTORY / REPORT
```

## 25.3. Các màn hình bắt buộc

### Screen 1 — Main / Dashboard

Đây là màn hình chính.

```text
+-------------------------------------------------------------------+
|  DRIVER DROWSINESS DETECTION                         ● SYSTEM READY|
+-------------------------------------------------------------------+
|                                                                   |
|  +--------------------------------+  +---------------------------+ |
|  |                                |  |  DRIVER STATUS             | |
|  |                                |  |                            | |
|  |        CAMERA PREVIEW          |  |       NORMAL               | |
|  |                                |  |                            | |
|  |       [ FACE + LANDMARK ]      |  |  Drowsiness Score  12/100 | |
|  |                                |  |                            | |
|  |                                |  |  EAR       0.27            | |
|  |                                |  |  MAR       0.18            | |
|  |                                |  |  PERCLOS   4.2%            | |
|  |                                |  |  Pitch     2°              | |
|  |                                |  |  Yaw       3°              | |
|  |                                |  |  Roll      1°              | |
|  +--------------------------------+  +---------------------------+ |
|                                                                   |
|  Camera: Integrated Camera     FPS: 28        Face: Detected      |
|                                                                   |
|  [ START ] [ STOP ] [ CAMERA ] [ SETTINGS ] [ HISTORY ]           |
+-------------------------------------------------------------------+
```

Thông tin chính:

- Camera preview.
- Face bounding box.
- Facial landmarks tùy chế độ debug.
- Current status.
- Drowsiness Score.
- EAR.
- MAR.
- PERCLOS.
- Head pose.
- FPS.
- Camera name.
- Face detected/not detected.

### Screen 2 — Camera Selection

Bắt buộc phải có vì hệ thống không nên hard-code `VideoCapture(0)` trong toàn bộ application.

```text
+--------------------------------------------------+
|                 CAMERA SOURCE                    |
+--------------------------------------------------+
| Source type:                                     |
| [ Webcam / USB Camera ▼ ]                        |
|                                                  |
| Available cameras:                               |
| [ Integrated Camera                         ▼ ]  |
|                                                  |
| Preview:                                         |
| +----------------------------------------------+ |
| |                                              | |
| |              CAMERA PREVIEW                  | |
| |                                              | |
| +----------------------------------------------+ |
|                                                  |
| Resolution: [ 1280 x 720 ▼ ]                    |
| FPS:        [ 30 ▼ ]                             |
|                                                  |
| [ TEST CAMERA ]      [ SAVE ]      [ CANCEL ]    |
+--------------------------------------------------+
```

Các loại input cần thiết kế từ đầu:

### A. Webcam / USB Camera

Ví dụ:

```text
Camera 0
Camera 1
Camera 2
```

Hệ thống phải scan camera khả dụng thay vì giả định camera luôn là `0`.

### B. iPhone Camera qua mạng

Cho phép nhập:

```text
Stream URL:
[ rtsp://...                         ]
```

hoặc:

```text
[ http://.../video ]
```

Tùy ứng dụng camera trên iPhone, stream có thể là HTTP/MJPEG hoặc RTSP.

Không hard-code một app iPhone cụ thể.

Kiến trúc:

```text
iPhone
   ↓
Camera App
   ↓
Wi-Fi / Network
   ↓
IP Stream
   ↓
OpenCV VideoCapture
   ↓
Frame Processing
```

Điều kiện:

- PC và iPhone nên cùng mạng LAN.
- URL phải được kiểm tra trước khi START.
- Nếu stream lỗi → `CAMERA_ERROR`.
- Có nút `TEST CONNECTION`.
- Không đưa logic network stream vào face detection.

### C. Video File — chế độ test

Có thể mở:

```text
.mp4
.avi
.mov
.mkv
```

Mục đích:

- test thuật toán;
- tái hiện cùng một tình huống;
- đánh giá threshold;
- demo khi không có webcam.

Đây là nguồn input test, không phải camera realtime thực tế.

## 25.4. Camera abstraction

Không viết:

```python
cap = cv2.VideoCapture(0)
```

rải rác trong project.

Thiết kế:

```text
CameraSource
├── WebcamSource
├── NetworkStreamSource
└── VideoFileSource
```

Interface logic:

```python
open()
read()
is_opened()
release()
get_name()
get_fps()
```

Application chỉ làm việc với `CameraSource`.

Ví dụ:

```text
GUI
 ↓
CameraManager
 ↓
CameraSource
 ├── WebcamSource
 ├── NetworkStreamSource
 └── VideoFileSource
 ↓
OpenCV Frame
```

## 25.5. Screen 3 — Settings

Các nhóm cài đặt:

### Detection

- Face detection enabled.
- Show face box.
- Show landmarks.

### Drowsiness

- EAR threshold.
- Eye closure duration.
- PERCLOS threshold.
- MAR threshold.
- Head pose threshold.
- Warning score.
- Danger score.

### Alert

- Enable sound.
- Enable TTS.
- Alert volume.
- Alert cooldown.
- Warning message.
- Danger message.

### Display

- Show technical metrics.
- Show FPS.
- Show landmarks.
- Mirror camera.
- Resolution.

Không cho người dùng sửa configuration trực tiếp trong source code.

## 25.6. Screen 4 — History

Hiển thị các sự kiện:

```text
+----------------------------------------------------------------+
| DROWSINESS HISTORY                                             |
+----------------------------------------------------------------+
| Time       | Score | Status  | Reason              | Alert      |
|------------|-------|---------|---------------------|------------|
| 09:30:21   | 72    | DANGER  | Eyes closed, PERCLOS| TTS        |
| 09:28:05   | 43    | WARNING | Long eye closure    | Beep       |
| 09:20:11   | 12    | NORMAL  | -                   | -          |
+----------------------------------------------------------------+
| [ FILTER ] [ EXPORT CSV ] [ CLEAR ]                            |
+----------------------------------------------------------------+
```

History chỉ hiển thị event quan trọng, không lưu từng frame.

## 25.7. Screen 5 — About / Help

Hiển thị:

- Tên đề tài.
- Môn học.
- Công nghệ sử dụng.
- Phiên bản.
- Giới hạn của hệ thống.
- Thông báo:
  - đây là project nghiên cứu/đồ án;
  - không phải thiết bị an toàn lái xe được chứng nhận;
  - không phải thiết bị chẩn đoán y khoa.

## 25.8. Trạng thái hệ thống

### NORMAL

Hiển thị:

```text
NORMAL
Driver appears alert
```

### WARNING

Hiển thị:

```text
WARNING
Signs of drowsiness detected
```

và có cảnh báo nhẹ.

### DANGER

Hiển thị lớn:

```text
DANGER
DROWSINESS DETECTED
Please stop and rest
```

và phát cảnh báo mạnh.

### NO_FACE

```text
NO FACE
Please position your face in front of the camera
```

Không tính score như một trường hợp NORMAL.

### CAMERA_ERROR

```text
CAMERA ERROR
Please check camera connection
```

Có nút:

```text
[ SELECT CAMERA ]
```

## 25.9. Nút chức năng

| Nút | Chức năng |
|---|---|
| START | Bắt đầu xử lý realtime |
| STOP | Dừng xử lý |
| CAMERA | Chọn camera/input |
| TEST CAMERA | Kiểm tra nguồn camera |
| SETTINGS | Mở cấu hình |
| HISTORY | Xem lịch sử |
| EXPORT CSV | Xuất sự kiện |
| MUTE | Tắt/bật âm thanh |
| MIRROR | Lật hình camera |
| FULLSCREEN | Toàn màn hình |
| ABOUT | Thông tin project |
| EXIT | Thoát ứng dụng |

## 25.10. Behavior của START/STOP

Khi `START`:

```text
Camera opened
    ↓
Frame capture
    ↓
Face detection
    ↓
Analysis
    ↓
GUI update
```

Khi `STOP`:

```text
Stop processing
    ↓
Release frame loop
    ↓
Keep GUI alive
```

Không được đóng ứng dụng khi người dùng nhấn STOP.

## 25.11. Performance UI

GUI không được block bởi camera loop.

Không làm:

```text
while True:
    read camera
    process face
    update GUI
```

trực tiếp trong GUI thread nếu khiến giao diện bị treo.

Ưu tiên:

```text
GUI Thread
    ↓
Worker / Processing Thread
    ↓
Camera + CV pipeline
    ↓
Signal
    ↓
GUI update
```

PyQt5 `QThread` hoặc worker pattern có thể được sử dụng.

Chỉ đưa dữ liệu cần thiết về GUI:

```python
Frame
Metrics
Status
Score
Reasons
FPS
```

Không truyền object xử lý nội bộ không cần thiết.

## 25.12. Debug mode

GUI có thể có:

```text
DEBUG MODE: ON/OFF
```

Khi ON:

- hiện landmarks;
- hiện bounding box;
- hiện EAR;
- hiện MAR;
- hiện PERCLOS;
- hiện Pitch/Yaw/Roll;
- hiện processing time.

Khi OFF:

- chỉ hiển thị thông tin người dùng cần.

Mặc định:

```text
DEBUG MODE = OFF
```

## 25.13. Không được làm

AI/code assistant không được:

- nhét thuật toán vào file GUI;
- hard-code camera index trong GUI;
- hard-code threshold trong widget;
- tạo UI trước khi camera/detection pipeline có interface ổn định;
- dùng sleep/blocking loop trong GUI thread;
- tạo quá nhiều popup;
- để cảnh báo màu sắc là tín hiệu duy nhất;
- thay đổi logic scoring chỉ để phục vụ giao diện.

---
# 25.14. Hợp đồng dữ liệu giữa CV Engine và GUI

GUI nên nhận một object kết quả thống nhất:

```python
{
    "frame": frame,
    "face_detected": True,
    "face_count": 1,
    "ear_left": 0.27,
    "ear_right": 0.28,
    "ear_avg": 0.275,
    "mar": 0.18,
    "perclos": 4.2,
    "pitch": 2.0,
    "yaw": 3.0,
    "roll": 1.0,
    "score": 12,
    "status": "NORMAL",
    "reasons": [],
    "fps": 28.0,
    "timestamp": "...",
}
```

Tên field có thể điều chỉnh khi triển khai nhưng phải có một contract rõ ràng.

GUI không tự tính:

```text
EAR
MAR
PERCLOS
Drowsiness Score
```

GUI chỉ render kết quả.

---

# 25.15. Camera input contract

Camera layer phải trả về frame thống nhất:

```python
frame = camera.read()
```

Các loại nguồn:

```text
WEBCAM
USB_CAMERA
NETWORK_STREAM
VIDEO_FILE
```

Camera manager chịu trách nhiệm:

```text
detect_sources()
select_source()
open()
read()
release()
```

Drowsiness engine không cần biết frame đến từ webcam hay iPhone.

Điều này cho phép đổi camera mà không phải sửa thuật toán.

---

# 25.16. Prompt AI triển khai UX/UI sau PHASE 1–3

Sau khi hoàn thành ổn định:

```text
PHASE 1 — Webcam
PHASE 2 — Face Detection
PHASE 3 — Facial Landmark
```

hãy dùng prompt sau cho AI coding agent:

```text
Bạn là senior Python/PyQt5 developer và software architect.

Hãy đọc TOÀN BỘ document.md trước khi code.

PROJECT:
Hệ thống cảnh báo buồn ngủ cho tài xế
Python 3.13 + OpenCV + face-recognition + dlib-bin + PyQt5

TRẠNG THÁI HIỆN TẠI:
- PHASE 0 đã hoàn thành.
- PHASE 1 đã hoàn thành.
- PHASE 2 đã hoàn thành.
- PHASE 3 đã hoàn thành.
- Webcam/camera pipeline đã có thể lấy frame.
- Face detection đã hoạt động.
- Facial landmarks đã hoạt động.
- Chưa được tự ý triển khai EAR/PERCLOS/Drowsiness Score nếu chưa tới phase.

MỤC TIÊU LẦN NÀY:
Thiết kế và triển khai lớp UX/UI nền tảng theo section "GUI / UX UI SPECIFICATION"
trong document.md.

YÊU CẦU QUAN TRỌNG:
1. Không phá code Phase 1–3 đang chạy.
2. Không thay đổi thuật toán face detection/landmark.
3. Không đưa EAR/PERCLOS/scoring vào GUI.
4. Không viết toàn bộ GUI vào main.py.
5. Không hard-code camera index trong GUI.
6. Không tự ý thêm dependency nếu PyQt5 hiện tại đã đủ.
7. Nếu cần dependency mới, phải giải thích trước và cập nhật requirements.txt.
8. GUI phải giao tiếp qua application/service layer hoặc signal/slot.
9. Camera phải được trừu tượng hóa qua CameraSource/CameraManager.
10. UI phải có khả năng mở rộng từ webcam sang network stream/iPhone và video file.
11. GUI thread không được bị block bởi camera loop.
12. Ưu tiên QThread/worker + signal/slot.
13. Không thay đổi Python version.
14. Không sửa requirements liên quan dlib nếu không cần.
15. Sau mỗi thay đổi phải chạy test/import và xác nhận project vẫn chạy.

UX/UI CẦN CÓ:

MAIN DASHBOARD:
- Camera preview lớn.
- Face bounding box.
- Trạng thái NORMAL/WARNING/DANGER/NO_FACE/CAMERA_ERROR.
- Drowsiness Score placeholder nếu engine chưa có.
- Metrics panel có thể hiển thị các metric đã có.
- FPS.
- Face detected.
- Camera name.
- START.
- STOP.
- CAMERA.
- SETTINGS.
- HISTORY.
- MUTE.
- MIRROR.
- FULLSCREEN.

CAMERA SELECTION:
- Scan camera khả dụng.
- Hiển thị danh sách webcam/USB camera.
- Preview camera.
- Test camera.
- Chọn resolution.
- Chọn FPS.
- Thiết kế source type:
  - Webcam/USB
  - Network Stream
  - Video File
- Network Stream cho phép nhập URL.
- Không hard-code giao thức cụ thể.
- iPhone chỉ là một trường hợp của Network Stream.

SETTINGS:
- Detection display settings.
- Camera settings.
- Alert settings.
- Display settings.
- Debug mode.

HISTORY:
- Thiết kế UI trước, database integration có thể mock nếu Phase 12 chưa tới.
- Bảng event.
- Filter.
- Export CSV placeholder nếu backend chưa có.

ABOUT:
- Tên project.
- Công nghệ.
- Mục đích.
- Disclaimer.

DESIGN:
- Dark theme.
- Modern desktop application.
- Tối giản.
- Ưu tiên readability.
- Status phải nổi bật.
- Không dùng quá nhiều màu.
- Không lạm dụng animation.
- Button rõ ràng.
- Camera preview là thành phần lớn nhất.
- Responsive khi resize cửa sổ.

KIẾN TRÚC FILE:
Ưu tiên:

gui/
├── main_window.py
├── widgets.py
├── camera_selector.py
├── status_panel.py
├── metrics_panel.py
├── settings_dialog.py
└── history_dialog.py

camera/
├── camera.py
├── camera_source.py
└── camera_manager.py

Nếu project hiện tại có tên file khác, hãy đọc code trước và tái sử dụng thay vì tạo duplicate.

QUY TRÌNH:
BƯỚC 1:
Đọc document.md và toàn bộ source code hiện tại.

BƯỚC 2:
Kiểm tra Phase 1–3 đang hoạt động.

BƯỚC 3:
Phân tích kiến trúc hiện tại.

BƯỚC 4:
Đề xuất các file cần tạo/sửa và trách nhiệm từng file.

BƯỚC 5:
Triển khai CameraSource/CameraManager nếu cần.

BƯỚC 6:
Triển khai Main Dashboard.

BƯỚC 7:
Triển khai Camera Selection.

BƯỚC 8:
Triển khai Settings UI.

BƯỚC 9:
Triển khai History UI dạng placeholder nếu database chưa sẵn sàng.

BƯỚC 10:
Kết nối camera preview thật vào GUI.

BƯỚC 11:
Chạy ứng dụng và test:
- mở app;
- chọn camera;
- preview;
- START;
- STOP;
- đổi camera;
- resize window;
- đóng app;
- camera lỗi;
- không có face.

BƯỚC 12:
Chạy pytest/import test nếu có.

SAU KHI CODE:
Báo cáo rõ:
- file đã tạo;
- file đã sửa;
- kiến trúc;
- cách chạy;
- test đã thực hiện;
- lỗi còn tồn tại;
- phase nào vẫn chưa triển khai.

KHÔNG:
- tạo fake drowsiness algorithm;
- tự ý thêm machine learning;
- tự ý thêm database;
- tự ý thay đổi threshold;
- viết tất cả vào main.py;
- bỏ qua document.md.

MỤC TIÊU CUỐI:
Có một GUI PyQt5 sạch, hiện đại, chạy realtime với camera thật,
kiến trúc tách biệt GUI ↔ Camera ↔ Computer Vision,
và sẵn sàng để tích hợp PHASE 4 trở đi.
```

Prompt trên chỉ được dùng sau khi PHASE 1–3 đã chạy ổn định.

# 26. Database

SQLite cho MVP mở rộng.

Bảng `drowsiness_events`:

```text
id
timestamp
ear
mar
perclos
pitch
yaw
roll
score
status
alert_level
```

Database layer độc lập với camera và GUI.

---

# 27. Logging

Log:

```text
timestamp
FPS
face detected
EAR
MAR
PERCLOS
score
status
alert
errors
```

Không ghi frame/image liên tục vào log.

---

# 28. Testing

## Unit test EAR
- mắt mở;
- mắt nhắm;
- input sai;
- điểm trùng.

## Unit test MAR
- miệng đóng;
- miệng mở;
- input sai.

## Unit test PERCLOS

```text
60 samples
15 closed
→ khoảng 25%
```

## Unit test Score

```text
score thấp → NORMAL
score trung bình → WARNING
score cao → DANGER
```

---

# 29. Test cases realtime

### TC01 — Mắt mở

```text
EAR bình thường
PERCLOS thấp
NORMAL
```

### TC02 — Chớp mắt

```text
EAR giảm ngắn hạn
không cảnh báo
```

### TC03 — Nhắm mắt lâu

```text
EAR thấp liên tục
WARNING/DANGER tùy duration
```

### TC04 — Ngáp

```text
MAR tăng
nếu đủ duration → yawning event
```

### TC05 — Cúi đầu

```text
Pitch thay đổi
tăng tín hiệu hỗ trợ
```

### TC06 — Không có mặt

```text
NO_FACE
không tính drowsiness như bình thường
```

### TC07 — Ánh sáng yếu

```text
Hệ thống vẫn chạy, nhưng độ ổn định có thể giảm
```

### TC08 — Đeo kính

```text
test riêng
```

---

# 30. Đánh giá hệ thống

Cần đo:

- **Accuracy:** tỷ lệ dự đoán đúng.
- **Precision:** độ chính xác của cảnh báo dương tính.
- **Recall:** khả năng phát hiện trường hợp buồn ngủ.
- **F1-score:** kết hợp Precision và Recall.
- **False Positive:** tỉnh táo nhưng báo buồn ngủ.
- **False Negative:** buồn ngủ nhưng không báo.
- **FPS:** tốc độ xử lý realtime.
- **Response Time:** thời gian từ khi đủ điều kiện cảnh báo đến khi phát cảnh báo.

---

# 31. Thu thập dữ liệu

MVP có thể test bằng webcam.

Khi cần đánh giá tốt hơn, tạo dataset có label:

```text
NORMAL
DROWSY
```

Có thể mở rộng:

```text
EYES_OPEN
EYES_CLOSED
YAWNING
HEAD_DOWN
DROWSY
```

Dữ liệu dùng để điều chỉnh threshold không nên đồng thời được dùng làm tập test cuối cùng.

---

# 32. Lộ trình phát triển

## PHASE 0 — Environment

```text
Python 3.13
.venv
Dependencies
Import test
```

**Trạng thái: DONE**

## PHASE 1 — Webcam

Tạo `camera_test.py`:
- `cv2.VideoCapture(0)`;
- kiểm tra camera;
- đọc frame;
- hiển thị realtime;
- FPS;
- Q để thoát;
- release camera;
- destroy windows.

## PHASE 2 — Face Detection

Tạo `detection/face_detector.py`:
- detect face;
- bounding box;
- số lượng face.

## PHASE 3 — Facial Landmark

- landmarks;
- điểm mắt;
- điểm miệng.

## PHASE 3.5 — UX/UI Foundation

Sau khi PHASE 1–3 ổn định, có thể triển khai **UX/UI Foundation** theo section 25.

Phạm vi:
- Main Dashboard.
- Camera Selection.
- CameraSource/CameraManager.
- Settings UI.
- History UI placeholder.
- About/Help.
- Worker/QThread architecture.
- Kết nối camera preview vào GUI.

Không triển khai:
- Drowsiness Score thật.
- PERCLOS thật.
- Alert logic thật.

Các phần trên chỉ được tích hợp khi tới đúng phase.

## PHASE 4 — EAR

- mắt trái;
- mắt phải;
- EAR;
- hiển thị EAR.

## PHASE 5 — Eye State

```text
OPEN / CLOSED
```

và duration.

## PHASE 6 — PERCLOS

- observation window;
- timestamps;
- PERCLOS;
- reset.

## PHASE 7 — MAR

- MAR;
- mouth open;
- yawning duration.

## PHASE 8 — Head Pose

- Pitch;
- Yaw;
- Roll.

## PHASE 9 — Drowsiness Engine

Kết hợp:

```text
EAR + Eye Closure + PERCLOS + MAR + Head Pose
```

Output đề xuất:

```python
{
    "score": 72,
    "status": "DANGER",
    "reasons": [
        "eyes_closed_long",
        "high_perclos"
    ]
}
```

## PHASE 10 — Alert

- beep;
- pygame;
- pyttsx3;
- cooldown.

## PHASE 11 — GUI

- camera;
- metrics;
- status;
- score;
- controls.

## PHASE 12 — SQLite

- events;
- history;
- statistics.

## PHASE 13 — Evaluation

- test cases;
- dataset;
- metrics;
- threshold tuning.

---

# 33. MVP

MVP không cần:
- database;
- GUI phức tạp;
- login;
- cloud;
- machine learning training;
- nhận diện danh tính tài xế.

MVP cần:

```text
Webcam
 ↓
Face
 ↓
Landmarks
 ↓
Eyes
 ↓
EAR
 ↓
Eye Closure
 ↓
PERCLOS
 ↓
Drowsiness Score
 ↓
Alert
```

Sau khi MVP ổn định mới mở rộng.

---

# 34. Điều kiện hoàn thành

## Environment
- [x] Python 3.13
- [x] `.venv`
- [x] dependencies
- [x] import test

## Computer Vision
- [ ] webcam
- [ ] face detection
- [ ] landmarks
- [ ] eye detection
- [ ] EAR
- [ ] PERCLOS
- [ ] MAR
- [ ] head pose

## Decision
- [ ] drowsiness score
- [ ] state machine
- [ ] temporal smoothing

## Alert
- [ ] audio
- [ ] TTS
- [ ] cooldown

## Application
- [ ] GUI
- [ ] history
- [ ] SQLite

## Evaluation
- [ ] test cases
- [ ] Accuracy
- [ ] Precision
- [ ] Recall
- [ ] F1
- [ ] FPS
- [ ] Response Time

---

# 34.1. Điều kiện hoàn thành UX/UI Foundation

- [ ] Main Dashboard
- [ ] Camera Selection
- [ ] Camera scan
- [ ] Camera preview
- [ ] Camera test
- [ ] START/STOP
- [ ] Status panel
- [ ] Metrics panel
- [ ] Settings dialog
- [ ] History screen
- [ ] About/Help
- [ ] Debug mode
- [ ] Mirror mode
- [ ] Fullscreen
- [ ] Dark theme
- [ ] GUI không block
- [ ] Camera layer không hard-code vào GUI
- [ ] Có thể mở rộng Network Stream/iPhone
- [ ] Có xử lý CAMERA_ERROR
- [ ] Có xử lý NO_FACE
- [ ] Phase 1–3 vẫn chạy sau khi tích hợp UI

---

# 35. Git

`.gitignore`:

```gitignore
.venv/
__pycache__/
*.pyc
.idea/
.vscode/
data/*.db
logs/
.env
```

Không commit `.venv`.

---

# 36. Lệnh thường dùng

Kích hoạt:

```powershell
.venv\Scripts\Activate.ps1
```

Tắt:

```powershell
deactivate
```

Kiểm tra:

```powershell
python --version
where.exe python
python -m pip --version
python -m pip list
```

Cài package:

```powershell
python -m pip install PACKAGE
```

Gỡ package:

```powershell
python -m pip uninstall PACKAGE
```

Chạy project:

```powershell
python main.py
```

Chạy test:

```powershell
pytest
```

---

# 37. Debug dependency

Khi gặp:

```text
Failed to build dlib
```

không lập tức cài lại Python.

Kiểm tra:

```powershell
python --version
where.exe python
python -c "import dlib; print(dlib.__version__)"
```

Nếu `dlib` đã import được thì không cài lại `dlib` source.

Nếu `face_recognition` lỗi:

```powershell
python -c "import face_recognition; print('OK')"
```

Nếu model lỗi:

```powershell
python -c "import face_recognition_models; print(face_recognition_models.__file__)"
```

Nếu `pkg_resources` lỗi:

```powershell
python -m pip install "setuptools<81"
```

Không chạy nhiều lệnh cài package ngẫu nhiên khi chưa xác định nguyên nhân.

---

# 38. Quy trình AI phát triển một feature

Mỗi yêu cầu code mới phải xác định:

1. Phase nào?
2. File nào?
3. Input?
4. Output?
5. Dependency?
6. Module nào bị ảnh hưởng?
7. Test thế nào?

Ví dụ tính năng EAR:

```text
analysis/ear.py
       ↓
unit test
       ↓
landmark integration
       ↓
camera integration
```

Không nhét tất cả vào `main.py`.

---

# 39. Quy tắc debug code

1. Đọc traceback đầy đủ.
2. Xác định module lỗi.
3. Kiểm tra `.venv`.
4. Kiểm tra Python version.
5. Kiểm tra package version.
6. Test import độc lập.
7. Sửa lỗi nhỏ nhất.
8. Chạy lại test.
9. Không thay đổi nhiều thành phần cùng lúc.
10. Không cài dependency mới nếu chưa xác định dependency đó thực sự cần.

---

# 40. Next step — PHASE 1

Môi trường đã hoàn thành.

**Không cài thêm thư viện nếu chưa có lý do kỹ thuật rõ ràng.**

Bắt đầu:

```text
PHASE 1 — WEBCAM TEST
```

Tạo:

```text
camera_test.py
```

Yêu cầu:

1. `cv2.VideoCapture(0)`.
2. Kiểm tra camera mở thành công.
3. Đọc frame.
4. Resize nếu cần.
5. Hiển thị frame.
6. Hiển thị FPS.
7. Nhấn `Q` để thoát.
8. Release camera.
9. Destroy windows.

Sau khi Phase 1 chạy ổn định mới chuyển sang Face Detection.

---

# 41. Chuỗi phát triển bắt buộc

```text
ENVIRONMENT
    ↓
WEBCAM
    ↓
FACE DETECTION
    ↓
LANDMARK
    ↓
EAR
    ↓
EYE DURATION
    ↓
PERCLOS
    ↓
MAR
    ↓
HEAD POSE
    ↓
DROWSINESS ENGINE
    ↓
ALERT
    ↓
GUI
    ↓
DATABASE
    ↓
TESTING
    ↓
EVALUATION
```

Không bỏ qua phase nền tảng để nhảy thẳng vào GUI hoặc scoring.

Mục tiêu không chỉ là **chạy được**, mà phải **giải thích được thuật toán, đo lường được kết quả, kiểm thử được hệ thống và có thể trình bày được trong báo cáo môn Thị giác máy tính**.


---

# 42. AI AGENT HANDOFF — NGUYÊN TẮC LÀM VIỆC

AI coding agent phải coi `document.md` là specification chính của project.

Trước khi code:

```text
READ document.md
    ↓
CHECK current phase
    ↓
INSPECT existing files
    ↓
IDENTIFY affected modules
    ↓
IMPLEMENT smallest change
    ↓
RUN TESTS
    ↓
REPORT RESULT
```

Nếu yêu cầu của người dùng mâu thuẫn với document.md:

1. Không tự ý phá kiến trúc.
2. Chỉ thay đổi specification khi người dùng xác nhận.
3. Ghi lại thay đổi vào document.md nếu thay đổi đó trở thành quyết định chính thức của project.

AI không được coi việc "chạy được" là điều kiện duy nhất để hoàn thành.

Một phase chỉ được xem là hoàn thành khi:

```text
CODE
+
TEST
+
INTEGRATION
+
DOCUMENTATION
```

đều đạt yêu cầu.

---

# 43. TRẠNG THÁI HIỆN TẠI CỦA PROJECT

Tại thời điểm viết document:

```text
PHASE 0 — Environment
        DONE

PHASE 1 — Webcam
        TODO / IN PROGRESS

PHASE 2 — Face Detection
        TODO

PHASE 3 — Facial Landmark
        TODO

UX/UI Foundation
        Chỉ triển khai sau khi PHASE 1–3 ổn định

PHASE 4+ — Drowsiness Analysis
        TODO
```

Khi một phase hoàn thành, cập nhật checklist trong document.md.

Không đánh dấu `[x]` nếu chưa thực sự chạy/test.

---

# 44. TÓM TẮT KIẾN TRÚC CUỐI

```text
                    ┌───────────────────────┐
                    │       PyQt5 GUI       │
                    │ Dashboard / Settings  │
                    │ Camera / History      │
                    └───────────┬───────────┘
                                │
                         Signal / Service
                                │
                    ┌───────────▼───────────┐
                    │     CameraManager      │
                    └───────────┬───────────┘
                                │
              ┌─────────────────┼─────────────────┐
              │                 │                 │
        WebcamSource      NetworkSource      VideoSource
              │                 │                 │
              └─────────────────┼─────────────────┘
                                │
                         OpenCV Frame
                                ↓
                       Face Detection
                                ↓
                       Facial Landmark
                                ↓
                       EAR / MAR / Pose
                                ↓
                     Temporal Analysis
                                ↓
                    Drowsiness Engine
                                ↓
                    State + Drowsiness
                                ↓
                       Alert Manager
                         ┌──────┴──────┐
                         ↓             ↓
                       Audio          TTS

                                ↓
                         Event / SQLite
```

Điểm quan trọng:

**GUI, Camera, Computer Vision, Decision Engine, Alert và Database phải là các layer độc lập.**

Mục tiêu của project là tạo ra một hệ thống có thể:

- thay camera mà không sửa thuật toán;
- thay GUI mà không sửa Computer Vision;
- thay threshold mà không sửa GUI;
- test từng module độc lập;
- giải thích được từng thuật toán;
- đo được hiệu năng;
- tái hiện được kết quả;
- dễ mở rộng thành báo cáo/đồ án môn Thị giác máy tính.
