"""
Main GUI Window

PyQt5-based desktop application for drowsiness detection.
"""

from __future__ import annotations
from typing import Optional
from datetime import datetime
import cv2
import numpy as np
from PyQt5.QtWidgets import (
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QDialog,
    QComboBox,
    QSpinBox,
    QDoubleSpinBox,
    QCheckBox,
    QSlider,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QMessageBox,
    QFileDialog,
    QLineEdit,
)
from PyQt5.QtCore import Qt, pyqtSlot, QTimer, QSize
from PyQt5.QtGui import QImage, QPixmap, QFont, QColor
from PyQt5.QtWidgets import QScrollArea

from core.application import ApplicationController
from core.drowsiness_processor import DrowsinessResult
from gui.camera_worker import CameraWorker
from config.settings import get_settings


class CameraPreviewLabel(QLabel):
    """Custom label for displaying camera preview."""

    def __init__(self):
        """Initialize camera preview label."""
        super().__init__()
        self.setMinimumSize(640, 480)
        self.setStyleSheet("background-color: black; border: 2px solid #444;")
        self.setAlignment(Qt.AlignCenter)
        self.setText("No camera input")

    def display_frame(self, frame: np.ndarray) -> None:
        """
        Display a frame.

        Args:
            frame: BGR image (OpenCV format)
        """
        try:
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Resize to fit label
            label_size = self.size()
            frame_resized = cv2.resize(
                rgb_frame, (label_size.width(), label_size.height())
            )

            # Convert to QImage
            h, w, ch = frame_resized.shape
            bytes_per_line = ch * w
            qt_image = QImage(
                frame_resized.data, w, h, bytes_per_line, QImage.Format_RGB888
            )

            # Display
            pixmap = QPixmap.fromImage(qt_image)
            self.setPixmap(pixmap)

        except Exception as e:
            print(f"[ERROR] Failed to display frame: {e}")


class StatusPanel(QWidget):
    """Panel displaying drowsiness status and metrics."""

    def __init__(self):
        """Initialize status panel."""
        super().__init__()
        self.layout = QVBoxLayout()

        # Status label (large, prominent)
        self.status_label = QLabel("WAITING FOR CAMERA")
        self.status_label.setFont(QFont("Arial", 24, QFont.Bold))
        self.status_label.setAlignment(Qt.AlignCenter)
        self.update_status_color("NO_FACE")
        self.layout.addWidget(self.status_label)

        # Score label
        self.score_label = QLabel("Score: -- / 100")
        self.score_label.setFont(QFont("Arial", 18, QFont.Bold))
        self.score_label.setAlignment(Qt.AlignCenter)
        self.layout.addWidget(self.score_label)

        # Metrics grid
        self.metrics_labels = {
            "ear": QLabel("EAR: --"),
            "mar": QLabel("MAR: --"),
            "perclos": QLabel("PERCLOS: --%"),
            "pitch": QLabel("Pitch: --°"),
            "yaw": QLabel("Yaw: --°"),
            "roll": QLabel("Roll: --°"),
            "eye_state": QLabel("Eyes: UNKNOWN"),
            "mouth_state": QLabel("Mouth: UNKNOWN"),
            "face_count": QLabel("Faces: 0"),
            "fps": QLabel("FPS: 0"),
        }

        for label in self.metrics_labels.values():
            label.setFont(QFont("Arial", 11))
            label.setStyleSheet("padding: 5px;")
            self.layout.addWidget(label)

        # Reasons label
        self.reasons_label = QLabel("Reasons: None")
        self.reasons_label.setFont(QFont("Arial", 10))
        self.reasons_label.setStyleSheet("color: orange; padding: 10px;")
        self.layout.addWidget(self.reasons_label)

        self.layout.addStretch()
        self.setLayout(self.layout)

    def update_status_color(self, status: str) -> None:
        """Update status label color based on status."""
        colors = {
            "NORMAL": "#00AA00",  # Green
            "WARNING": "#FFAA00",  # Orange
            "DANGER": "#FF0000",  # Red
            "NO_FACE": "#FFFF00",  # Yellow
            "CAMERA_ERROR": "#FF0000",  # Red
        }
        color = colors.get(status, "#FFFF00")
        self.status_label.setStyleSheet(f"color: {color};")

    def update_result(self, result: DrowsinessResult) -> None:
        """
        Update display with processing result.

        Args:
            result: DrowsinessResult
        """
        # Status
        self.status_label.setText(result.status)
        self.update_status_color(result.status)

        # Score
        self.score_label.setText(f"Score: {result.score} / 100")

        # Metrics
        self.metrics_labels["ear"].setText(f"EAR: {result.ear_avg:.3f}")
        self.metrics_labels["mar"].setText(f"MAR: {result.mar:.3f}")
        self.metrics_labels["perclos"].setText(f"PERCLOS: {result.perclos:.1f}%")
        self.metrics_labels["pitch"].setText(f"Pitch: {result.pitch:.1f}°")
        self.metrics_labels["yaw"].setText(f"Yaw: {result.yaw:.1f}°")
        self.metrics_labels["roll"].setText(f"Roll: {result.roll:.1f}°")
        self.metrics_labels["eye_state"].setText(f"Eyes: {result.eye_state}")
        self.metrics_labels["mouth_state"].setText(f"Mouth: {result.mouth_state}")
        self.metrics_labels["face_count"].setText(f"Faces: {result.face_count}")

        # Reasons
        if result.reasons:
            reasons_text = ", ".join(result.reasons)
            self.reasons_label.setText(f"Reasons: {reasons_text}")
        else:
            self.reasons_label.setText("Reasons: None")

    def update_fps(self, fps: float) -> None:
        """Update FPS display."""
        self.metrics_labels["fps"].setText(f"FPS: {fps:.1f}")


class CameraSelectionDialog(QDialog):
    """Dialog for selecting camera source."""

    def __init__(self, controller: ApplicationController, parent=None):
        """
        Initialize camera selection dialog.

        Args:
            controller: ApplicationController
            parent: Parent widget
        """
        super().__init__(parent)
        self.controller = controller
        self.setWindowTitle("Camera Selection")
        self.setGeometry(100, 100, 600, 400)

        layout = QVBoxLayout()

        # Source type selection
        layout.addWidget(QLabel("Camera Source:"))
        self.source_type_combo = QComboBox()
        self.source_type_combo.addItems(["Webcam", "Network Stream", "Video File"])
        self.source_type_combo.currentTextChanged.connect(self.on_source_type_changed)
        layout.addWidget(self.source_type_combo)

        # Webcam selection
        self.webcam_layout = QHBoxLayout()
        self.webcam_layout.addWidget(QLabel("Camera Device:"))
        self.webcam_combo = QComboBox()
        self.webcam_layout.addWidget(self.webcam_combo)
        layout.addLayout(self.webcam_layout)

        # Network stream URL
        self.network_layout = QHBoxLayout()
        self.network_layout.addWidget(QLabel("Stream URL:"))
        self.network_input = QLineEdit()
        self.network_input.setPlaceholderText("http://... or rtsp://...")
        self.network_layout.addWidget(self.network_input)
        layout.addLayout(self.network_layout)
        self.network_layout.itemAt(0).widget().setVisible(False)
        self.network_layout.itemAt(1).widget().setVisible(False)

        # Video file selection
        self.video_layout = QHBoxLayout()
        self.video_layout.addWidget(QLabel("Video File:"))
        self.video_input = QLineEdit()
        self.video_input.setReadOnly(True)
        self.video_layout.addWidget(self.video_input)
        browse_btn = QPushButton("Browse")
        browse_btn.clicked.connect(self.browse_video_file)
        self.video_layout.addWidget(browse_btn)
        layout.addLayout(self.video_layout)
        self.video_layout.itemAt(0).widget().setVisible(False)
        self.video_layout.itemAt(1).widget().setVisible(False)
        self.video_layout.itemAt(2).widget().setVisible(False)

        # Test button
        test_btn = QPushButton("Test Camera")
        test_btn.clicked.connect(self.test_camera)
        layout.addWidget(test_btn)

        # OK/Cancel buttons
        button_layout = QHBoxLayout()
        ok_btn = QPushButton("Apply")
        ok_btn.clicked.connect(self.accept)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        button_layout.addWidget(ok_btn)
        button_layout.addWidget(cancel_btn)
        layout.addLayout(button_layout)

        self.setLayout(layout)
        self.populate_webcams()

    def populate_webcams(self) -> None:
        """Populate webcam combo box."""
        cameras = self.controller.get_camera_list()
        self.webcam_combo.clear()
        for i in cameras:
            self.webcam_combo.addItem(f"Camera {i}", i)

    def on_source_type_changed(self, source_type: str) -> None:
        """Handle source type change."""
        is_webcam = source_type == "Webcam"
        is_network = source_type == "Network Stream"
        is_video = source_type == "Video File"

        self.webcam_layout.itemAt(0).widget().setVisible(is_webcam)
        self.webcam_layout.itemAt(1).widget().setVisible(is_webcam)
        self.network_layout.itemAt(0).widget().setVisible(is_network)
        self.network_layout.itemAt(1).widget().setVisible(is_network)
        self.video_layout.itemAt(0).widget().setVisible(is_video)
        self.video_layout.itemAt(1).widget().setVisible(is_video)
        self.video_layout.itemAt(2).widget().setVisible(is_video)

    def browse_video_file(self) -> None:
        """Browse for video file."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Video File", "", "Video Files (*.mp4 *.avi *.mov *.mkv)"
        )
        if file_path:
            self.video_input.setText(file_path)

    def test_camera(self) -> None:
        """Test selected camera."""
        source_type = self.source_type_combo.currentText()

        if source_type == "Webcam":
            device_index = self.webcam_combo.currentData()
            success = self.controller.select_webcam(device_index)
        elif source_type == "Network Stream":
            url = self.network_input.text()
            if not url:
                QMessageBox.warning(self, "Error", "Please enter stream URL")
                return
            success = self.controller.select_network_camera(url)
        else:  # Video File
            file_path = self.video_input.text()
            if not file_path:
                QMessageBox.warning(self, "Error", "Please select a video file")
                return
            success = self.controller.select_video_file(file_path)

        if success:
            QMessageBox.information(self, "Success", "Camera test successful!")
        else:
            QMessageBox.critical(self, "Error", "Camera test failed")

    def get_selected_source(self) -> tuple:
        """Get selected camera source as tuple."""
        source_type = self.source_type_combo.currentText()

        if source_type == "Webcam":
            return ("webcam", self.webcam_combo.currentData())
        elif source_type == "Network Stream":
            return ("network", self.network_input.text())
        else:  # Video File
            return ("video", self.video_input.text())


class SettingsDialog(QDialog):
    """Settings dialog."""

    def __init__(self, controller: ApplicationController, parent=None):
        """
        Initialize settings dialog.

        Args:
            controller: ApplicationController
            parent: Parent widget
        """
        super().__init__(parent)
        self.controller = controller
        self.settings = get_settings()
        self.setWindowTitle("Settings")
        self.setGeometry(100, 100, 500, 600)

        layout = QVBoxLayout()

        # Detection Settings
        layout.addWidget(QLabel("Detection Settings"))
        layout.addWidget(QLabel("EAR Threshold:"))
        self.ear_threshold = QDoubleSpinBox()
        self.ear_threshold.setRange(0.0, 1.0)
        self.ear_threshold.setSingleStep(0.05)
        self.ear_threshold.setValue(
            self.settings.get("detection", "ear_threshold", 0.25)
        )
        layout.addWidget(self.ear_threshold)

        layout.addWidget(QLabel("PERCLOS Threshold (%):"))
        self.perclos_threshold = QDoubleSpinBox()
        self.perclos_threshold.setRange(0.0, 100.0)
        self.perclos_threshold.setSingleStep(1.0)
        self.perclos_threshold.setValue(
            self.settings.get("detection", "perclos_threshold", 20.0)
        )
        layout.addWidget(self.perclos_threshold)

        layout.addWidget(QLabel("MAR Threshold:"))
        self.mar_threshold = QDoubleSpinBox()
        self.mar_threshold.setRange(0.0, 2.0)
        self.mar_threshold.setSingleStep(0.05)
        self.mar_threshold.setValue(self.settings.get("detection", "mar_threshold", 0.60))
        layout.addWidget(self.mar_threshold)

        # Scoring Settings
        layout.addWidget(QLabel("\nScoring Settings"))
        layout.addWidget(QLabel("Warning Score (0-100):"))
        self.warning_score = QSpinBox()
        self.warning_score.setRange(0, 100)
        self.warning_score.setValue(self.settings.get("scoring", "warning_score", 31))
        layout.addWidget(self.warning_score)

        layout.addWidget(QLabel("Danger Score (0-100):"))
        self.danger_score = QSpinBox()
        self.danger_score.setRange(0, 100)
        self.danger_score.setValue(self.settings.get("scoring", "danger_score", 61))
        layout.addWidget(self.danger_score)

        # Alert Settings
        layout.addWidget(QLabel("\nAlert Settings"))
        self.enable_sound = QCheckBox("Enable Sound Alert")
        self.enable_sound.setChecked(self.settings.get("alert", "enable_sound", True))
        layout.addWidget(self.enable_sound)

        self.enable_voice = QCheckBox("Enable Voice Alert")
        self.enable_voice.setChecked(self.settings.get("alert", "enable_voice", True))
        layout.addWidget(self.enable_voice)

        layout.addWidget(QLabel("Alert Cooldown (seconds):"))
        self.alert_cooldown = QSpinBox()
        self.alert_cooldown.setRange(1, 60)
        self.alert_cooldown.setValue(self.settings.get("alert", "alert_cooldown", 5))
        layout.addWidget(self.alert_cooldown)

        layout.addStretch()

        # OK/Cancel buttons
        button_layout = QHBoxLayout()
        ok_btn = QPushButton("Save")
        ok_btn.clicked.connect(self.save_settings)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        reset_btn = QPushButton("Reset to Defaults")
        reset_btn.clicked.connect(self.reset_defaults)
        button_layout.addWidget(ok_btn)
        button_layout.addWidget(cancel_btn)
        button_layout.addWidget(reset_btn)
        layout.addLayout(button_layout)

        self.setLayout(layout)

    def save_settings(self) -> None:
        """Save settings."""
        self.controller.set_ear_threshold(self.ear_threshold.value())
        self.controller.set_perclos_threshold(self.perclos_threshold.value())
        self.controller.set_mar_threshold(self.mar_threshold.value())
        self.controller.set_warning_score(self.warning_score.value())
        self.controller.set_danger_score(self.danger_score.value())

        self.settings.set("alert", "enable_sound", self.enable_sound.isChecked())
        self.settings.set("alert", "enable_voice", self.enable_voice.isChecked())
        self.settings.set("alert", "alert_cooldown", self.alert_cooldown.value())
        self.settings.save()

        QMessageBox.information(self, "Success", "Settings saved!")
        self.accept()

    def reset_defaults(self) -> None:
        """Reset to defaults."""
        if QMessageBox.question(
            self,
            "Confirm",
            "Reset all settings to defaults?",
            QMessageBox.Yes | QMessageBox.No,
        ) == QMessageBox.Yes:
            self.settings.reset_to_defaults()
            self.accept()


class MainWindow(QMainWindow):
    """
    Main application window.

    Drowsiness Detection System - Desktop Application
    """

    def __init__(self):
        """Initialize main window."""
        super().__init__()
        self.setWindowTitle("Driver Drowsiness Detection System")
        self.setGeometry(100, 100, 1400, 900)

        # Controller and worker
        self.controller = ApplicationController()
        self.worker: Optional[CameraWorker] = None

        # Create UI
        self._create_ui()

        # Connect slots
        self._connect_signals()

        # Settings
        self.settings = get_settings()

        print("[INFO] Main window initialized")

    def _create_ui(self) -> None:
        """Create user interface."""
        # Main widget
        main_widget = QWidget()
        main_layout = QHBoxLayout()

        # Left side - Camera preview
        left_layout = QVBoxLayout()
        self.camera_preview = CameraPreviewLabel()
        left_layout.addWidget(self.camera_preview)

        # Camera info
        camera_info_layout = QHBoxLayout()
        self.camera_name_label = QLabel("Camera: No camera")
        self.camera_name_label.setFont(QFont("Arial", 10))
        camera_info_layout.addWidget(self.camera_name_label)
        camera_info_layout.addStretch()
        left_layout.addLayout(camera_info_layout)

        # Right side - Status and controls
        right_layout = QVBoxLayout()

        # Status panel
        self.status_panel = StatusPanel()
        right_layout.addWidget(self.status_panel)

        # Control buttons
        button_layout = QVBoxLayout()

        self.start_btn = QPushButton("START")
        self.start_btn.setFont(QFont("Arial", 14, QFont.Bold))
        self.start_btn.setStyleSheet("background-color: #00AA00; color: white; padding: 10px;")
        self.start_btn.clicked.connect(self.on_start)
        button_layout.addWidget(self.start_btn)

        self.stop_btn = QPushButton("STOP")
        self.stop_btn.setFont(QFont("Arial", 14, QFont.Bold))
        self.stop_btn.setStyleSheet("background-color: #FF0000; color: white; padding: 10px;")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.on_stop)
        button_layout.addWidget(self.stop_btn)

        camera_btn = QPushButton("CAMERA")
        camera_btn.clicked.connect(self.on_camera)
        button_layout.addWidget(camera_btn)

        settings_btn = QPushButton("SETTINGS")
        settings_btn.clicked.connect(self.on_settings)
        button_layout.addWidget(settings_btn)

        history_btn = QPushButton("HISTORY")
        history_btn.clicked.connect(self.on_history)
        button_layout.addWidget(history_btn)

        about_btn = QPushButton("ABOUT")
        about_btn.clicked.connect(self.on_about)
        button_layout.addWidget(about_btn)

        exit_btn = QPushButton("EXIT")
        exit_btn.clicked.connect(self.on_exit)
        button_layout.addWidget(exit_btn)

        right_layout.addLayout(button_layout)

        # Combine left and right
        main_layout.addLayout(left_layout, 2)
        main_layout.addLayout(right_layout, 1)

        main_widget.setLayout(main_layout)
        self.setCentralWidget(main_widget)

    def _connect_signals(self) -> None:
        """Connect Qt signals."""
        pass

    @pyqtSlot()
    def on_start(self) -> None:
        """Start drowsiness detection."""
        if not self.controller.camera_manager.is_opened():
            QMessageBox.warning(self, "Error", "No camera selected. Please go to CAMERA settings.")
            return

        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)

        # Create and start worker thread
        self.worker = CameraWorker(self.controller)
        self.worker.result_ready.connect(self.on_result_ready)
        self.worker.error_occurred.connect(self.on_worker_error)
        self.worker.fps_updated.connect(self.on_fps_updated)
        self.worker.start()

    @pyqtSlot()
    def on_stop(self) -> None:
        """Stop drowsiness detection."""
        self.stop_btn.setEnabled(False)
        self.start_btn.setEnabled(True)

        if self.worker:
            self.worker.stop()
            self.worker = None

        self.camera_preview.setText("Stopped")

    @pyqtSlot(DrowsinessResult)
    def on_result_ready(self, result: DrowsinessResult) -> None:
        """Handle processing result from worker."""
        # Update status panel
        self.status_panel.update_result(result)

    @pyqtSlot(float)
    def on_fps_updated(self, fps: float) -> None:
        """Handle FPS update from worker."""
        self.status_panel.update_fps(fps)

    @pyqtSlot(str)
    def on_worker_error(self, error_msg: str) -> None:
        """Handle worker error."""
        QMessageBox.critical(self, "Error", f"Camera error: {error_msg}")
        self.on_stop()

    @pyqtSlot()
    def on_camera(self) -> None:
        """Open camera selection dialog."""
        dialog = CameraSelectionDialog(self.controller, self)
        if dialog.exec_() == QDialog.Accepted:
            camera_name = self.controller.get_current_camera_name()
            self.camera_name_label.setText(f"Camera: {camera_name}")

    @pyqtSlot()
    def on_settings(self) -> None:
        """Open settings dialog."""
        dialog = SettingsDialog(self.controller, self)
        dialog.exec_()

    @pyqtSlot()
    def on_history(self) -> None:
        """Open history dialog (placeholder)."""
        QMessageBox.information(self, "History", "History feature coming soon...")

    @pyqtSlot()
    def on_about(self) -> None:
        """Show about dialog."""
        about_text = """
Driver Drowsiness Detection System

A computer vision project for detecting
driver drowsiness in real-time.

Technology:
- Python 3.13
- PyQt5
- OpenCV
- face-recognition
- dlib

Note: This is an academic research project
and not a certified safety device.
        """
        QMessageBox.information(self, "About", about_text)

    @pyqtSlot()
    def on_exit(self) -> None:
        """Exit application."""
        self.close()

    def closeEvent(self, event) -> None:
        """Handle window close event."""
        if self.worker:
            self.worker.stop()
        self.controller.close()
        event.accept()
