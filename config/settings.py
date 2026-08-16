"""
Configuration Settings for Drowsiness Detection System

All thresholds, parameters, and settings are defined here.
GUI Settings dialog reads/writes from this file.
"""

from __future__ import annotations
import json
import os
from pathlib import Path
from typing import Any, Dict


class Settings:
    """
    Settings management for drowsiness detection system.
    
    Persists to JSON file so changes survive application restart.
    """

    # Default configuration
    DEFAULTS = {
        # Detection Settings
        "detection": {
            "ear_threshold": 0.25,
            "eye_closed_duration_threshold": 1.5,  # seconds
            "perclos_threshold": 20.0,  # percent
            "mar_threshold": 0.60,
            "show_landmarks": False,
            "show_face_box": True,
        },
        # Drowsiness Scoring
        "scoring": {
            "warning_score": 31,  # 0-100
            "danger_score": 61,   # 0-100
            "eye_closure_weight": 40,
            "perclos_weight": 30,
            "yawning_weight": 15,
            "head_pose_weight": 15,
        },
        # Alert Settings
        "alert": {
            "enable_sound": True,
            "enable_voice": True,
            "alert_cooldown": 5,  # seconds
            "alert_volume": 80,  # 0-100
            "voice_language": "en",
        },
        # Display Settings
        "display": {
            "show_metrics": True,
            "show_fps": True,
            "mirror_camera": False,
            "resolution": "640x480",
        },
        # Camera Settings
        "camera": {
            "source_type": "webcam",  # webcam, network, video_file
            "camera_device": 0,  # device index for webcam
            "camera_url": "",  # URL for network stream
            "video_file": "",  # path for video file
        },
    }

    def __init__(self, config_file: str = "config/settings.json"):
        """
        Initialize settings.

        Args:
            config_file: Path to settings JSON file
        """
        self.config_file = Path(config_file)
        self.data: Dict[str, Any] = {}
        self.load()

    def load(self) -> None:
        """Load settings from file, or use defaults if file doesn't exist."""
        if self.config_file.exists():
            try:
                with open(self.config_file, "r") as f:
                    self.data = json.load(f)
                print(f"[INFO] Settings loaded from {self.config_file}")
            except Exception as e:
                print(f"[WARNING] Failed to load settings: {e}. Using defaults.")
                self.data = self.DEFAULTS.copy()
        else:
            self.data = self.DEFAULTS.copy()
            self.save()
            print(f"[INFO] Created default settings file: {self.config_file}")

    def save(self) -> None:
        """Save settings to file."""
        try:
            os.makedirs(self.config_file.parent, exist_ok=True)
            with open(self.config_file, "w") as f:
                json.dump(self.data, f, indent=2)
            print(f"[INFO] Settings saved to {self.config_file}")
        except Exception as e:
            print(f"[ERROR] Failed to save settings: {e}")

    def get(self, section: str, key: str, default: Any = None) -> Any:
        """
        Get a setting value.

        Args:
            section: Section name (e.g., "detection", "alert")
            key: Setting key
            default: Default value if not found

        Returns:
            Setting value or default
        """
        if section in self.data and key in self.data[section]:
            return self.data[section][key]
        return default

    def set(self, section: str, key: str, value: Any) -> None:
        """
        Set a setting value.

        Args:
            section: Section name
            key: Setting key
            value: New value
        """
        if section not in self.data:
            self.data[section] = {}
        self.data[section][key] = value

    def get_section(self, section: str) -> Dict[str, Any]:
        """
        Get entire section.

        Args:
            section: Section name

        Returns:
            Dictionary of settings in section
        """
        return self.data.get(section, {})

    def set_section(self, section: str, values: Dict[str, Any]) -> None:
        """
        Set entire section.

        Args:
            section: Section name
            values: Dictionary of settings
        """
        self.data[section] = values

    def reset_to_defaults(self) -> None:
        """Reset all settings to defaults."""
        self.data = self.DEFAULTS.copy()
        self.save()
        print("[INFO] Settings reset to defaults")

    def __repr__(self) -> str:
        """String representation."""
        return f"Settings(file={self.config_file}, sections={list(self.data.keys())})"


# Global settings instance
_settings_instance: Settings = None


def get_settings() -> Settings:
    """
    Get or create global settings instance.

    Returns:
        Settings instance
    """
    global _settings_instance
    if _settings_instance is None:
        _settings_instance = Settings()
    return _settings_instance
