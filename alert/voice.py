"""Voice alert module."""

from __future__ import annotations


class VoiceAlert:
    """Placeholder for voice-based alert output."""

    def speak(self, message: str = "You are getting sleepy. Please rest.") -> None:
        """Emit a voice alert."""
        print(f"[VOICE ALERT] {message}")
