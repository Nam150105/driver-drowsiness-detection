"""Drowsiness detection logic."""

from __future__ import annotations


class DrowsinessAnalyzer:
    """Combine EAR, MAR and PERCLOS to detect drowsiness."""

    def __init__(self, ear_threshold: float = 0.25, mar_threshold: float = 0.5):
        self.ear_threshold = ear_threshold
        self.mar_threshold = mar_threshold

    def analyze(self, ear: float, mar: float, is_blink: bool = False) -> dict:
        """Return the current drowsiness status."""
        if ear < self.ear_threshold or is_blink:
            status = "warning"
        elif mar > self.mar_threshold:
            status = "warning"
        else:
            status = "normal"

        return {
            "ear": ear,
            "mar": mar,
            "blink": is_blink,
            "status": status,
        }
