"""Database manager for storing detection logs."""

from __future__ import annotations

import os
import sqlite3
from typing import Optional


class DatabaseManager:
    """Simple SQLite wrapper for saving drowsiness records."""

    def __init__(self, db_path: str = "data/drowsiness.db"):
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        self.db_path = db_path
        self._initialize()

    def _initialize(self) -> None:
        """Create the database tables if they do not exist."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS drowsiness_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    status TEXT NOT NULL,
                    ear REAL,
                    mar REAL,
                    blink INTEGER
                )
                """
            )
            conn.commit()

    def add_log(self, status: str, ear: float = 0.0, mar: float = 0.0, blink: int = 0) -> None:
        """Insert a new drowsiness record."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO drowsiness_logs (status, ear, mar, blink) VALUES (?, ?, ?, ?)",
                (status, ear, mar, blink),
            )
            conn.commit()

    def get_logs(self):
        """Fetch recent logs."""
        with sqlite3.connect(self.db_path) as conn:
            return conn.execute(
                "SELECT id, timestamp, status, ear, mar, blink FROM drowsiness_logs ORDER BY id DESC"
            ).fetchall()
