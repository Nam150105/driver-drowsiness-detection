"""
Entry Point for Drowsiness Detection Application

Launches the PyQt5-based desktop GUI.
"""

import sys
from PyQt5.QtWidgets import QApplication
from gui.main_window import MainWindow


def main() -> None:
    """
    Main entry point.

    Launches the Qt application and main window.
    """
    print("[INFO] Drowsiness Detection System starting...")

    # Create Qt application
    app = QApplication(sys.argv)

    # Create and show main window
    window = MainWindow()
    window.show()

    # Run application
    print("[INFO] Application running...")
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
