"""Suppress console windows for child processes of the GUI app.

The installer and desktop app run without a console (PyInstaller
``--windowed`` / ``pythonw.exe``). On Windows, spawning a console program
(python.exe, powershell.exe, schtasks.exe, pip, ...) from such a parent
allocates a new console window that flashes on screen unless the child is
created with ``CREATE_NO_WINDOW``. Every subprocess call in ``app/`` must
therefore pass ``**no_window_kwargs()``; ``app/tests/test_no_window.py``
enforces this. On non-Windows platforms this returns no arguments.
"""
from __future__ import annotations

import os
import subprocess


def no_window_kwargs() -> dict[str, int]:
    """Return subprocess kwargs that hide the child's console on Windows."""
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    return {}
