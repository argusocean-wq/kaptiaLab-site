"""Regression tests: GUI-spawned subprocesses must not flash a console.

The installer (PyInstaller ``--windowed``) and desktop app (``pythonw.exe``)
have no console, so any console child process started without
``CREATE_NO_WINDOW`` pops up a terminal window that immediately disappears.
Every ``subprocess`` call under ``app/`` must pass ``**no_window_kwargs()``
(or an explicit ``creationflags=``); see ``app/scripts/no_window.py``.
"""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

from scripts import no_window
from scripts.no_window import no_window_kwargs

APP_ROOT = Path(__file__).resolve().parents[1]
SPAWN_ATTRS = {"run", "Popen", "call", "check_call", "check_output",
               "getoutput", "getstatusoutput"}
# Test code runs under a console/CI parent, so it cannot flash a window
# for end users and is exempt from the helper requirement.
EXEMPT_DIRS = {"tests"}
EXEMPT_FILES = {"cloud_worker/test_app.py"}


def _is_exempt(path: Path) -> bool:
    relative = path.relative_to(APP_ROOT)
    if relative.parts[0] in EXEMPT_DIRS or relative.as_posix() in EXEMPT_FILES:
        return True
    return relative.name.startswith("test_")


def _has_no_window(call: ast.Call) -> bool:
    for keyword in call.keywords:
        if keyword.arg == "creationflags":
            return True
        if keyword.arg is None and isinstance(keyword.value, ast.Call):
            func = keyword.value.func
            if isinstance(func, ast.Name) and func.id == "no_window_kwargs":
                return True
            if isinstance(func, ast.Attribute) and func.attr == "no_window_kwargs":
                return True
    return False


def test_every_subprocess_call_suppresses_console_window():
    offenders = []
    for path in sorted(APP_ROOT.rglob("*.py")):
        if _is_exempt(path):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            owner = node.func.value
            if not isinstance(owner, ast.Name):
                continue
            if owner.id == "subprocess" and node.func.attr in SPAWN_ATTRS:
                if not _has_no_window(node):
                    offenders.append(
                        f"{path.relative_to(APP_ROOT)}:{node.lineno} "
                        f"subprocess.{node.func.attr} without **no_window_kwargs()"
                    )
            elif owner.id == "os" and node.func.attr in {"system", "popen"}:
                offenders.append(
                    f"{path.relative_to(APP_ROOT)}:{node.lineno} "
                    f"os.{node.func.attr} cannot suppress its console window"
                )
    assert not offenders, "Console-flashing subprocess calls:\n" + "\n".join(offenders)


def test_no_window_kwargs_on_windows(monkeypatch):
    monkeypatch.setattr(no_window.os, "name", "nt")
    assert no_window_kwargs() == {
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)
    }


def test_no_window_kwargs_off_windows(monkeypatch):
    monkeypatch.setattr(no_window.os, "name", "posix")
    assert no_window_kwargs() == {}
