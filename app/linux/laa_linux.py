#!/usr/bin/env python3
"""Local AI Agent Linux launcher.

GUI path: pywebview on GTK/WebKitGTK (preferred) or Qt (fallback).
The Linux window keeps native window-manager decorations so resize,
shadow, rounded corners and snapping stay with the desktop environment;
the Windows frameless titlebar is a Windows-only behaviour.

Data lives under $XDG_DATA_HOME/Kaptia (default ~/.local/share/Kaptia).
Existing modules resolve their root from LOCALAPPDATA, so the launcher
points that variable at the XDG data directory before importing them.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

GTK_PACKAGES = (
    "python3-gi gir1.2-gtk-3.0 gir1.2-webkit2-4.1 "
    "(Debian/Ubuntu; package names vary by distribution)"
)


def data_home() -> Path:
    xdg = os.environ.get("XDG_DATA_HOME", "").strip()
    return Path(xdg) if xdg else Path.home() / ".local" / "share"


def prepare_environment() -> Path:
    root = data_home()
    (root / "Kaptia").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("LOCALAPPDATA", str(root))
    # Native decorations on Linux; kaptia_webview honours these.
    os.environ.setdefault("LAA_FRAMELESS", "0")
    return root / "Kaptia"


def gui_backend() -> str | None:
    """Return the pywebview GUI backend available here, or None."""
    if importlib.util.find_spec("webview") is None:
        return None
    if importlib.util.find_spec("gi") is not None:
        return "gtk"
    for module in ("PyQt6", "PyQt5", "PySide6", "PySide2"):
        if importlib.util.find_spec(module) is not None:
            return "qt"
    return None


def check() -> dict:
    """Headless smoke check: core modules, data dir, local server."""
    root = prepare_environment()
    result: dict = {
        "platform": sys.platform,
        "python": sys.version.split()[0],
        "data_dir": str(root),
        "gui_backend": gui_backend(),
        "gui_hint": None if gui_backend() else
            f"Install pywebview plus GTK/WebKitGTK: {GTK_PACKAGES}",
    }
    import numpy  # noqa: F401  (engine dependency)
    from scripts import conversations, laa_engine, local_server  # noqa

    result["core_modules"] = "ok"
    result["conversations"] = len(
        conversations.list_conversations().get("conversations", []))

    class _Backend:
        def list_models(self):
            return []

        def generate(self, messages, params, on_token=None):
            return {"text": "", "tokens": 0}

    import socket
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        free_port = probe.getsockname()[1]
    server = local_server.LocalApiServer(_Backend(), {"port": free_port})
    try:
        status = server.start()
        import urllib.request
        with urllib.request.urlopen(
                status["base_url"] + "/models", timeout=5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        result["local_server"] = {
            "base_url": status["base_url"],
            "models_status": resp.status,
            "models": payload.get("data", []),
        }
    finally:
        server.stop()
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="local-ai-agent")
    parser.add_argument("--check", action="store_true",
                        help="headless smoke check, print JSON, exit")
    args = parser.parse_args(argv)
    if sys.platform != "linux":
        print("This launcher is for Linux; use Kaptia-Setup.exe on Windows.",
              file=sys.stderr)
        return 2
    if args.check:
        print(json.dumps(check(), ensure_ascii=False, indent=2))
        return 0
    backend = gui_backend()
    if backend is None:
        print("Local AI Agent 需要 pywebview 與 GTK/WebKitGTK（或 Qt）。\n"
              f"Debian/Ubuntu：sudo apt install {GTK_PACKAGES}\n"
              "然後：pip install pywebview numpy\n"
              "核心功能可用 --check 先驗證。", file=sys.stderr)
        return 1
    prepare_environment()
    os.environ.setdefault("LAA_GUI", backend)
    from scripts.kaptia_webview import main as desktop_main
    desktop_main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
