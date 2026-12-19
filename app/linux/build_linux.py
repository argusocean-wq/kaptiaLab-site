#!/usr/bin/env python3
"""Build the Linux distribution locally.

Always produces LocalAI-Agent-linux-x86_64.tar.gz (app bundle +
install.sh + .desktop entry). If appimagetool is on PATH it also
produces an AppImage from the same AppDir; without the tool it says
so instead of pretending an AppImage was built. The bundle uses the
system Python 3.10+ and installs numpy/pywebview into a venv on
first install; GTK/WebKitGTK come from the distribution packages.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "app"
NAME = "LocalAI-Agent-linux-x86_64"

INSTALL_SH = """#!/bin/sh
set -eu
DIR="$(cd "$(dirname "$0")" && pwd)"
python3 -m venv "$DIR/.venv"
"$DIR/.venv/bin/pip" install --upgrade pip
"$DIR/.venv/bin/pip" install "numpy>=1.26,<3" "pywebview>=5.3,<7"
mkdir -p "$HOME/.local/share/applications"
sed "s|__DIR__|$DIR|g" "$DIR/local-ai-agent.desktop" \\
  > "$HOME/.local/share/applications/local-ai-agent.desktop"
echo "Installed. Launch: $DIR/local-ai-agent"
echo "GUI needs GTK/WebKitGTK, e.g. Debian/Ubuntu:"
echo "  sudo apt install python3-gi gir1.2-gtk-3.0 gir1.2-webkit2-4.1"
"""

LAUNCHER_SH = """#!/bin/sh
DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -x "$DIR/.venv/bin/python" ]; then PY="$DIR/.venv/bin/python"; else PY=python3; fi
exec "$PY" "$DIR/app/linux/laa_linux.py" "$@"
"""

DESKTOP = """[Desktop Entry]
Type=Application
Name=Local AI Agent
Exec=__DIR__/local-ai-agent
Icon=__DIR__/local-ai-agent.svg
Categories=Utility;Development;
Terminal=false
"""


def stage(dest: Path) -> Path:
    bundle = dest / NAME
    if bundle.exists():
        shutil.rmtree(bundle)
    bundle.mkdir(parents=True)
    shutil.copytree(
        APP, bundle / "app",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "tests"))
    for name, text in (("install.sh", INSTALL_SH),
                       ("local-ai-agent", LAUNCHER_SH),
                       ("local-ai-agent.desktop", DESKTOP)):
        path = bundle / name
        path.write_text(text, encoding="utf-8")
        path.chmod(0o755)
    icon = ROOT / "assets" / "favicon.svg"
    if icon.exists():
        shutil.copy(icon, bundle / "local-ai-agent.svg")
    shutil.copy(ROOT / "EULA.md", bundle / "EULA.md")
    return bundle


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "dist-linux"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bundle = stage(out)
    tar_path = out / f"{NAME}.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(bundle, arcname=NAME)
    digest = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    (out / f"{NAME}.tar.gz.sha256").write_text(
        f"{digest}  {tar_path.name}\n", encoding="utf-8")
    print(f"tarball: {tar_path} ({tar_path.stat().st_size} bytes)")
    print(f"sha256:  {digest}")
    tool = shutil.which("appimagetool")
    if tool:
        appdir = out / "LocalAI-Agent.AppDir"
        if appdir.exists():
            shutil.rmtree(appdir)
        shutil.copytree(bundle, appdir)
        (appdir / "AppRun").write_text(LAUNCHER_SH, encoding="utf-8")
        (appdir / "AppRun").chmod(0o755)
        image = out / f"{NAME}.AppImage"
        subprocess.run([tool, str(appdir), str(image)], check=True)
        print(f"appimage: {image} ({image.stat().st_size} bytes)")
    else:
        print("appimagetool not found: AppImage NOT built "
              "(tar.gz only). Install appimagetool and rerun.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
