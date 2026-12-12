"""Regression tests for the native Local AI Agent Windows icon helper."""
from __future__ import annotations

import struct
from pathlib import Path

from installer.app_icon import ICO_SIZES, ensure_app_icon, ico_bytes, render_rgba
from scripts.kaptia_windows_icon import apply_windows_window_icon

APP_DIR = Path(__file__).resolve().parent.parent
ICON_ASSET = APP_DIR / "installer" / "assets" / "kaptialab.ico"


def test_missing_icon_is_ignored_safely():
    assert apply_windows_window_icon(object(), Path("__kaptia_missing_icon__.ico")) is False


def _ico_directory(data: bytes) -> list[tuple[int, int]]:
    reserved, kind, count = struct.unpack_from("<HHH", data)
    assert (reserved, kind) == (0, 1)
    sizes = []
    for i in range(count):
        width, height = data[6 + 16 * i], data[7 + 16 * i]
        sizes.append((width or 256, height or 256))
    return sizes


def test_generated_icon_is_multi_size():
    assert _ico_directory(ico_bytes()) == [(s, s) for s in ICO_SIZES]
    assert ICO_SIZES[0] == 16 and ICO_SIZES[-1] == 256


def test_generated_icon_matches_brand_mark():
    size = 512
    rgba = render_rgba(size)

    def pixel(x: int, y: int) -> tuple[int, int, int, int]:
        i = (y * size + x) * 4
        return tuple(rgba[i:i + 4])  # type: ignore[return-value]

    assert pixel(2, 2)[3] == 0  # transparent outside the rounded square
    assert pixel(100, 100) == (0, 0, 0, 255)  # black field
    assert pixel(208, 200) == (255, 255, 255, 255)  # white L stem
    assert pixel(300, 352) == (255, 255, 255, 255)  # white L foot
    assert pixel(352, 176) == (255, 255, 255, 255)  # white dot


def test_repo_icon_asset_is_regenerated_from_code():
    # The installer workflow runs this test module before creating the
    # application archive and invoking PyInstaller --icon, so regenerating
    # the asset here is what embeds the current brand mark in Setup.exe and
    # the installed app, without committing a binary icon.
    ensure_app_icon(ICON_ASSET)
    assert ICON_ASSET.read_bytes() == ico_bytes()
    assert _ico_directory(ICON_ASSET.read_bytes()) == [(s, s) for s in ICO_SIZES]
