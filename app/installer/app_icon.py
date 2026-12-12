"""Generate the Local AI Agent app icon from code (stdlib only).

The brand mark is simple geometry -- a black rounded square, a white "L",
and a white dot (see ``assets/favicon.svg`` / ``installer/assets/kaptialab.svg``).
Binary icon files cannot be updated through every contribution path, so the
icon is rendered programmatically instead of relying on a committed binary:

- CI runs the icon tests before packaging, which regenerates
  ``installer/assets/kaptialab.ico`` so the PyInstaller ``--icon`` and the
  embedded application archive both carry the current mark.
- The installer regenerates the installed ``.ico`` before creating shortcuts.
- The desktop app regenerates it before applying the window/taskbar icon,
  so existing installs pick up the new mark after updating.

No third-party imaging library is required; PNG encoding uses ``zlib`` and
ICO entries use classic BMP/DIB data (PNG for the 256px entry, per spec).
"""
from __future__ import annotations

import struct
import zlib
from pathlib import Path

# Design space matches the SVG sources (viewBox 0 0 512 512).
_CANVAS = 512.0
_CORNER_RADIUS = 112.0
# White "L": vertical bar x 176..240, y 128..384; foot x 176..336, y 320..384.
_L_VERTICAL = (176.0, 128.0, 240.0, 384.0)
_L_FOOT = (176.0, 320.0, 336.0, 384.0)
_DOT = (352.0, 176.0, 32.0)  # cx, cy, r

ICO_SIZES = (16, 24, 32, 48, 64, 128, 256)
_SUPERSAMPLE = 4


def _inside_rounded_square(x: float, y: float) -> bool:
    r = _CORNER_RADIUS
    cx = min(max(x, r), _CANVAS - r)
    cy = min(max(y, r), _CANVAS - r)
    return (x - cx) ** 2 + (y - cy) ** 2 <= r * r


def _is_white(x: float, y: float) -> bool:
    for x0, y0, x1, y1 in (_L_VERTICAL, _L_FOOT):
        if x0 <= x < x1 and y0 <= y < y1:
            return True
    cx, cy, r = _DOT
    return (x - cx) ** 2 + (y - cy) ** 2 <= r * r


def render_rgba(size: int) -> bytes:
    """Render the mark as ``size`` x ``size`` RGBA bytes (top row first)."""
    if size <= 0:
        raise ValueError("icon size must be positive")
    ss = _SUPERSAMPLE
    scale = _CANVAS / size
    out = bytearray(size * size * 4)
    for py in range(size):
        for px in range(size):
            white = black = 0
            for sy in range(ss):
                y = (py + (sy + 0.5) / ss) * scale
                for sx in range(ss):
                    x = (px + (sx + 0.5) / ss) * scale
                    if not _inside_rounded_square(x, y):
                        continue
                    if _is_white(x, y):
                        white += 1
                    else:
                        black += 1
            total = ss * ss
            covered = white + black
            i = (py * size + px) * 4
            if covered:
                # White marks over black field; alpha from coverage.
                value = round(255 * white / covered)
                out[i] = out[i + 1] = out[i + 2] = value
                out[i + 3] = round(255 * covered / total)
    return bytes(out)


def png_bytes(size: int) -> bytes:
    """Encode the mark at ``size`` as a PNG."""
    rgba = render_rgba(size)
    stride = size * 4
    raw = b"".join(b"\x00" + rgba[row * stride:(row + 1) * stride] for row in range(size))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)  # 8-bit RGBA
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


def _bmp_entry(size: int) -> bytes:
    """ICO image data for one size: BITMAPINFOHEADER + BGRA + AND mask."""
    rgba = render_rgba(size)
    header = struct.pack(
        "<IiiHHIIiiII", 40, size, size * 2, 1, 32, 0, 0, 0, 0, 0, 0
    )
    pixels = bytearray()
    for row in range(size - 1, -1, -1):  # DIB rows are bottom-up
        base = row * size * 4
        for col in range(size):
            i = base + col * 4
            pixels += bytes((rgba[i + 2], rgba[i + 1], rgba[i], rgba[i + 3]))
    mask_row = ((size + 31) // 32) * 4  # 1bpp, padded to 32 bits
    mask = bytes(mask_row * size)  # alpha channel carries transparency
    return header + bytes(pixels) + mask


def ico_bytes(sizes: tuple[int, ...] = ICO_SIZES) -> bytes:
    """Build a multi-size .ico (BMP entries, PNG for 256px)."""
    entries = []
    for size in sizes:
        data = png_bytes(size) if size >= 256 else _bmp_entry(size)
        entries.append((size, data))
    header = struct.pack("<HHH", 0, 1, len(entries))
    offset = len(header) + 16 * len(entries)
    directory = bytearray()
    body = bytearray()
    for size, data in entries:
        directory += struct.pack(
            "<BBBBHHII",
            0 if size >= 256 else size,  # 0 means 256 in the ICO directory
            0 if size >= 256 else size,
            0,
            0,
            1,
            32,
            len(data),
            offset,
        )
        body += data
        offset += len(data)
    return header + bytes(directory) + bytes(body)


def ensure_app_icon(path: str | Path) -> bool:
    """Write the generated .ico to ``path`` if it differs. Returns changed."""
    target = Path(path)
    data = ico_bytes()
    try:
        if target.is_file() and target.read_bytes() == data:
            return False
    except OSError:
        pass
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(target)
    return True


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Generate the Local AI Agent icon.")
    parser.add_argument(
        "ico",
        nargs="?",
        default=str(Path(__file__).resolve().parent / "assets" / "kaptialab.ico"),
        help="Output .ico path",
    )
    parser.add_argument("--png", help="Also write a PNG preview to this path")
    parser.add_argument("--png-size", type=int, default=256)
    args = parser.parse_args(argv)
    ensure_app_icon(args.ico)
    print(f"wrote {args.ico}")
    if args.png:
        Path(args.png).write_bytes(png_bytes(args.png_size))
        print(f"wrote {args.png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
