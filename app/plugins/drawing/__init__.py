"""Drawing plugin: local programmatic pictures, written straight to disk.

No external API and no image model: the picture is drawn with pure
Python (a small rasteriser + PNG encoder) from keywords in the
description — sky/sunset/night, sun/moon/stars, mountains, sea, house,
trees, flowers, rainbow, city. It is honest about that scope: simple
flat illustration, not AI-generated photo quality. The PNG is created
directly on the user's computer (``Documents/LAA`` by default) via
``direct_files`` and returned as a clickable file chip path.
"""
from __future__ import annotations

import math
import struct
import sys
import zlib
from pathlib import Path

WIDTH, HEIGHT = 1024, 768
CAPABILITY_NOTE = ("本機程式化繪圖（場景/圖形/色塊），不是 AI 生圖模型；"
                   "適合簡單插圖、背景與圖形，不會有照片級細節。")


def _direct_files():
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    import direct_files
    return direct_files


class Canvas:
    def __init__(self, width=WIDTH, height=HEIGHT):
        self.w, self.h = width, height
        self.px = bytearray(width * height * 3)

    def set(self, x, y, color):
        if 0 <= x < self.w and 0 <= y < self.h:
            i = (y * self.w + x) * 3
            self.px[i:i + 3] = bytes(color)

    def blend(self, x, y, color, alpha):
        if 0 <= x < self.w and 0 <= y < self.h:
            i = (y * self.w + x) * 3
            for k in range(3):
                self.px[i + k] = int(self.px[i + k] * (1 - alpha) + color[k] * alpha)

    def gradient(self, top, bottom, y0=0, y1=None):
        y1 = self.h if y1 is None else y1
        for y in range(max(0, y0), min(self.h, y1)):
            t = (y - y0) / max(1, y1 - y0 - 1)
            color = tuple(int(top[k] + (bottom[k] - top[k]) * t) for k in range(3))
            row = bytes(color) * self.w
            self.px[y * self.w * 3:(y + 1) * self.w * 3] = row

    def rect(self, x0, y0, x1, y1, color):
        for y in range(max(0, y0), min(self.h, y1)):
            start = (y * self.w + max(0, x0)) * 3
            end = (y * self.w + min(self.w, x1)) * 3
            if end > start:
                self.px[start:end] = bytes(color) * ((end - start) // 3)

    def circle(self, cx, cy, r, color, alpha=1.0):
        for y in range(max(0, cy - r), min(self.h, cy + r + 1)):
            dx = int(math.sqrt(max(0, r * r - (y - cy) ** 2)))
            for x in range(max(0, cx - dx), min(self.w, cx + dx + 1)):
                if alpha >= 1.0:
                    self.set(x, y, color)
                else:
                    self.blend(x, y, color, alpha)

    def triangle(self, x0, y0, x1, y1, x2, y2, color):
        min_y, max_y = max(0, min(y0, y1, y2)), min(self.h - 1, max(y0, y1, y2))
        for y in range(min_y, max_y + 1):
            xs = []
            for (ax, ay, bx, by) in ((x0, y0, x1, y1), (x1, y1, x2, y2), (x2, y2, x0, y0)):
                if ay != by and min(ay, by) <= y <= max(ay, by):
                    xs.append(int(ax + (bx - ax) * (y - ay) / (by - ay)))
            if len(xs) >= 2:
                self.rect(min(xs), y, max(xs) + 1, y + 1, color)

    def line(self, x0, y0, x1, y1, color, width=3):
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        for i in range(steps + 1):
            x = int(x0 + (x1 - x0) * i / steps)
            y = int(y0 + (y1 - y0) * i / steps)
            self.circle(x, y, width // 2, color)

    def ring(self, cx, cy, r, thickness, color):
        for y in range(max(0, cy - r), min(self.h, cy + r + 1)):
            for x in range(max(0, cx - r), min(self.w, cx + r + 1)):
                d = math.hypot(x - cx, y - cy)
                if r - thickness <= d <= r:
                    self.set(x, y, color)

    def to_png(self) -> bytes:
        raw = b"".join(b"\x00" + bytes(self.px[y * self.w * 3:(y + 1) * self.w * 3])
                       for y in range(self.h))

        def chunk(tag, data):
            return (struct.pack(">I", len(data)) + tag + data
                    + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

        ihdr = struct.pack(">IIBBBBB", self.w, self.h, 8, 2, 0, 0, 0)
        return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
                + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def _has(text, *words):
    return any(w in text for w in words)


def render(description: str) -> bytes:
    text = str(description or "").casefold()
    c = Canvas()
    night = _has(text, "夜", "night", "星空", "月亮", "moon")
    sunset = _has(text, "夕陽", "黃昏", "日落", "sunset", "晚霞")
    sea = _has(text, "海", "sea", "ocean", "湖", "lake", "沙灘", "beach")
    if night:
        c.gradient((16, 24, 64), (52, 64, 120), 0, 560)
    elif sunset:
        c.gradient((64, 72, 140), (250, 150, 80), 0, 560)
    else:
        c.gradient((110, 180, 235), (205, 235, 250), 0, 560)
    # Ground / water
    horizon = 560
    if sea:
        c.gradient((30, 110, 170), (90, 180, 220), horizon, HEIGHT)
        for i in range(26):  # sparkle strokes, deterministic
            x = (i * 173) % 960 + 30
            y = horizon + 18 + (i * 37) % 170
            c.line(x, y, x + 34, y, (220, 245, 255), 3)
    else:
        c.gradient((96, 170, 92), (60, 130, 66), horizon, HEIGHT)
    # Celestial body
    if night or _has(text, "月", "moon"):
        c.circle(820, 140, 58, (245, 240, 210))
        c.circle(795, 125, 50, (30, 40, 90) if night else (150, 200, 240))
    if not night:
        sun_y = 430 if sunset else 150
        c.circle(800, sun_y, 86, (255, 214, 90), 0.35)
        c.circle(800, sun_y, 58, (255, 205, 60))
    if night or _has(text, "星", "star"):
        for i in range(140):
            x, y = (i * 389) % WIDTH, (i * 197) % 480
            c.circle(x, y, 2 if i % 5 else 3, (255, 255, 240))
    if _has(text, "彩虹", "rainbow"):
        for i, color in enumerate([(235, 80, 80), (245, 160, 70), (250, 220, 90),
                                   (110, 200, 110), (90, 150, 230), (160, 110, 210)]):
            c.ring(512, 580, 430 - i * 26, 24, color)
    if _has(text, "山", "mountain", "雪山"):
        c.triangle(60, horizon, 330, 210, 600, horizon, (90, 110, 140))
        c.triangle(420, horizon, 700, 260, 980, horizon, (70, 95, 125))
        c.triangle(272, 286, 330, 210, 388, 286, (250, 252, 255))
        c.triangle(652, 326, 700, 260, 748, 326, (250, 252, 255))
    if _has(text, "城市", "city", "大樓", "building"):
        for i, (x, w, h) in enumerate([(60, 110, 300), (190, 90, 420), (300, 130, 340),
                                       (600, 100, 460), (720, 140, 320), (880, 100, 400)]):
            c.rect(x, horizon - h, x + w, horizon, (70 + i * 12, 84 + i * 10, 110 + i * 8))
            for wy in range(horizon - h + 24, horizon - 20, 44):
                for wx in range(x + 16, x + w - 16, 34):
                    lit = (wx * 7 + wy * 13) % 3
                    c.rect(wx, wy, wx + 16, wy + 22,
                           (255, 225, 140) if lit else (170, 200, 225))
    if _has(text, "房子", "house", "小屋", "home"):
        c.rect(380, 420, 640, horizon, (245, 230, 205))
        c.triangle(350, 425, 510, 300, 670, 425, (185, 80, 65))
        c.rect(480, 470, 545, horizon, (120, 82, 55))
        c.rect(405, 455, 455, 505, (170, 215, 240))
        c.rect(570, 455, 620, 505, (170, 215, 240))
        c.circle(532, 518, 5, (240, 210, 90))
    if _has(text, "樹", "tree", "森林", "forest") or not _has(
            text, "海", "sea", "城市", "city", "房子", "house"):
        for x, s in [(150, 1.0), (250, 0.75), (860, 0.9), (940, 0.7)]:
            top = int(horizon - 190 * s)
            c.rect(x - 9, horizon - int(90 * s), x + 9, horizon, (110, 78, 50))
            c.circle(x, top + int(40 * s), int(62 * s), (52, 140, 72))
            c.circle(x - int(44 * s), top + int(84 * s), int(44 * s), (66, 158, 82))
            c.circle(x + int(44 * s), top + int(84 * s), int(44 * s), (44, 128, 66))
    if _has(text, "花", "flower", "櫻", "sakura"):
        for i in range(46):
            x, y = (i * 211) % 980 + 20, horizon + 26 + (i * 53) % 160
            color = [(240, 120, 160), (250, 200, 90), (200, 140, 235),
                     (245, 245, 245)][i % 4]
            for dx, dy in [(0, -8), (8, 0), (0, 8), (-8, 0)]:
                c.circle(x + dx, y + dy, 7, color)
            c.circle(x, y, 5, (250, 220, 80))
    if _has(text, "貓", "cat"):
        cx, cy = 512, 600
        c.circle(cx, cy + 40, 78, (240, 170, 90))          # body
        c.circle(cx, cy - 55, 58, (245, 180, 100))         # head
        c.triangle(cx - 52, cy - 92, cx - 40, cy - 150, cx - 8, cy - 104, (245, 180, 100))
        c.triangle(cx + 52, cy - 92, cx + 40, cy - 150, cx + 8, cy - 104, (245, 180, 100))
        c.circle(cx - 22, cy - 62, 7, (40, 40, 40))
        c.circle(cx + 22, cy - 62, 7, (40, 40, 40))
        c.triangle(cx - 7, cy - 42, cx + 7, cy - 42, cx, cy - 32, (220, 110, 130))
        for s in (-1, 1):
            c.line(cx + s * 30, cy - 40, cx + s * 78, cy - 48, (90, 70, 50), 3)
            c.line(cx + s * 30, cy - 30, cx + s * 78, cy - 24, (90, 70, 50), 3)
        c.line(cx + 72, cy + 96, cx + 150, cy + 30, (240, 170, 90), 16)
    if _has(text, "愛心", "heart", "心形"):
        cx, cy = 512, 330
        c.circle(cx - 62, cy - 40, 68, (235, 80, 110))
        c.circle(cx + 62, cy - 40, 68, (235, 80, 110))
        c.triangle(cx - 126, cy - 6, cx + 126, cy - 6, cx, cy + 170, (235, 80, 110))
    if _has(text, "雲", "cloud") or not night:
        for x, y, s in [(210, 130, 1.0), (560, 90, 0.8), (880, 210, 0.7)]:
            if sunset:
                color = (250, 190, 160)
            elif night:
                color = (70, 84, 130)
            else:
                color = (252, 253, 255)
            c.circle(x, y, int(42 * s), color)
            c.circle(x + int(46 * s), y + int(8 * s), int(34 * s), color)
            c.circle(x - int(46 * s), y + int(10 * s), int(30 * s), color)
    return c.to_png()


def drawing_status() -> dict:
    return {"ok": True, "engine": "local-programmatic", "format": "png",
            "size": f"{WIDTH}x{HEIGHT}", "note": CAPABILITY_NOTE}


def draw_picture(description: str, filename: str = "", output_dir: str = "") -> dict:
    description = str(description or "").strip()
    if not description or len(description) > 2000:
        return {"ok": False, "error": "請描述要畫什麼（1–2000 字）"}
    name = str(filename or "").strip() or "drawing.png"
    if not name.lower().endswith(".png"):
        name = name.rsplit(".", 1)[0] + ".png" if "." in name else name + ".png"
    result = _direct_files().create_binary_file(name, render(description),
                                                output_dir or None)
    if result.get("ok"):
        result["note"] = CAPABILITY_NOTE
        result["description"] = description
    return result


TOOL_SCHEMAS = {
    "drawing_status": {},
    "draw_picture": {"description": str, "filename": str, "output_dir": str},
}
TOOL_DESCRIPTIONS = {
    "drawing_status": "繪圖插件狀態與能力範圍（本機程式化繪圖，非 AI 生圖）",
    "draw_picture": ("依描述畫一張 PNG 並直接建立在使用者電腦（預設 文件/LAA，"
                     "output_dir 可填使用者指定資料夾，留空用預設）；"
                     "完成後把回傳的完整路徑原樣寫進回覆讓使用者點擊開啟"),
}


def get_tools() -> dict:
    return {"drawing_status": drawing_status, "draw_picture": draw_picture}
