"""Control mode plugin: let the agent operate this computer, safely.

Control mode is OFF by default and has two independent gates:

1. The plugin itself ships disabled (``default_enabled: false``); the
   settings UI enables it when the user turns control mode on.
2. A control *session* must be explicitly activated from the UI with a
   confirmation.  Every tool refuses to run while no session is active.

Emergency stop: while a session is active a global low-level keyboard
hook watches for Esc; pressing it immediately ends the session, cancels
queued actions (generation counter) and reports the stop.  The UI stop
button does the same.

No administrator rights: the plugin runs at the process's normal
integrity level, never requests elevation and never bypasses UAC.
Activation is refused when the app itself is running elevated, and an
action stops the session when the foreground window belongs to an
elevated process (Windows would silently drop the input anyway).

Input is sent with the native Win32 ``SendInput`` API through ctypes;
no extra dependency is required.  Every action is appended to a local
JSONL log; typed text is recorded by length only, never by content.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

MIN_ACTION_INTERVAL_SECONDS = 0.05
MAX_TYPE_CHARS = 4000
VK_ESCAPE = 0x1B

_lock = threading.RLock()
_active = False
_generation = 0
_stop_reason = ""
_activated_at = 0.0
_last_action_at = 0.0
_esc_hook: "_EscHook | None" = None
_backend: Any = None  # injectable for tests; default is the Win32 backend


def _result(name: str, ok: bool, **payload: Any) -> dict[str, Any]:
    return {"tool": name, "ok": bool(ok), **payload}


def is_windows() -> bool:
    return sys.platform.startswith("win")


# --------------------------------------------------------------------------
# Elevation checks (never request elevation; only detect and refuse)
# --------------------------------------------------------------------------

def process_is_elevated() -> bool | None:
    """True/False when detectable, None off Windows or on API failure."""
    if not is_windows():
        return None
    try:
        import ctypes
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return None


def foreground_is_elevated() -> bool | None:
    """Whether the foreground window belongs to an elevated process.

    Returns None when it cannot be determined.  ``OpenProcess`` failing
    with access denied on a window we can see is treated as elevated:
    a normal-integrity process cannot inspect an elevated one.
    """
    if not is_windows():
        return None
    try:
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return None
        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if not pid.value or pid.value == os.getpid():
            return False
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = kernel32.OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
        if not handle:
            return True  # access denied: assume elevated, stop safely
        try:
            TOKEN_QUERY = 0x0008
            TokenElevation = 20
            token = wintypes.HANDLE()
            if not kernel32.OpenProcessToken(handle, TOKEN_QUERY,
                                             ctypes.byref(token)):
                return None
            try:
                elevation = wintypes.DWORD(0)
                returned = wintypes.DWORD(0)
                if not kernel32.GetTokenInformation(
                        token, TokenElevation, ctypes.byref(elevation),
                        ctypes.sizeof(elevation), ctypes.byref(returned)):
                    return None
                return bool(elevation.value)
            finally:
                kernel32.CloseHandle(token)
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        return None


# --------------------------------------------------------------------------
# Action log (typed text recorded by length only)
# --------------------------------------------------------------------------

def log_path() -> Path:
    override = os.environ.get("KAPTIA_CONTROL_LOG", "").strip()
    if override:
        return Path(override)
    root = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "Kaptia"
    return root / "control-log.jsonl"


def log_action(entry: dict[str, Any]) -> None:
    record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **entry}
    # Defence in depth: never persist typed content even if a caller
    # mistakenly passes it.
    record.pop("text", None)
    record.pop("content", None)
    try:
        path = log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


# --------------------------------------------------------------------------
# Esc emergency-stop hook (WH_KEYBOARD_LL + message loop thread)
# --------------------------------------------------------------------------

class _EscHook:
    """Global Esc watcher.  Windows only; a no-op elsewhere."""

    def __init__(self, on_escape: Callable[[], None]):
        self._on_escape = on_escape
        self._thread: threading.Thread | None = None
        self._thread_id = 0
        self._hook_handle = None
        self._proc_ref = None  # keep the ctypes callback alive

    def start(self) -> bool:
        if not is_windows():
            return False
        self._thread = threading.Thread(
            target=self._run, name="control-esc-hook", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        if self._thread_id:
            try:
                import ctypes
                WM_QUIT = 0x0012
                ctypes.windll.user32.PostThreadMessageW(
                    self._thread_id, WM_QUIT, 0, 0)
            except Exception:
                pass
        self._thread_id = 0

    def _run(self) -> None:
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        self._thread_id = kernel32.GetCurrentThreadId()
        WH_KEYBOARD_LL = 13
        WM_KEYDOWN = 0x0100
        WM_SYSKEYDOWN = 0x0104

        class KBDLLHOOKSTRUCT(ctypes.Structure):
            _fields_ = [("vkCode", wintypes.DWORD),
                        ("scanCode", wintypes.DWORD),
                        ("flags", wintypes.DWORD),
                        ("time", wintypes.DWORD),
                        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong))]

        proc_type = ctypes.WINFUNCTYPE(
            ctypes.c_longlong, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)

        def _proc(code, wparam, lparam):
            if code >= 0 and wparam in (WM_KEYDOWN, WM_SYSKEYDOWN):
                info = ctypes.cast(
                    lparam, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
                if info.vkCode == VK_ESCAPE:
                    # Stop on a side thread: the hook must return fast.
                    threading.Thread(target=self._on_escape,
                                     daemon=True).start()
            return user32.CallNextHookEx(None, code, wparam, lparam)

        self._proc_ref = proc_type(_proc)
        self._hook_handle = user32.SetWindowsHookExW(
            WH_KEYBOARD_LL, self._proc_ref,
            kernel32.GetModuleHandleW(None), 0)
        try:
            msg = wintypes.MSG()
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
        finally:
            if self._hook_handle:
                user32.UnhookWindowsHookEx(self._hook_handle)
                self._hook_handle = None


# --------------------------------------------------------------------------
# Win32 input backend (SendInput via ctypes; no extra dependency)
# --------------------------------------------------------------------------

_KEY_VK = {
    "esc": 0x1B, "escape": 0x1B, "enter": 0x0D, "return": 0x0D,
    "tab": 0x09, "space": 0x20, "backspace": 0x08, "delete": 0x2E,
    "del": 0x2E, "insert": 0x2D, "home": 0x24, "end": 0x23,
    "pageup": 0x21, "pagedown": 0x22, "up": 0x26, "down": 0x28,
    "left": 0x25, "right": 0x27, "ctrl": 0x11, "control": 0x11,
    "alt": 0x12, "shift": 0x10, "win": 0x5B, "meta": 0x5B,
    "capslock": 0x14,
}
_KEY_VK.update({f"f{i}": 0x6F + i for i in range(1, 13)})
_KEY_VK.update({chr(c): c - 32 for c in range(ord("a"), ord("z") + 1)})
_KEY_VK.update({str(d): 0x30 + d for d in range(10)})


def parse_keys(spec: str) -> list[int]:
    """Parse ``ctrl+shift+s`` into virtual-key codes, or raise ValueError."""
    parts = [p.strip().casefold() for p in str(spec or "").split("+")]
    parts = [p for p in parts if p]
    if not parts:
        raise ValueError("keys 不能是空的")
    codes = []
    for part in parts:
        if part not in _KEY_VK:
            raise ValueError(f"不支援的按鍵：{part}")
        codes.append(_KEY_VK[part])
    return codes


class _WindowsBackend:
    """Native input through user32 SendInput / SetCursorPos / BitBlt."""

    def screen_size(self) -> tuple[int, int]:
        import ctypes
        user32 = ctypes.windll.user32
        return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))

    def cursor_pos(self) -> tuple[int, int]:
        import ctypes
        from ctypes import wintypes
        point = wintypes.POINT()
        ctypes.windll.user32.GetCursorPos(ctypes.byref(point))
        return int(point.x), int(point.y)

    def _send(self, inputs: list) -> None:
        import ctypes
        array = (inputs[0].__class__ * len(inputs))(*inputs)
        sent = ctypes.windll.user32.SendInput(
            len(inputs), array, ctypes.sizeof(inputs[0]))
        if sent != len(inputs):
            raise OSError("SendInput 未能送出全部輸入（可能被 UAC 或管理員視窗阻擋）")

    def _input_structs(self):
        import ctypes
        from ctypes import wintypes

        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG),
                        ("mouseData", wintypes.DWORD),
                        ("dwFlags", wintypes.DWORD),
                        ("time", wintypes.DWORD),
                        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong))]

        class KEYBDINPUT(ctypes.Structure):
            _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD),
                        ("dwFlags", wintypes.DWORD),
                        ("time", wintypes.DWORD),
                        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong))]

        class HARDWAREINPUT(ctypes.Structure):
            _fields_ = [("uMsg", wintypes.DWORD),
                        ("wParamL", wintypes.WORD),
                        ("wParamH", wintypes.WORD)]

        class _Union(ctypes.Union):
            _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT),
                        ("hi", HARDWAREINPUT)]

        class INPUT(ctypes.Structure):
            _fields_ = [("type", wintypes.DWORD), ("union", _Union)]

        return INPUT, MOUSEINPUT, KEYBDINPUT

    def move(self, x: int, y: int) -> None:
        import ctypes
        if not ctypes.windll.user32.SetCursorPos(int(x), int(y)):
            raise OSError("SetCursorPos 失敗")

    def click(self, x: int, y: int, button: str, clicks: int) -> None:
        INPUT, MOUSEINPUT, _ = self._input_structs()
        flags = {"left": (0x0002, 0x0004), "right": (0x0008, 0x0010),
                 "middle": (0x0020, 0x0040)}[button]
        self.move(x, y)
        for _ in range(clicks):
            inputs = []
            for flag in flags:
                item = INPUT()
                item.type = 0  # INPUT_MOUSE
                item.union.mi = MOUSEINPUT(0, 0, 0, flag, 0, None)
                inputs.append(item)
            self._send(inputs)
            time.sleep(0.03)

    def scroll(self, x: int, y: int, delta: int) -> None:
        INPUT, MOUSEINPUT, _ = self._input_structs()
        self.move(x, y)
        item = INPUT()
        item.type = 0
        # mouseData is a signed wheel delta in multiples of 120.
        item.union.mi = MOUSEINPUT(0, 0, delta & 0xFFFFFFFF, 0x0800, 0, None)
        self._send([item])

    def type_text(self, text: str, should_continue: Callable[[], bool]) -> int:
        INPUT, _, KEYBDINPUT = self._input_structs()
        KEYEVENTF_KEYUP = 0x0002
        KEYEVENTF_UNICODE = 0x0004
        typed = 0
        for char in text:
            if typed % 16 == 0 and not should_continue():
                break
            units = char.encode("utf-16-le")
            for offset in range(0, len(units), 2):
                code = int.from_bytes(units[offset:offset + 2], "little")
                inputs = []
                for flag in (KEYEVENTF_UNICODE,
                             KEYEVENTF_UNICODE | KEYEVENTF_KEYUP):
                    item = INPUT()
                    item.type = 1  # INPUT_KEYBOARD
                    item.union.ki = KEYBDINPUT(0, code, flag, 0, None)
                    inputs.append(item)
                self._send(inputs)
            typed += 1
        return typed

    def press_keys(self, codes: list[int]) -> None:
        INPUT, _, KEYBDINPUT = self._input_structs()
        KEYEVENTF_KEYUP = 0x0002
        inputs = []
        for code in codes:
            item = INPUT()
            item.type = 1
            item.union.ki = KEYBDINPUT(code, 0, 0, 0, None)
            inputs.append(item)
        for code in reversed(codes):
            item = INPUT()
            item.type = 1
            item.union.ki = KEYBDINPUT(code, 0, KEYEVENTF_KEYUP, 0, None)
            inputs.append(item)
        self._send(inputs)

    def screenshot(self, path: Path) -> tuple[int, int]:
        """Capture the primary screen to a BMP file; return (width, height)."""
        import ctypes
        import struct
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32
        width, height = self.screen_size()
        screen_dc = user32.GetDC(None)
        mem_dc = gdi32.CreateCompatibleDC(screen_dc)
        bitmap = gdi32.CreateCompatibleBitmap(screen_dc, width, height)
        old = gdi32.SelectObject(mem_dc, bitmap)
        try:
            SRCCOPY = 0x00CC0020
            if not gdi32.BitBlt(mem_dc, 0, 0, width, height,
                                screen_dc, 0, 0, SRCCOPY):
                raise OSError("BitBlt 擷取畫面失敗")

            class BITMAPINFOHEADER(ctypes.Structure):
                _fields_ = [("biSize", wintypes.DWORD),
                            ("biWidth", wintypes.LONG),
                            ("biHeight", wintypes.LONG),
                            ("biPlanes", wintypes.WORD),
                            ("biBitCount", wintypes.WORD),
                            ("biCompression", wintypes.DWORD),
                            ("biSizeImage", wintypes.DWORD),
                            ("biXPelsPerMeter", wintypes.LONG),
                            ("biYPelsPerMeter", wintypes.LONG),
                            ("biClrUsed", wintypes.DWORD),
                            ("biClrImportant", wintypes.DWORD)]

            header = BITMAPINFOHEADER()
            header.biSize = ctypes.sizeof(BITMAPINFOHEADER)
            header.biWidth = width
            header.biHeight = -height  # top-down
            header.biPlanes = 1
            header.biBitCount = 32
            buffer = ctypes.create_string_buffer(width * height * 4)
            if not gdi32.GetDIBits(mem_dc, bitmap, 0, height, buffer,
                                   ctypes.byref(header), 0):
                raise OSError("GetDIBits 讀取畫面失敗")
            pixels = buffer.raw
        finally:
            gdi32.SelectObject(mem_dc, old)
            gdi32.DeleteObject(bitmap)
            gdi32.DeleteDC(mem_dc)
            user32.ReleaseDC(None, screen_dc)
        file_header = b"BM" + struct.pack(
            "<IHHI", 14 + 40 + len(pixels), 0, 0, 14 + 40)
        dib = struct.pack("<IiiHHIIiiII", 40, width, -height, 1, 32, 0,
                          len(pixels), 2835, 2835, 0, 0)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(file_header + dib + pixels)
        return width, height


def _get_backend() -> Any:
    global _backend
    if _backend is None:
        _backend = _WindowsBackend()
    return _backend


def _set_backend(backend: Any) -> None:
    """Test seam: inject a fake backend (None restores the Win32 one)."""
    global _backend
    _backend = backend


# --------------------------------------------------------------------------
# Session lifecycle
# --------------------------------------------------------------------------

def status() -> dict[str, Any]:
    with _lock:
        return {"ok": True, "active": _active,
                "stop_reason": _stop_reason,
                "activated_at": _activated_at or None,
                "windows": is_windows(),
                "elevated": process_is_elevated(),
                "esc_hotkey": "Esc"}


def activate(user_confirmed: bool = False) -> dict[str, Any]:
    """Start a control session.  Requires explicit per-session consent."""
    global _active, _generation, _stop_reason, _activated_at, _esc_hook
    if not user_confirmed:
        return {"ok": False, "active": False,
                "error": "啟用控制模式需要使用者當次確認"}
    if not is_windows() and _backend is None:
        return {"ok": False, "active": False,
                "error": "控制模式僅支援 Windows"}
    if process_is_elevated():
        return {"ok": False, "active": False,
                "error": "目前以管理員權限運行；控制模式預設無法取得管理員權限，"
                         "請以一般權限重新啟動後再啟用"}
    with _lock:
        if _active:
            return {"ok": True, "active": True, "already_active": True}
        _active = True
        _generation += 1
        _stop_reason = ""
        _activated_at = time.time()
        hook = _EscHook(lambda: deactivate("esc"))
        _esc_hook = hook if hook.start() else None
    log_action({"action": "activate"})
    return {"ok": True, "active": True,
            "esc_hook": _esc_hook is not None,
            "note": "控制中；按 Esc 立即停止"}


def deactivate(reason: str = "user") -> dict[str, Any]:
    global _active, _generation, _stop_reason, _esc_hook
    with _lock:
        was_active = _active
        _active = False
        _generation += 1  # cancels queued/in-flight actions
        _stop_reason = reason
        hook, _esc_hook = _esc_hook, None
    if hook is not None:
        hook.stop()
    if was_active:
        log_action({"action": "deactivate", "reason": reason})
    return {"ok": True, "active": False, "was_active": was_active,
            "reason": reason}


def _guard(name: str) -> tuple[dict[str, Any] | None, int]:
    """Return (error_result, generation).  Error is None when allowed."""
    with _lock:
        if not _active:
            return _result(name, False, active=False,
                           error="控制模式未啟用：請先在設定啟用控制模式"), -1
        generation = _generation
    if foreground_is_elevated():
        deactivate("admin_window")
        return _result(name, False, active=False,
                       error="前景視窗需要管理員權限，控制模式已停止；"
                             "預設無法取得管理員權限，不會嘗試提權"), -1
    return None, generation


def _still_current(generation: int) -> bool:
    with _lock:
        return _active and _generation == generation


def _throttle() -> None:
    global _last_action_at
    with _lock:
        wait = MIN_ACTION_INTERVAL_SECONDS - (time.time() - _last_action_at)
        _last_action_at = time.time() + max(0.0, wait)
    if wait > 0:
        time.sleep(wait)


def validate_point(x: Any, y: Any, width: int, height: int) -> tuple[int, int]:
    for value, field in ((x, "x"), (y, "y")):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{field} 必須是數字")
    xi, yi = int(x), int(y)
    if not (0 <= xi < width and 0 <= yi < height):
        raise ValueError(
            f"座標 ({xi}, {yi}) 超出螢幕範圍 {width}x{height}")
    return xi, yi


def _point(name: str, x: Any, y: Any):
    backend = _get_backend()
    width, height = backend.screen_size()
    try:
        return validate_point(x, y, width, height), None
    except ValueError as exc:
        return None, _result(name, False, error=str(exc),
                             screen={"width": width, "height": height})


# --------------------------------------------------------------------------
# Agent tools
# --------------------------------------------------------------------------

def control_status() -> dict[str, Any]:
    return _result("control_status", True, **{
        k: v for k, v in status().items() if k != "ok"})


def control_screen_info() -> dict[str, Any]:
    error, _ = _guard("control_screen_info")
    if error:
        return error
    backend = _get_backend()
    width, height = backend.screen_size()
    cx, cy = backend.cursor_pos()
    return _result("control_screen_info", True,
                   screen={"width": width, "height": height},
                   cursor={"x": cx, "y": cy})


def control_screenshot() -> dict[str, Any]:
    error, generation = _guard("control_screenshot")
    if error:
        return error
    _throttle()
    root = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "Kaptia"
    path = root / "control-screenshots" / (
        "screen-" + time.strftime("%Y%m%d-%H%M%S") + ".bmp")
    try:
        width, height = _get_backend().screenshot(path)
    except Exception as exc:
        return _result("control_screenshot", False, error=str(exc))
    log_action({"action": "screenshot", "width": width, "height": height})
    return _result("control_screenshot", True, path=str(path),
                   width=width, height=height,
                   note="截圖已存檔；目前模型無法直接檢視圖片內容，"
                        "請依座標與使用者描述操作")


def control_mouse_move(x: int, y: int) -> dict[str, Any]:
    error, generation = _guard("control_mouse_move")
    if error:
        return error
    point, error = _point("control_mouse_move", x, y)
    if error:
        return error
    _throttle()
    if not _still_current(generation):
        return _result("control_mouse_move", False, active=False,
                       error="控制已停止，動作取消")
    try:
        _get_backend().move(*point)
    except Exception as exc:
        return _result("control_mouse_move", False, error=str(exc))
    log_action({"action": "mouse_move", "x": point[0], "y": point[1]})
    return _result("control_mouse_move", True, x=point[0], y=point[1])


def control_mouse_click(x: int, y: int, button: str, clicks: int) -> dict[str, Any]:
    error, generation = _guard("control_mouse_click")
    if error:
        return error
    button = str(button or "left").strip().casefold()
    if button not in {"left", "right", "middle"}:
        return _result("control_mouse_click", False,
                       error="button 必須是 left/right/middle")
    if isinstance(clicks, bool) or not isinstance(clicks, int) \
            or not 1 <= clicks <= 3:
        return _result("control_mouse_click", False,
                       error="clicks 必須是 1–3 的整數")
    point, error = _point("control_mouse_click", x, y)
    if error:
        return error
    _throttle()
    if not _still_current(generation):
        return _result("control_mouse_click", False, active=False,
                       error="控制已停止，動作取消")
    try:
        _get_backend().click(point[0], point[1], button, clicks)
    except Exception as exc:
        return _result("control_mouse_click", False, error=str(exc))
    log_action({"action": "mouse_click", "x": point[0], "y": point[1],
                "button": button, "clicks": clicks})
    return _result("control_mouse_click", True, x=point[0], y=point[1],
                   button=button, clicks=clicks)


def control_mouse_scroll(x: int, y: int, delta: int) -> dict[str, Any]:
    error, generation = _guard("control_mouse_scroll")
    if error:
        return error
    if isinstance(delta, bool) or not isinstance(delta, int) \
            or delta == 0 or abs(delta) > 120 * 50:
        return _result("control_mouse_scroll", False,
                       error="delta 必須是非零整數（120 為一格，正值向上）")
    point, error = _point("control_mouse_scroll", x, y)
    if error:
        return error
    _throttle()
    if not _still_current(generation):
        return _result("control_mouse_scroll", False, active=False,
                       error="控制已停止，動作取消")
    try:
        _get_backend().scroll(point[0], point[1], delta)
    except Exception as exc:
        return _result("control_mouse_scroll", False, error=str(exc))
    log_action({"action": "mouse_scroll", "x": point[0], "y": point[1],
                "delta": delta})
    return _result("control_mouse_scroll", True, x=point[0], y=point[1],
                   delta=delta)


def control_key_type(text: str) -> dict[str, Any]:
    error, generation = _guard("control_key_type")
    if error:
        return error
    if not isinstance(text, str) or not text:
        return _result("control_key_type", False, error="text 不能是空的")
    if len(text) > MAX_TYPE_CHARS:
        return _result("control_key_type", False,
                       error=f"text 超過 {MAX_TYPE_CHARS} 字元上限")
    _throttle()
    try:
        typed = _get_backend().type_text(
            text, lambda: _still_current(generation))
    except Exception as exc:
        return _result("control_key_type", False, error=str(exc))
    # Log length only; the typed content itself is never recorded.
    log_action({"action": "key_type", "length": typed})
    stopped = typed < len(text)
    return _result("control_key_type", not stopped, typed=typed,
                   length=len(text),
                   **({"active": False, "error": "控制已停止，輸入中斷"}
                      if stopped else {}))


def control_key_press(keys: str) -> dict[str, Any]:
    error, generation = _guard("control_key_press")
    if error:
        return error
    try:
        codes = parse_keys(keys)
    except ValueError as exc:
        return _result("control_key_press", False, error=str(exc))
    if VK_ESCAPE in codes:
        # Esc is the user's emergency stop; the agent must not send it.
        return _result("control_key_press", False,
                       error="Esc 為緊急停止熱鍵，agent 不可送出")
    _throttle()
    if not _still_current(generation):
        return _result("control_key_press", False, active=False,
                       error="控制已停止，動作取消")
    try:
        _get_backend().press_keys(codes)
    except Exception as exc:
        return _result("control_key_press", False, error=str(exc))
    log_action({"action": "key_press", "keys": str(keys)})
    return _result("control_key_press", True, keys=str(keys))


def get_tools() -> dict[str, Any]:
    return {
        "control_status": control_status,
        "control_screen_info": control_screen_info,
        "control_screenshot": control_screenshot,
        "control_mouse_move": control_mouse_move,
        "control_mouse_click": control_mouse_click,
        "control_mouse_scroll": control_mouse_scroll,
        "control_key_type": control_key_type,
        "control_key_press": control_key_press,
    }


TOOL_SCHEMAS = {
    "control_status": {},
    "control_screen_info": {},
    "control_screenshot": {},
    "control_mouse_move": {"x": int, "y": int},
    "control_mouse_click": {"x": int, "y": int, "button": str, "clicks": int},
    "control_mouse_scroll": {"x": int, "y": int, "delta": int},
    "control_key_type": {"text": str},
    "control_key_press": {"keys": str},
}

TOOL_DESCRIPTIONS = {
    "control_status": "控制模式狀態（是否啟用；未啟用時其他 control_* 工具都會拒絕）",
    "control_screen_info": "螢幕尺寸與游標位置（控制模式啟用時）",
    "control_screenshot": "擷取螢幕存檔並回報路徑（控制模式啟用時）",
    "control_mouse_move": "移動滑鼠到螢幕座標 x,y（控制模式啟用時）",
    "control_mouse_click": "在 x,y 點擊：button 為 left/right/middle，clicks 1–3（2 為雙擊）",
    "control_mouse_scroll": "在 x,y 滾輪：delta 120 為一格，正值向上、負值向下",
    "control_key_type": "輸入文字到目前焦點視窗（控制模式啟用時；內容不寫入 log）",
    "control_key_press": "按鍵或組合鍵，如 enter、tab、ctrl+c、alt+tab（不可送 Esc）",
}
