"""Local HTTP bridge between Local AI Agent and the Roblox Studio plugin.

Security model:
- Binds 127.0.0.1 only; never reachable from the network.
- Every request must carry the per-install token in ``X-Kaptia-Token``.
  The token is generated once, stored under the user's Kaptia data
  directory, and baked into the installed copy of the Studio plugin.
- Only whitelisted command types are queued. There is deliberately no
  arbitrary Luau evaluation command; the Studio plugin re-checks the
  same whitelist before executing.

The Studio plugin polls ``GET /poll`` for the next command, executes it,
and posts the outcome to ``POST /result``. Agent tools enqueue a command
and wait for its result, reporting honestly when Studio is not connected.
"""
from __future__ import annotations

import json
import os
import secrets
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

DEFAULT_PORT = 17654
ALLOWED_COMMANDS = {
    "create_instance",
    "set_properties",
    "set_script_source",
    "delete_instance",
    "list_children",
}
MAX_BODY_BYTES = 1_100_000
CONNECTED_WINDOW_SECONDS = 15.0


def bridge_config_path() -> Path:
    override = os.environ.get("KAPTIA_ROBLOX_BRIDGE_CONFIG", "").strip()
    if override:
        return Path(override)
    root = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "Kaptia"
    return root / "roblox_bridge.json"


def load_or_create_config(path: Path | None = None) -> dict[str, Any]:
    target = path or bridge_config_path()
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        if (isinstance(data, dict) and isinstance(data.get("token"), str)
                and len(data["token"]) >= 32 and isinstance(data.get("port"), int)):
            return {"token": data["token"], "port": data["port"]}
    except (OSError, ValueError):
        pass
    config = {"token": secrets.token_urlsafe(32), "port": DEFAULT_PORT}
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(config, indent=2), encoding="utf-8")
    temp.replace(target)
    return config


class _Pending:
    __slots__ = ("command", "event", "result", "delivered")

    def __init__(self, command: dict[str, Any]):
        self.command = command
        self.event = threading.Event()
        self.result: dict[str, Any] | None = None
        self.delivered = False


class RobloxBridge:
    """Command queue plus the localhost HTTP server the Studio plugin polls."""

    def __init__(self, token: str, port: int = DEFAULT_PORT):
        self.token = token
        self.port = port
        self._lock = threading.Lock()
        self._pending: dict[str, _Pending] = {}
        self._order: list[str] = []
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.last_poll_at: float = 0.0

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> dict[str, Any]:
        if self._server is not None:
            return {"ok": True, "running": True, "port": self.port}
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep the desktop log clean
                pass

            def _send_json(self, status: int, payload: dict[str, Any]):
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _authorized(self) -> bool:
                supplied = self.headers.get("X-Kaptia-Token", "")
                return secrets.compare_digest(supplied, bridge.token)

            def do_GET(self):
                if self.path != "/poll":
                    return self._send_json(404, {"ok": False, "error": "not found"})
                if not self._authorized():
                    return self._send_json(401, {"ok": False, "error": "unauthorized"})
                command = bridge._next_command()
                return self._send_json(200, {"ok": True, "command": command})

            def do_POST(self):
                if self.path != "/result":
                    return self._send_json(404, {"ok": False, "error": "not found"})
                if not self._authorized():
                    return self._send_json(401, {"ok": False, "error": "unauthorized"})
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    length = 0
                if length <= 0 or length > MAX_BODY_BYTES:
                    return self._send_json(413, {"ok": False, "error": "body size invalid"})
                try:
                    payload = json.loads(self.rfile.read(length).decode("utf-8"))
                except (ValueError, UnicodeDecodeError):
                    return self._send_json(400, {"ok": False, "error": "invalid JSON"})
                if not isinstance(payload, dict) or not isinstance(payload.get("id"), str):
                    return self._send_json(400, {"ok": False, "error": "id required"})
                accepted = bridge._complete(payload["id"], payload)
                return self._send_json(200 if accepted else 404,
                                       {"ok": accepted})

        try:
            self._server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        except OSError as exc:
            return {"ok": False, "running": False, "port": self.port,
                    "error": f"無法在 127.0.0.1:{self.port} 啟動 bridge：{exc}"}
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return {"ok": True, "running": True, "port": self.port}

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    @property
    def running(self) -> bool:
        return self._server is not None

    @property
    def studio_connected(self) -> bool:
        return self.last_poll_at > 0 and (time.monotonic() - self.last_poll_at) <= CONNECTED_WINDOW_SECONDS

    # -- queue -------------------------------------------------------------
    def _next_command(self) -> dict[str, Any] | None:
        with self._lock:
            self.last_poll_at = time.monotonic()
            for command_id in self._order:
                pending = self._pending.get(command_id)
                if pending is not None and not pending.delivered:
                    pending.delivered = True
                    return {"id": command_id, **pending.command}
            return None

    def _complete(self, command_id: str, payload: dict[str, Any]) -> bool:
        with self._lock:
            pending = self._pending.get(command_id)
            if pending is None:
                return False
            pending.result = {
                "ok": payload.get("ok") is True,
                "result": payload.get("result"),
                "error": payload.get("error") if isinstance(payload.get("error"), str) else None,
            }
            pending.event.set()
            return True

    def enqueue_and_wait(self, command_type: str, arguments: dict[str, Any],
                         timeout_seconds: float = 30.0) -> dict[str, Any]:
        """Queue one whitelisted command and wait for the Studio plugin."""
        if command_type not in ALLOWED_COMMANDS:
            return {"ok": False, "error": f"指令不在白名單：{command_type}",
                    "allowed_commands": sorted(ALLOWED_COMMANDS)}
        started = self.start()
        if not started.get("ok"):
            return started
        command_id = uuid.uuid4().hex
        pending = _Pending({"type": command_type, "arguments": arguments})
        with self._lock:
            self._pending[command_id] = pending
            self._order.append(command_id)
        try:
            if not pending.event.wait(timeout_seconds):
                if not self.studio_connected:
                    return {"ok": False, "connected": False,
                            "error": "Roblox Studio 插件未連線：請先用 roblox_install_plugin 安裝插件、"
                                     "開啟 Roblox Studio 並在工具列啟用 Kaptia Bridge；"
                                     "若仍連不上，請在 Game Settings > Security 開啟 Allow HTTP Requests。"}
                return {"ok": False, "connected": True, "timed_out": True,
                        "error": f"Roblox Studio 在 {timeout_seconds:g} 秒內未回報結果。"}
            outcome = pending.result or {"ok": False, "error": "Studio 未回報結果"}
            if outcome["ok"]:
                result = outcome.get("result")
                return {"ok": True, "connected": True,
                        **(result if isinstance(result, dict) else {"result": result})}
            return {"ok": False, "connected": True,
                    "error": outcome.get("error") or "Studio 執行指令失敗"}
        finally:
            with self._lock:
                self._pending.pop(command_id, None)
                if command_id in self._order:
                    self._order.remove(command_id)


_DEFAULT_BRIDGE: RobloxBridge | None = None
_DEFAULT_LOCK = threading.Lock()


def get_default_bridge() -> RobloxBridge:
    global _DEFAULT_BRIDGE
    with _DEFAULT_LOCK:
        if _DEFAULT_BRIDGE is None:
            config = load_or_create_config()
            _DEFAULT_BRIDGE = RobloxBridge(config["token"], config["port"])
        return _DEFAULT_BRIDGE
