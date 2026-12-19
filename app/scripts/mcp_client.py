"""MCP client: connect external Model Context Protocol servers over stdio.

LAA already exposes an MCP *server* (desktop bridge); this is the client
side Hermes has: user-configured local MCP servers are spawned as child
processes (argv list, never a shell), spoken to with JSON-RPC 2.0
(initialize -> tools/list -> tools/call), and terminated after use.
Tool calls are gated by the bridge on explicit user confirmation because a
configured server runs with the user's privileges.
"""
from __future__ import annotations

import json
import os
import subprocess
import threading

try:
    from no_window import no_window_kwargs
except ImportError:  # pragma: no cover - package import path
    from scripts.no_window import no_window_kwargs

PROTOCOL_VERSION = "2024-11-05"
MAX_MESSAGE_BYTES = 1_000_000


class MCPClientError(RuntimeError):
    pass


class MCPStdioClient:
    def __init__(self, command, args=None, env=None, timeout=30.0):
        if not isinstance(command, str) or not command.strip():
            raise ValueError("MCP 伺服器指令不可為空")
        self.argv = [command.strip()] + [str(a) for a in (args or [])]
        self.timeout = float(timeout)
        self._env = {**os.environ, **(env or {})}
        self._proc = None
        self._next_id = 0
        self._lock = threading.Lock()

    def start(self):
        if self._proc is not None:
            return self
        try:
            self._proc = subprocess.Popen(
                self.argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=self._env,
                **no_window_kwargs(),
            )
        except OSError as exc:
            raise MCPClientError(f"無法啟動 MCP 伺服器：{exc}") from exc
        result = self._request("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "Local AI Agent", "version": "1"},
        })
        self._notify("notifications/initialized", {})
        self.server_info = result.get("serverInfo", {}) if isinstance(result, dict) else {}
        return self

    def close(self):
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
            proc.wait(timeout=3)
            if proc.stdout:
                proc.stdout.close()
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()

    def _send(self, payload: dict) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise MCPClientError("MCP 伺服器尚未啟動")
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        try:
            self._proc.stdin.write(line.encode("utf-8"))
            self._proc.stdin.flush()
        except (OSError, ValueError) as exc:
            raise MCPClientError(f"MCP 伺服器寫入失敗：{exc}") from exc

    def _read_message(self, deadline_id) -> dict:
        # Read with a watchdog thread so a hung server cannot block forever.
        result: dict = {}

        def reader():
            try:
                while True:
                    line = self._proc.stdout.readline(MAX_MESSAGE_BYTES + 1)
                    if not line:
                        result["error"] = "MCP 伺服器已結束"
                        return
                    if len(line) > MAX_MESSAGE_BYTES:
                        result["error"] = "MCP 回應過大"
                        return
                    try:
                        message = json.loads(line.decode("utf-8"))
                    except (ValueError, UnicodeDecodeError):
                        continue  # tolerate non-JSON log lines on stdout
                    if message.get("id") == deadline_id:
                        result["message"] = message
                        return
            except Exception as exc:  # pragma: no cover - defensive
                result["error"] = f"MCP 讀取失敗：{exc}"

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        thread.join(self.timeout)
        if thread.is_alive():
            self.close()
            raise MCPClientError("MCP 伺服器回應逾時")
        if "error" in result:
            raise MCPClientError(result["error"])
        return result["message"]

    def _notify(self, method, params):
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def _request(self, method, params):
        with self._lock:
            self._next_id += 1
            request_id = self._next_id
            self._send({"jsonrpc": "2.0", "id": request_id,
                        "method": method, "params": params})
            message = self._read_message(request_id)
        if "error" in message:
            error = message["error"] or {}
            raise MCPClientError(
                f"MCP 錯誤 {error.get('code', '')}：{error.get('message', '未知錯誤')}")
        return message.get("result", {})

    def list_tools(self) -> list[dict]:
        result = self._request("tools/list", {})
        tools = result.get("tools") if isinstance(result, dict) else None
        if not isinstance(tools, list):
            raise MCPClientError("MCP 伺服器未回傳工具清單")
        return [{
            "name": str(tool.get("name", "")),
            "description": str(tool.get("description", ""))[:500],
            "input_schema": tool.get("inputSchema") or {},
        } for tool in tools if isinstance(tool, dict) and tool.get("name")]

    def call_tool(self, name, arguments=None) -> dict:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("工具名稱不可為空")
        if arguments is not None and not isinstance(arguments, dict):
            raise ValueError("工具參數須為 JSON 物件")
        result = self._request("tools/call", {
            "name": name.strip(), "arguments": arguments or {}})
        content = result.get("content") if isinstance(result, dict) else None
        texts = []
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    texts.append(str(item.get("text", "")))
        return {
            "ok": not (isinstance(result, dict) and result.get("isError")),
            "text": "\n".join(texts)[:20000],
            "raw": result if isinstance(result, dict) else {},
        }


def normalize_server_config(entry) -> dict:
    """Validate one user-configured MCP server entry from settings."""
    if not isinstance(entry, dict):
        raise ValueError("MCP 伺服器設定格式不正確")
    name = str(entry.get("name") or "").strip()
    command = str(entry.get("command") or "").strip()
    args = entry.get("args") or []
    if not name or len(name) > 60:
        raise ValueError("MCP 伺服器名稱須為 1–60 字元")
    if not command or len(command) > 500:
        raise ValueError("MCP 伺服器指令不可為空")
    if not isinstance(args, list) or len(args) > 20 or not all(
            isinstance(a, str) and len(a) <= 500 for a in args):
        raise ValueError("MCP 伺服器參數格式不正確")
    return {"name": name, "command": command, "args": list(args)}
