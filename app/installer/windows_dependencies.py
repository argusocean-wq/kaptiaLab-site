"""Windows runtime prerequisite checks for Local AI Agent.

Local AI Agent's desktop UI requires the Chromium WebView2 renderer.  PyWebView can
otherwise fall back to legacy MSHTML, which does not support the CSS layout
features used by the desktop UI.  This module installs WebView2 only when it
is genuinely missing and verifies Microsoft's Authenticode signature first.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from typing import Iterable

from scripts.no_window import no_window_kwargs

WEBVIEW2_CLIENT_GUID = "{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
WEBVIEW2_BOOTSTRAPPER_URL = "https://go.microsoft.com/fwlink/p/?LinkId=2124703"
MAX_BOOTSTRAPPER_BYTES = 25 * 1024 * 1024
RUNTIME_TIMEOUT_SECONDS = 900

# Distribution names mirror app/requirements.txt, including Windows-only
# packages.  Missing imports are installed individually after the main
# requirements pass, then imports are smoke-tested again.
# Heavy ML packages (torch/transformers/bitsandbytes) are deliberately
# absent: models run through Ollama, installed automatically when the
# user first picks a model.  They remain an optional fallback
# (app/requirements-ml.txt), never an install requirement.
REQUIRED_RUNTIME_MODULES = {
    "webview": "pywebview>=5.3,<7",
    "clr": "pythonnet>=3.0.3",
    "winotify": "winotify>=1.1.0",
    "pywinauto": "pywinauto>=0.6.9,<0.7",
}


def parse_webview2_version(value: object) -> tuple[int, int, int, int] | None:
    """Parse a WebView2 registry version; reject absent/zero/invalid values."""
    if not isinstance(value, str):
        return None
    pieces = value.strip().split(".")
    if len(pieces) != 4 or any(not part.isdigit() for part in pieces):
        return None
    version = tuple(int(part) for part in pieces)
    if version == (0, 0, 0, 0):
        return None
    return version  # type: ignore[return-value]


def _version_text(version: tuple[int, int, int, int]) -> str:
    return ".".join(str(part) for part in version)


def get_webview2_runtime_version() -> str | None:
    """Return the installed Evergreen Runtime version from Microsoft's pv key."""
    if os.name != "nt":
        return None
    import winreg  # Windows-only; keep the module importable in CI on Linux.

    paths = (
        (winreg.HKEY_LOCAL_MACHINE,
         r"SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients" + "\\" + WEBVIEW2_CLIENT_GUID),
        (winreg.HKEY_LOCAL_MACHINE,
         r"SOFTWARE\Microsoft\EdgeUpdate\Clients" + "\\" + WEBVIEW2_CLIENT_GUID),
        (winreg.HKEY_CURRENT_USER,
         r"Software\Microsoft\EdgeUpdate\Clients" + "\\" + WEBVIEW2_CLIENT_GUID),
    )
    for hive, subkey in paths:
        try:
            with winreg.OpenKey(hive, subkey, 0, winreg.KEY_READ) as key:
                value, _ = winreg.QueryValueEx(key, "pv")
        except OSError:
            continue
        version = parse_webview2_version(value)
        if version:
            return _version_text(version)
    return None


def required_missing_distributions(available_modules: Iterable[str]) -> list[str]:
    """Return pip requirements for runtime modules absent from the probe."""
    available = set(available_modules)
    return [
        requirement
        for module, requirement in REQUIRED_RUNTIME_MODULES.items()
        if module not in available
    ]


def probe_missing_python_distributions(
    python_executable: str | Path, app_root: str | Path
) -> list[str]:
    """Probe import specs in the installed virtual environment."""
    script = (
        "import importlib.util, json\n"
        f"required = {json.dumps(list(REQUIRED_RUNTIME_MODULES))}\n"
        "available = []\n"
        "for name in required:\n"
        "    try:\n"
        "        if importlib.util.find_spec(name) is not None:\n"
        "            available.append(name)\n"
        "    except (ImportError, ValueError):\n"
        "        pass\n"
        "print(json.dumps(available))\n"
    )
    result = subprocess.run(
        [str(python_executable), "-c", script],
        cwd=str(app_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
        check=False,
        **no_window_kwargs(),
    )
    if result.returncode != 0:
        raise RuntimeError(
            "無法檢查 Python 依賴：" + (result.stderr or result.stdout)[-2000:]
        )
    try:
        available = json.loads(result.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError) as exc:
        raise RuntimeError("Python 依賴探測器回傳格式無效。") from exc
    if not isinstance(available, list):
        raise RuntimeError("Python 依賴探測結果不是清單。")
    return required_missing_distributions(available)


def _powershell_executable() -> str:
    import shutil

    executable = shutil.which("powershell.exe") or shutil.which("powershell")
    if not executable:
        raise RuntimeError("找不到 Windows PowerShell，無法驗證 WebView2 安裝程式簽章。")
    return executable


def verify_microsoft_authenticode_signature(executable: str | Path) -> str:
    """Require a valid Authenticode signature issued to Microsoft Corporation."""
    path = str(Path(executable).resolve())
    escaped = path.replace("'", "''")
    script = (
        "$sig = Get-AuthenticodeSignature -LiteralPath '" + escaped + "'; "
        "if ($sig.Status -ne 'Valid') { exit 10 }; "
        "if ($sig.SignerCertificate.Subject -notmatch 'Microsoft Corporation') { exit 11 }; "
        "Write-Output $sig.SignerCertificate.Subject"
    )
    result = subprocess.run(
        [_powershell_executable(), "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
        **no_window_kwargs(),
    )
    if result.returncode != 0:
        raise RuntimeError(
            "WebView2 安裝檔的 Microsoft 數位簽章驗證失敗："
            + (result.stderr or result.stdout or f"exit code {result.returncode}")[-1200:]
        )
    return result.stdout.strip()


def download_webview2_bootstrapper(destination: str | Path) -> Path:
    """Download Microsoft's official Evergreen bootstrapper over verified HTTPS."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    request = urllib.request.Request(
        WEBVIEW2_BOOTSTRAPPER_URL,
        headers={"User-Agent": "Kaptia-WebView2-Prerequisite/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            declared = int(response.headers.get("Content-Length", "0") or 0)
            if declared > MAX_BOOTSTRAPPER_BYTES:
                raise RuntimeError("WebView2 Bootstrapper 大小超出安全上限。")
            total = 0
            with temporary.open("wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_BOOTSTRAPPER_BYTES:
                        raise RuntimeError("WebView2 Bootstrapper 下載超出安全上限。")
                    output.write(chunk)
                output.flush()
                os.fsync(output.fileno())
        if total < 512 * 1024:
            raise RuntimeError("WebView2 Bootstrapper 檔案過小或下載不完整。")
        with temporary.open("rb") as source:
            if source.read(2) != b"MZ":
                raise RuntimeError("下載內容不是 Windows 執行檔。")
        temporary.replace(path)
        return path
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def ensure_webview2_runtime(
    bootstrapper_path: str | Path | None = None,
) -> str:
    """Ensure Evergreen WebView2 is installed before opening a Local AI Agent window."""
    if os.name != "nt":
        return "not-applicable"
    installed = get_webview2_runtime_version()
    if installed:
        return installed

    candidate = Path(bootstrapper_path) if bootstrapper_path else None
    if candidate is None or not candidate.is_file():
        candidate = (
            Path(tempfile.gettempdir())
            / "Kaptia"
            / "dependencies"
            / "MicrosoftEdgeWebview2Setup.exe"
        )
        download_webview2_bootstrapper(candidate)

    with candidate.open("rb") as source:
        if source.read(2) != b"MZ":
            raise RuntimeError("內嵌 WebView2 Bootstrapper 不是有效的 Windows 執行檔。")
    verify_microsoft_authenticode_signature(candidate)

    try:
        result = subprocess.run(
            [str(candidate), "/silent", "/install"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=RUNTIME_TIMEOUT_SECONDS,
            check=False,
            **no_window_kwargs(),
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Microsoft WebView2 Runtime 安裝逾時（15 分鐘）。") from exc

    installed = get_webview2_runtime_version()
    if result.returncode not in (0, 3010) or not installed:
        detail = (result.stderr or result.stdout or "").strip()[-1800:]
        raise RuntimeError(
            "Microsoft WebView2 Runtime 安裝後仍未通過註冊表驗證。"
            f"安裝程式 exit code={result.returncode}；{detail}"
        )
    return installed


GITHUB_CLI_PACKAGE_ID = "GitHub.cli"
GITHUB_CLI_TIMEOUT_SECONDS = 900


def find_github_cli_executable() -> Path | None:
    """Find GitHub CLI without reading or changing any GitHub credentials."""
    from_path = shutil.which("gh")
    candidates: list[Path] = []
    if from_path:
        candidates.append(Path(from_path))

    for root in (os.environ.get("ProgramW6432"), os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)")):
        if root:
            candidates.append(Path(root) / "GitHub CLI" / "gh.exe")

    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        candidates.append(Path(local_app_data) / "Programs" / "GitHub CLI" / "gh.exe")

    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate).casefold()
        if key in seen:
            continue
        seen.add(key)
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            continue
    return None


def probe_github_cli() -> dict[str, str] | None:
    """Return the installed GitHub CLI path/version; never performs authentication."""
    executable = find_github_cli_executable()
    if executable is None:
        return None
    result = subprocess.run(
        [str(executable), "--version"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
        check=False,
        **no_window_kwargs(),
    )
    if result.returncode != 0:
        return None
    output = (result.stdout or result.stderr).strip().splitlines()
    version = output[0].strip() if output else "GitHub CLI (version unavailable)"
    return {"path": str(executable), "version": version}


def ensure_github_cli(winget_executable: str | Path | None, *, output_callback=None) -> dict[str, str]:
    """Install GitHub CLI through WinGet when absent; never log in or change credentials.

    GitHub CLI is an optional companion utility. Missing WinGet is reported as a
    skip so this optional dependency can never block the core Local AI Agent installation.
    """
    existing = probe_github_cli()
    if existing:
        return {"status": "already-installed", **existing}

    if not winget_executable:
        return {
            "status": "skipped",
            "reason": "找不到 winget；已略過 GitHub CLI 安裝，不影響 Local AI Agent。",
        }

    command = [
        str(winget_executable), "install", "--id", GITHUB_CLI_PACKAGE_ID,
        "--exact", "--source", "winget", "--silent",
        "--accept-package-agreements", "--accept-source-agreements",
        "--disable-interactivity",
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=GITHUB_CLI_TIMEOUT_SECONDS,
            check=False,
            **no_window_kwargs(),
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("GitHub CLI 安裝逾時（15 分鐘）。") from exc

    output = "\n".join(part for part in (result.stdout, result.stderr) if part).strip()
    if output_callback and output:
        for line in output.splitlines():
            output_callback(line.rstrip())

    if result.returncode not in (0, 3010):
        detail = output[-1800:]
        raise RuntimeError(
            f"winget 安裝 GitHub CLI 失敗（exit code {result.returncode}）。"
            + (f" {detail}" if detail else "")
        )

    installed = probe_github_cli()
    if not installed:
        raise RuntimeError(
            "winget 已結束，但找不到 gh.exe。請重新開啟 Windows，或手動執行 "
            "winget install --id GitHub.cli --source winget。"
        )
    return {"status": "installed", **installed}


VCREDIST_PACKAGE_ID = "Microsoft.VCRedist.2015+.x64"
VCREDIST_TIMEOUT_SECONDS = 900


def ensure_vcredist(winget_executable: str | Path | None, *, output_callback=None) -> dict[str, str]:
    """Install VC++ 2015-2022 x64 runtime via WinGet when missing, then re-verify.

    Required by torch/bitsandbytes native wheels.  Unlike GitHub CLI this is
    not optional: without winget it raises so Setup stops with a clear
    message instead of installing over a base that cannot load the runtime.
    """
    from scripts.environment_preflight import probe_vcredist

    existing = probe_vcredist()
    if existing:
        return {"status": "already-installed", "version": existing}
    if not winget_executable:
        raise RuntimeError(
            "缺少 Microsoft Visual C++ Redistributable，且此電腦未提供 winget。"
            "請從 Microsoft 官方網站安裝 VC++ 2015-2022 x64 後重新執行 Setup。")
    command = [
        str(winget_executable), "install", "--id", VCREDIST_PACKAGE_ID,
        "--exact", "--source", "winget", "--silent",
        "--accept-package-agreements", "--accept-source-agreements",
        "--disable-interactivity",
    ]
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=VCREDIST_TIMEOUT_SECONDS, check=False,
            **no_window_kwargs(),
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("VC++ Redistributable 安裝逾時（15 分鐘）。") from exc
    output = "\n".join(part for part in (result.stdout, result.stderr) if part).strip()
    if output_callback and output:
        for line in output.splitlines():
            output_callback(line.rstrip())
    if result.returncode not in (0, 3010):
        raise RuntimeError(
            f"winget 安裝 VC++ Redistributable 失敗（exit code {result.returncode}）。"
            + (f" {output[-1200:]}" if output else ""))
    installed = probe_vcredist()
    if not installed:
        raise RuntimeError(
            "winget 已結束，但複查仍找不到 VC++ Redistributable。"
            "請重新啟動 Windows 後再執行 Setup。")
    return {"status": "installed", "version": installed}
