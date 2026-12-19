"""Environment self-check shared by the installer and diagnostics.

Each check is classified by how failure is handled: ``auto`` (Setup
fixes it during install and re-verifies), ``manual`` (Setup stops and
reports), ``optional`` (reported, never blocking). GPU drivers are
forced (2026-12-18): a GPU needing a driver is ``auto``; only a
machine with no physical GPU skips as CPU mode.
"""
from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import urllib.request
from pathlib import Path
from typing import Any, Callable

try:
    from no_window import no_window_kwargs
    from gpu_driver import VENDORS as GPU_VENDORS
    from gpu_driver import assess_adapters, probe_display_adapters
except ImportError:  # package import (scripts.environment_preflight)
    from scripts.no_window import no_window_kwargs
    from scripts.gpu_driver import VENDORS as GPU_VENDORS
    from scripts.gpu_driver import assess_adapters, probe_display_adapters

NVIDIA_DRIVER_URL = "https://www.nvidia.com/en-us/drivers/"
PYTORCH_INDEX_BASE = "https://download.pytorch.org/whl"
NETWORK_PROBE_URLS = (
    "https://pypi.org/simple/",
    PYTORCH_INDEX_BASE + "/",
)
# Free space Setup needs for the venv + torch wheels before any model cache.
MIN_INSTALL_FREE_GB = 8.0
LOW_INSTALL_FREE_GB = 15.0

# (minimum driver-supported CUDA, torch wheel variant).  The driver reports
# the newest CUDA it supports; pick the newest wheel index not above it so
# the installed torch can actually run on the installed driver.
_CUDA_WHEEL_LADDER = (
    ((12, 8), "cu128"),
    ((12, 6), "cu126"),
    ((12, 4), "cu124"),
    ((12, 1), "cu121"),
    ((11, 8), "cu118"),
)
MIN_SUPPORTED_CUDA = _CUDA_WHEEL_LADDER[-1][0]


def _check(checks: list[dict[str, Any]], check_id: str, label: str,
           status: str, detail: str, action: str = "none") -> None:
    checks.append({"id": check_id, "label": label, "status": status,
                   "detail": detail, "action": action})


def parse_cuda_version(value: object) -> tuple[int, int] | None:
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"\s*(\d+)\.(\d+)\s*", value)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def choose_torch_variant(has_nvidia_gpu: bool,
                         driver_cuda: tuple[int, int] | None) -> dict[str, Any]:
    """Pick the torch wheel variant matching the GPU/driver reality.

    Returns ``variant`` (``cuXXX``/``cpu``/``None`` when the driver is too
    old for every supported CUDA wheel), the pip ``index_url`` and a
    human-readable ``reason``.
    """
    if not has_nvidia_gpu:
        return {"variant": "cpu", "index_url": f"{PYTORCH_INDEX_BASE}/cpu",
                "reason": "未偵測到 NVIDIA GPU，安裝 CPU 版 PyTorch。"}
    if driver_cuda is None:
        # GPU present but nvidia-smi did not report a CUDA ceiling; cu121 is
        # the conservative broadly-supported choice, verified after install
        # by the runtime import/CUDA smoke check.
        return {"variant": "cu121", "index_url": f"{PYTORCH_INDEX_BASE}/cu121",
                "reason": "無法讀取驅動支援的 CUDA 版本，保守選用 cu121，安裝後會複查 CUDA 可用性。"}
    for minimum, variant in _CUDA_WHEEL_LADDER:
        if driver_cuda >= minimum:
            return {"variant": variant,
                    "index_url": f"{PYTORCH_INDEX_BASE}/{variant}",
                    "reason": f"驅動支援 CUDA {driver_cuda[0]}.{driver_cuda[1]}，選用 {variant} 版 PyTorch。"}
    return {"variant": None, "index_url": None,
            "reason": (f"驅動僅支援 CUDA {driver_cuda[0]}.{driver_cuda[1]}，低於最低需求 "
                       f"{MIN_SUPPORTED_CUDA[0]}.{MIN_SUPPORTED_CUDA[1]}；"
                       "Setup 將安裝 NVIDIA 官方驅動。")}


def parse_nvidia_smi(text: str) -> dict[str, Any]:
    """Parse plain ``nvidia-smi`` output (header + GPU table)."""
    driver = None
    cuda = None
    header = re.search(r"Driver Version:\s*([0-9.]+).*?CUDA Version:\s*([0-9.]+)",
                       text or "", re.DOTALL)
    if header:
        driver = header.group(1)
        cuda = parse_cuda_version(header.group(2))
    gpus = []
    for line in (text or "").splitlines():
        match = re.match(r"\|\s*\d+\s+(.+?)\s{2,}(?:WDDM|TCC)\b", line)
        if match:
            gpus.append({"name": match.group(1).strip()})
    # Memory lines look like "|  0%   42C    P8    ... |  1234MiB / 16384MiB |"
    memories = re.findall(r"(\d+)MiB\s*/\s*(\d+)MiB", text or "")
    for gpu, (_used, total) in zip(gpus, memories):
        gpu["vram_mb"] = int(total)
    return {"driver_version": driver, "cuda_supported": cuda, "gpus": gpus}


def probe_nvidia() -> dict[str, Any]:
    """Best-effort nvidia-smi probe; absence means CPU mode, not failure."""
    exe = shutil.which("nvidia-smi")
    if not exe and os.name == "nt":
        candidate = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) \
            / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe"
        exe = str(candidate) if candidate.is_file() else None
    if not exe:
        return {"driver_version": None, "cuda_supported": None, "gpus": []}
    try:
        result = subprocess.run([exe], capture_output=True, text=True,
                                encoding="utf-8", errors="replace",
                                timeout=15, check=False, **no_window_kwargs())
    except (OSError, subprocess.SubprocessError):
        return {"driver_version": None, "cuda_supported": None, "gpus": []}
    if result.returncode != 0:
        return {"driver_version": None, "cuda_supported": None, "gpus": []}
    return parse_nvidia_smi(result.stdout)


def probe_network(urls: tuple[str, ...] = NETWORK_PROBE_URLS,
                  opener: Callable[..., Any] | None = None) -> dict[str, bool]:
    """Check download sources are reachable (HEAD, short timeout)."""
    open_url = opener or urllib.request.urlopen
    reachable: dict[str, bool] = {}
    for url in urls:
        request = urllib.request.Request(
            url, method="HEAD",
            headers={"User-Agent": "LocalAI-Agent-Preflight/1.0"})
        try:
            with open_url(request, timeout=8) as response:
                reachable[url] = 200 <= int(response.status) < 400
        except Exception:
            reachable[url] = False
    return reachable


def probe_vcredist() -> str | None:
    """Return installed VC++ 2015-2022 x64 runtime version, if present."""
    if os.name != "nt":
        return None
    import winreg  # Windows-only; keep importable on Linux CI.

    for hive, subkey in (
        (winreg.HKEY_LOCAL_MACHINE,
         r"SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64"),
        (winreg.HKEY_LOCAL_MACHINE,
         r"SOFTWARE\WOW6432Node\Microsoft\VisualStudio\14.0\VC\Runtimes\x64"),
    ):
        try:
            with winreg.OpenKey(hive, subkey, 0, winreg.KEY_READ) as key:
                installed, _ = winreg.QueryValueEx(key, "Installed")
                if int(installed) != 1:
                    continue
                try:
                    version, _ = winreg.QueryValueEx(key, "Version")
                except OSError:
                    version = "installed"
                return str(version)
        except (OSError, ValueError, TypeError):
            continue
    return None


def _probe_optional_tools() -> dict[str, bool]:
    roblox = bool(shutil.which("RobloxStudioBeta") or shutil.which("RobloxStudio"))
    if not roblox and os.name == "nt":
        local = Path(os.environ.get("LOCALAPPDATA", ""))
        roblox = bool(local and list((local / "Roblox" / "Versions").glob(
            "*/RobloxStudioBeta.exe"))) if (local / "Roblox" / "Versions").is_dir() else False
    blender = bool(shutil.which("blender") or os.environ.get("KAPTIA_BLENDER_PATH"))
    node = bool(shutil.which("node"))
    # Forma runs through npx (forma-3d npm package); Node+npx present
    # means the simple-modeling engine is reachable on first use.
    forma = bool(node and shutil.which("npx"))
    if not blender and os.name == "nt":
        for env_name in ("ProgramFiles", "ProgramW6432"):
            root = os.environ.get(env_name)
            if root and list((Path(root) / "Blender Foundation").glob(
                    "Blender*/blender.exe")):
                blender = True
                break
    ollama = bool(shutil.which("ollama"))
    if not ollama and os.name == "nt":
        local = Path(os.environ.get("LOCALAPPDATA", ""))
        ollama = bool(local and (local / "Programs" / "Ollama" / "ollama.exe").is_file())
    return {"roblox_studio": roblox, "blender": blender, "node": node,
            "forma": forma, "ollama": ollama}


def probe_c_core() -> dict[str, Any]:
    """C core library present? Compiler available to build it?

    Either way install proceeds: without the library the engine uses
    its Python path, just slower on uncached/disk-streamed weights.
    """
    here = Path(__file__).resolve().parent
    names = ("laa_core.dll", "liblaa_core.so", "liblaa_core.dylib")
    library = any((root / name).is_file()
                  for root in (here.parent / "native" / "build",
                               here.parent / "native", here)
                  for name in names)
    compiler = next((name for name in
                     ("cl", "gcc", "clang", "x86_64-w64-mingw32-gcc", "cc")
                     if shutil.which(name)), None)
    return {"library": library, "compiler": compiler}


def run_preflight(
    *,
    install_root: str | Path | None = None,
    python_ready: bool | None = None,
    python_detail: str = "",
    webview2_version: str | None = None,
    github_cli_present: bool | None = None,
    missing_distributions: list[str] | None = None,
    include_network: bool = True,
    include_vcredist: bool = True,
    probes: dict[str, Callable[..., Any]] | None = None,
) -> dict[str, Any]:
    """Run the shared environment self-check.

    Installer-only facts (Python candidates, WebView2, GitHub CLI, missing
    pip distributions) are injected by the caller; ``None`` means "not
    applicable on this surface" and the check is skipped.  ``probes``
    overrides individual probes for tests.
    """
    probes = probes or {}
    checks: list[dict[str, Any]] = []

    system = platform.system()
    architecture = platform.machine() or "unknown"
    supported = system == "Windows" and architecture.lower() in {"amd64", "x86_64"}
    _check(checks, "platform", "作業系統",
           "pass" if supported else "fail",
           f"{system} / {architecture}" + ("" if supported else "；需要 Windows x64。"),
           "none" if supported else "manual")

    root = Path(install_root) if install_root else Path.home()
    try:
        probe_root = root if root.exists() else root.parent
        free_gb = round(shutil.disk_usage(probe_root).free / (1024 ** 3), 2)
    except OSError:
        free_gb = None
    if free_gb is None:
        _check(checks, "disk", "磁碟空間", "warn", "無法檢查可用磁碟空間。", "manual")
    elif free_gb < MIN_INSTALL_FREE_GB:
        _check(checks, "disk", "磁碟空間", "fail",
               f"可用 {free_gb} GB；安裝至少需要 {MIN_INSTALL_FREE_GB:.0f} GB，請先釋放空間。",
               "manual")
    elif free_gb < LOW_INSTALL_FREE_GB:
        _check(checks, "disk", "磁碟空間", "warn",
               f"可用 {free_gb} GB；可安裝，但模型快取空間有限。")
    else:
        _check(checks, "disk", "磁碟空間", "pass", f"可用 {free_gb} GB。")

    if include_network:
        reachable = (probes.get("network") or probe_network)()
        unreachable = [url for url, ok in reachable.items() if not ok]
        if unreachable:
            _check(checks, "network", "網路連通", "fail",
                   "無法連線下載來源：" + "、".join(unreachable)
                   + "；請確認網路後重新執行 Setup。", "manual")
        else:
            _check(checks, "network", "網路連通", "pass", "下載來源可達。")

    if python_ready is not None:
        _check(checks, "python", "Python 3.10 / 3.11 x64",
               "pass" if python_ready else "fail",
               python_detail or ("已就緒。" if python_ready else "未找到相容版本。"),
               "none" if python_ready else "auto")

    nvidia = (probes.get("nvidia") or probe_nvidia)()
    gpus = nvidia.get("gpus") or []
    driver_cuda = nvidia.get("cuda_supported")
    if isinstance(driver_cuda, str):
        driver_cuda = parse_cuda_version(driver_cuda)
    torch_plan = choose_torch_variant(bool(gpus), driver_cuda)
    adapters = (probes.get("display_adapters") or probe_display_adapters)()
    gpu_assessment = assess_adapters(adapters, nvidia)
    if gpu_assessment["cpu_mode"]:
        _check(checks, "gpu", "GPU 驅動", "warn",
               "未偵測到實體顯卡，跳過驅動安裝；以 CPU 模式安裝，模型推論會較慢。",
               "optional")
    elif gpu_assessment["needs_install"]:
        details = "；".join(
            f"{a['name']}：{a['reason']}，Setup 將安裝 {a['vendor']} 官方驅動"
            f"（{GPU_VENDORS[a['vendor']]['official_url']}）"
            for a in gpu_assessment["needs_install"])
        _check(checks, "gpu_driver", "GPU 驅動", "fail", details, "auto")
    else:
        names = "、".join(
            f"{a['name']}" + (f"（驅動 {a['driver_version']}）"
                              if a.get("driver_version") else "")
            for a in gpu_assessment["adapters"])
        _check(checks, "gpu", "GPU 驅動", "pass",
               f"{names}；驅動已就緒，不重裝。")

    if system == "Windows" and include_vcredist:
        vcredist = (probes.get("vcredist") or probe_vcredist)()
        if vcredist:
            _check(checks, "vcredist", "VC++ Redistributable", "pass",
                   f"已安裝（{vcredist}）。")
        else:
            _check(checks, "vcredist", "VC++ Redistributable", "fail",
                   "未安裝；Setup 會透過 winget 一併安裝。", "auto")

    if webview2_version is not None:
        _check(checks, "webview2", "WebView2 Runtime",
               "pass" if webview2_version else "fail",
               f"已安裝（{webview2_version}）。" if webview2_version
               else "未安裝；Setup 會下載 Microsoft 官方安裝程式一併安裝。",
               "none" if webview2_version else "auto")

    if github_cli_present is not None:
        _check(checks, "github_cli", "GitHub CLI",
               "pass" if github_cli_present else "warn",
               "已安裝。" if github_cli_present
               else "未安裝；Setup 會嘗試透過 winget 一併安裝（選用，不擋安裝）。",
               "none" if github_cli_present else "auto")

    if missing_distributions is not None:
        if missing_distributions:
            _check(checks, "python_packages", "模型運行套件", "fail",
                   "缺少：" + "、".join(missing_distributions)
                   + "；Setup 會在本次下載中一併安裝並複查。", "auto")
        else:
            _check(checks, "python_packages", "模型運行套件", "pass", "已齊全。")

    c_core = (probes.get("c_core") or probe_c_core)()
    if c_core.get("library"):
        _check(checks, "c_core", "C 推論核心", "pass",
               "已建置，推論熱點走 C 核心（CPU；CUDA 後端未實作）。")
    elif c_core.get("compiler"):
        _check(checks, "c_core", "C 推論核心", "warn",
               f"尚未建置；Setup 會用 {c_core['compiler']} 建置，"
               "失敗則退回 Python 路徑（不擋安裝）。", "optional")
    else:
        _check(checks, "c_core", "C 推論核心", "warn",
               "找不到 C 編譯器（MSVC/MinGW/gcc），引擎將使用 Python "
               "路徑（不擋安裝）。", "optional")

    tools = (probes.get("optional_tools") or _probe_optional_tools)()
    for tool_id, label in (("roblox_studio", "Roblox Studio（插件）"),
                           ("blender", "Blender（插件）"),
                           ("forma", "Forma 簡易建模（插件，經 Node.js）"),
                           ("node", "Node.js（插件／工具）"),
                           ("ollama", "Ollama（模型運行環境）")):
        present = bool(tools.get(tool_id))
        _check(checks, tool_id, label, "pass" if present else "warn",
               "已偵測到。" if present else
               ("未偵測到；選模型時會自動安裝。" if tool_id == "ollama"
                else "未偵測到；插件選用，不影響安裝。"),
               "optional")

    blocking = [c for c in checks if c["status"] == "fail" and c["action"] == "manual"]
    auto_fix = [c for c in checks if c["status"] == "fail" and c["action"] == "auto"]
    warnings = [c for c in checks if c["status"] == "warn"]
    return {
        "ok_to_install": not blocking,
        "checks": checks,
        "blocking": blocking,
        "auto_fix": auto_fix,
        "warning_count": len(warnings),
        "torch_variant": torch_plan["variant"],
        "torch_index_url": torch_plan["index_url"],
        "torch_reason": torch_plan["reason"],
        "c_core": c_core,
        "gpu": gpus[0].get("name") if gpus else None,
        "gpu_adapters": gpu_assessment["adapters"],
        "gpu_cpu_mode": gpu_assessment["cpu_mode"],
        "gpu_driver_needs_install": [
            {"vendor": a["vendor"], "name": a["name"], "state": a["state"],
             "reason": a["reason"]}
            for a in gpu_assessment["needs_install"]],
        "driver_version": nvidia.get("driver_version"),
        "cuda_supported": (f"{driver_cuda[0]}.{driver_cuda[1]}"
                           if driver_cuda else None),
        "summary": ("環境自檢查通過" if not blocking and not auto_fix else
                    f"環境自檢查：{len(blocking)} 項需手動處理、"
                    f"{len(auto_fix)} 項將自動補齊"),
    }


def format_preflight_lines(report: dict[str, Any]) -> list[str]:
    """Concise status lines for the installer log (✓ / ! / ✗, no tutorial)."""
    marks = {"pass": "✓", "warn": "!", "fail": "✗"}
    return [f"{marks.get(c['status'], '?')} {c['label']}：{c['detail']}"
            for c in report.get("checks", [])]


NODEJS_PACKAGE_ID = "OpenJS.NodeJS.LTS"
NODEJS_TIMEOUT_SECONDS = 900


def probe_nodejs(*, which: Callable | None = None,
                 runner: Callable | None = None) -> dict[str, str] | None:
    """Return {"path", "version"} when node runs, else None."""
    executable = (which or shutil.which)("node")
    if not executable:
        return None
    run = runner or subprocess.run
    try:
        result = run([str(executable), "--version"], capture_output=True,
                     text=True, encoding="utf-8", errors="replace",
                     timeout=20, check=False, **no_window_kwargs())
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    version = (result.stdout or result.stderr or "").strip().splitlines()
    return {"path": str(executable),
            "version": version[0].strip() if version else "Node.js"}


def nodejs_install_command(winget_executable: str | Path) -> list[str]:
    return [str(winget_executable), "install", "--id", NODEJS_PACKAGE_ID,
            "--exact", "--source", "winget", "--silent",
            "--accept-package-agreements", "--accept-source-agreements",
            "--disable-interactivity"]


def ensure_nodejs(winget_executable: str | Path | None = None, *,
                  output_callback=None, which: Callable | None = None,
                  runner: Callable | None = None,
                  probe: Callable | None = None) -> dict[str, Any]:
    """Install Node.js LTS via winget when missing, then re-verify.

    Node.js is the runtime for plugin/tool companions.  Failure is reported
    in the result (never raised) so applying a model is not blocked; the
    caller surfaces ``status`` honestly.
    """
    probe_fn = probe or (lambda: probe_nodejs(which=which, runner=runner))
    existing = probe_fn()
    if existing:
        return {"ok": True, "status": "already-installed", **existing}
    winget = winget_executable or (which or shutil.which)("winget")
    if not winget:
        return {"ok": False, "status": "skipped",
                "reason": "找不到 winget；Node.js 未安裝，可手動安裝 Node.js LTS。"}
    run = runner or subprocess.run
    try:
        result = run(nodejs_install_command(winget), capture_output=True,
                     text=True, encoding="utf-8", errors="replace",
                     timeout=NODEJS_TIMEOUT_SECONDS, check=False,
                     **no_window_kwargs())
    except subprocess.TimeoutExpired:
        return {"ok": False, "status": "failed",
                "reason": "Node.js 安裝逾時（15 分鐘）。"}
    except OSError as exc:
        return {"ok": False, "status": "failed", "reason": str(exc)}
    output = "\n".join(part for part in (result.stdout, result.stderr)
                        if part).strip()
    if output_callback and output:
        for line in output.splitlines():
            output_callback(line.rstrip())
    if result.returncode not in (0, 3010):
        return {"ok": False, "status": "failed",
                "reason": f"winget 安裝 Node.js 失敗（exit code {result.returncode}）。"}
    installed = probe_fn()
    if not installed:
        # winget updates PATH for new processes only; a restart may be needed.
        return {"ok": False, "status": "installed-pending-restart",
                "reason": "Node.js 已安裝，重新啟動 Local AI Agent 後生效。"}
    return {"ok": True, "status": "installed", **installed}
