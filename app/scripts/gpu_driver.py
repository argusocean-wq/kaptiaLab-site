"""GPU detection and forced official-driver installation for Setup.

Policy (user decision 2026-12-18): when Setup detects a physical GPU whose
driver is missing, broken or too old, it downloads and installs the vendor's
official driver during this install.  Only a machine with no physical GPU
skips this step and is labelled CPU mode.  A driver that is already healthy
and new enough is never reinstalled.

Official sources only -- every download URL is checked against the vendor
allowlist below and the downloaded installer must carry a valid Authenticode
signature from that vendor before it is executed:

- NVIDIA: the driver catalogue endpoints on nvidia.com / geforce.com resolve
  the detected model to the current WHQL package on download.nvidia.com;
  installed with ``-s -noreboot`` (exit 0 = ok, 1 = ok, reboot required).
  NVIDIA publishes no winget driver package, and the NVIDIA App is not a
  driver, so neither is used as a substitute.
- AMD: the official Auto-Detect and Install tool (the minimal-setup web
  installer on drivers.amd.com).  AMD publishes no winget driver package
  (the previously used package id does not exist in winget-pkgs, so that
  path could only fail), and the installer file name is versioned, so the
  current download URL is resolved from AMD's official driver pages at
  install time instead of being hard-coded.  drivers.amd.com rejects
  downloads without an amd.com referrer, so the download sends one.  AMD
  documents no universal silent switch for this installer, so it runs with
  its own window (the user clicks Accept & Install there) and the driver
  state is re-probed afterwards; if it is still inadequate the result says
  so honestly instead of pretending the driver was installed.
- Intel: winget package ``Intel.IntelDriverAndSupportAssistant`` (Intel's
  official updater from intel.com).  Intel offers no stable direct
  latest-driver URL, so the assistant is installed and the driver state is
  re-probed; if it is still inadequate the result says so honestly instead
  of pretending the driver was installed.

The vendor installers require administrator rights, so Windows shows its
normal UAC prompt; nothing here bypasses or suppresses it.  A failed driver
install never silently fails the whole LAA install: ``ensure_gpu_drivers``
returns per-vendor results with the reason and the official download page,
and Setup continues with a clear warning (re-running Setup retries).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path
from typing import Any, Callable

try:
    from no_window import no_window_kwargs
except ImportError:  # package import (scripts.gpu_driver)
    from scripts.no_window import no_window_kwargs

# Minimum NVIDIA driver for CUDA 11.8 (the oldest supported torch wheel);
# nvidia-smi's reported CUDA ceiling is preferred when available.
MIN_NVIDIA_DRIVER = (520, 61)
MIN_NVIDIA_CUDA = (11, 8)
# AMD/Intel expose no CUDA-style ceiling and their CIM version numbers do not
# map to marketing versions, so adequacy uses the driver date: drivers older
# than 2023 predate current WDDM/DirectX baselines and are treated as outdated.
MIN_DRIVER_DATE = date(2023, 1, 1)
DRIVER_INSTALL_TIMEOUT_SECONDS = 1800
MAX_DRIVER_BYTES = 3 * 1024 * 1024 * 1024

VENDORS: dict[str, dict[str, Any]] = {
    "NVIDIA": {
        "official_url": "https://www.nvidia.com/en-us/drivers/",
        "winget_id": None,
        "signer": "NVIDIA",
        "download_hosts": ("nvidia.com", "geforce.com"),
    },
    "AMD": {
        "official_url": "https://www.amd.com/en/support/download/drivers.html",
        "winget_id": None,
        "signer": "Advanced Micro Devices",
        "download_hosts": ("amd.com",),
    },
    "Intel": {
        "official_url": "https://www.intel.com/content/www/us/en/download-center/home.html",
        "winget_id": "Intel.IntelDriverAndSupportAssistant",
        "signer": "Intel",
        "download_hosts": ("intel.com",),
    },
}
_PCI_VENDORS = {"10DE": "NVIDIA", "1002": "AMD", "1022": "AMD", "8086": "Intel"}
# Hyper-V / VMware / VirtualBox / QEMU display adapters are not physical GPUs.
_VIRTUAL_PCI_VENDORS = {"1414", "15AD", "80EE", "1234", "1B36"}


def classify_vendor(name: str = "", pnp_device_id: str = "") -> str | None:
    """Vendor from the PCI vendor id, falling back to the adapter name."""
    match = re.search(r"VEN_([0-9A-Fa-f]{4})", pnp_device_id or "")
    if match:
        pci_vendor = match.group(1).upper()
        if pci_vendor in _VIRTUAL_PCI_VENDORS:
            return None
        if pci_vendor in _PCI_VENDORS:
            return _PCI_VENDORS[pci_vendor]
    lowered = (name or "").lower()
    if "nvidia" in lowered or "geforce" in lowered or "quadro" in lowered:
        return "NVIDIA"
    if "amd" in lowered or "radeon" in lowered or "ati " in lowered:
        return "AMD"
    if "intel" in lowered:
        return "Intel"
    return None


def parse_display_adapters(payload: Any) -> list[dict[str, Any]]:
    """Normalize Win32_VideoController JSON into adapter dicts."""
    if isinstance(payload, dict):
        payload = [payload]
    adapters: list[dict[str, Any]] = []
    for item in payload if isinstance(payload, list) else []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("Name") or "Unknown display adapter")
        pnp = str(item.get("PNPDeviceID") or "")
        try:
            error_code = int(item.get("ConfigManagerErrorCode"))
        except (TypeError, ValueError):
            error_code = None
        driver_date = str(item.get("DriverDate") or "")[:10] or None
        adapters.append({
            "name": name,
            "vendor": classify_vendor(name, pnp),
            "pnp_device_id": pnp,
            "driver_version": str(item.get("DriverVersion") or "") or None,
            "driver_date": driver_date,
            "status": str(item.get("Status") or "") or None,
            "error_code": error_code,
        })
    return adapters


def probe_display_adapters(runner: Callable | None = None) -> list[dict[str, Any]]:
    """Best-effort Windows display-adapter probe (empty off Windows)."""
    if os.name != "nt" and runner is None:
        return []
    script = (
        "Get-CimInstance Win32_VideoController | Select-Object Name,"
        "PNPDeviceID,DriverVersion,Status,ConfigManagerErrorCode,"
        "@{Name='DriverDate';Expression={"
        "if ($_.DriverDate) { $_.DriverDate.ToString('yyyy-MM-dd') } else { $null }}}"
        " | ConvertTo-Json -Compress")
    run = runner or subprocess.run
    try:
        result = run(["powershell.exe", "-NoProfile", "-NonInteractive",
                      "-ExecutionPolicy", "Bypass", "-Command", script],
                     capture_output=True, text=True, encoding="utf-8",
                     errors="replace", timeout=20, check=False,
                     **no_window_kwargs())
    except (OSError, subprocess.SubprocessError):
        return []
    if result.returncode != 0 or not (result.stdout or "").strip():
        return []
    try:
        return parse_display_adapters(json.loads(result.stdout))
    except (json.JSONDecodeError, TypeError, ValueError):
        return []


def _parse_driver_date(value: Any) -> date | None:
    try:
        return date.fromisoformat(str(value)[:10])
    except (TypeError, ValueError):
        return None


def nvidia_marketing_version(cim_version: str | None) -> tuple[int, int] | None:
    """Map a CIM driver version (32.0.15.6636) to NVIDIA's (566, 36)."""
    parts = (cim_version or "").split(".")
    if len(parts) != 4 or not all(part.isdigit() for part in parts):
        return None
    digits = parts[2][-1:] + parts[3].zfill(4)
    if len(digits) < 5:
        return None
    return int(digits[:3]), int(digits[3:5])


def assess_adapter(adapter: dict[str, Any],
                   nvidia: dict[str, Any] | None = None) -> dict[str, Any]:
    """Classify one adapter's driver: ok / missing / broken / outdated."""
    vendor = adapter.get("vendor")
    name = str(adapter.get("name") or "")
    version = adapter.get("driver_version")
    error_code = adapter.get("error_code")
    result = {**adapter, "state": "ok", "reason": ""}
    if vendor not in VENDORS:
        result.update(state="not-physical", reason="非實體顯卡")
        return result
    if "basic display" in name.lower() or error_code == 28 \
            or not version or version in ("0.0.0.0", "0.0.0"):
        result.update(state="missing", reason="未安裝廠商驅動")
        return result
    if error_code not in (0, None):
        result.update(state="broken",
                      reason=f"裝置錯誤碼 {error_code}，驅動未正常運作")
        return result
    if vendor == "NVIDIA":
        nvidia = nvidia or {}
        cuda = nvidia.get("cuda_supported")
        if isinstance(cuda, str):
            parts = cuda.split(".")
            cuda = (int(parts[0]), int(parts[1])) if len(parts) == 2 \
                and all(p.isdigit() for p in parts) else None
        if nvidia.get("gpus") and cuda:
            if cuda < MIN_NVIDIA_CUDA:
                result.update(state="outdated",
                              reason=f"驅動僅支援 CUDA {cuda[0]}.{cuda[1]}，"
                                     f"低於最低需求 {MIN_NVIDIA_CUDA[0]}.{MIN_NVIDIA_CUDA[1]}")
            return result
        marketing = nvidia_marketing_version(version)
        if marketing and marketing < MIN_NVIDIA_DRIVER:
            result.update(state="outdated",
                          reason=f"驅動 {marketing[0]}.{marketing[1]:02d} 過舊，"
                                 f"最低需求 {MIN_NVIDIA_DRIVER[0]}.{MIN_NVIDIA_DRIVER[1]:02d}")
        elif not nvidia.get("gpus"):
            # A healthy NVIDIA driver always provides nvidia-smi; its
            # absence means the driver stack is incomplete.
            result.update(state="broken", reason="找不到 nvidia-smi，驅動不完整")
        return result
    driver_date = _parse_driver_date(adapter.get("driver_date"))
    if driver_date and driver_date < MIN_DRIVER_DATE:
        result.update(state="outdated",
                      reason=f"驅動日期 {driver_date.isoformat()} 過舊"
                             f"（{MIN_DRIVER_DATE.isoformat()} 之前）")
    return result


def assess_adapters(adapters: list[dict[str, Any]] | None,
                    nvidia: dict[str, Any] | None = None) -> dict[str, Any]:
    """Assess all adapters; synthesize an NVIDIA entry from nvidia-smi.

    CIM can be unavailable while nvidia-smi works (and vice versa), so a
    GPU reported by either source is assessed exactly once per vendor.
    """
    assessed = [assess_adapter(a, nvidia) for a in (adapters or [])]
    physical = [a for a in assessed if a["state"] != "not-physical"]
    nvidia = nvidia or {}
    if nvidia.get("gpus") and not any(a.get("vendor") == "NVIDIA" for a in physical):
        gpu = nvidia["gpus"][0]
        physical.append(assess_adapter({
            "name": gpu.get("name") or "NVIDIA GPU", "vendor": "NVIDIA",
            "pnp_device_id": "", "driver_version": nvidia.get("driver_version"),
            "driver_date": None, "status": None, "error_code": 0,
        }, nvidia))
    needs_install = [a for a in physical if a["state"] != "ok"]
    return {
        "adapters": physical,
        "needs_install": needs_install,
        "cpu_mode": not physical,
    }


def validate_official_url(vendor: str, url: str) -> bool:
    """True only for HTTPS URLs on the vendor's official domains."""
    info = VENDORS.get(vendor)
    if not info or not isinstance(url, str):
        return False
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    return any(host == suffix or host.endswith("." + suffix)
               for suffix in info["download_hosts"])


def winget_install_command(winget_executable: str | Path, vendor: str) -> list[str]:
    package_id = VENDORS[vendor]["winget_id"]
    if not package_id:
        raise ValueError(f"{vendor} 沒有官方 winget 驅動套件")
    return [str(winget_executable), "install", "--id", package_id,
            "--exact", "--source", "winget", "--silent",
            "--accept-package-agreements", "--accept-source-agreements",
            "--disable-interactivity"]


def verify_authenticode_signature(executable: str | Path, signer_keyword: str,
                                  runner: Callable | None = None) -> str:
    """Require a valid Authenticode signature from the named vendor."""
    path = str(Path(executable).resolve()).replace("'", "''")
    keyword = signer_keyword.replace("'", "''")
    script = (
        "$sig = Get-AuthenticodeSignature -LiteralPath '" + path + "'; "
        "if ($sig.Status -ne 'Valid') { exit 10 }; "
        "if ($sig.SignerCertificate.Subject -notmatch '" + keyword + "') { exit 11 }; "
        "Write-Output $sig.SignerCertificate.Subject")
    run = runner or subprocess.run
    result = run(["powershell.exe", "-NoProfile", "-NonInteractive",
                  "-Command", script],
                 capture_output=True, text=True, encoding="utf-8",
                 errors="replace", timeout=60, check=False,
                 **no_window_kwargs())
    if result.returncode != 0:
        raise RuntimeError(
            f"驅動安裝檔的 {signer_keyword} 數位簽章驗證失敗："
            + (result.stderr or result.stdout
               or f"exit code {result.returncode}")[-800:])
    return result.stdout.strip()


def download_official_installer(vendor: str, url: str, destination: Path,
                                opener: Callable | None = None) -> Path:
    """Stream a vendor installer to disk with size and PE checks."""
    if not validate_official_url(vendor, url):
        raise RuntimeError(f"拒絕非 {vendor} 官方來源的下載網址：{url}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    # drivers.amd.com serves an Access Denied page unless the request
    # carries an amd.com referrer; the vendor's official page is the honest
    # referrer for every vendor download.
    request = urllib.request.Request(url, headers={
        "User-Agent": "LocalAI-Agent-Setup/1.0",
        "Referer": VENDORS[vendor]["official_url"],
    })
    open_url = opener or urllib.request.urlopen
    try:
        with open_url(request, timeout=120) as response:
            final_url = response.geturl() if hasattr(response, "geturl") else url
            if not validate_official_url(vendor, final_url):
                raise RuntimeError(f"下載被重新導向非官方來源：{final_url}")
            total = 0
            with temporary.open("wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_DRIVER_BYTES:
                        raise RuntimeError("驅動安裝檔超出安全大小上限。")
                    output.write(chunk)
                output.flush()
                os.fsync(output.fileno())
        if total < 1024 * 1024:
            raise RuntimeError("驅動安裝檔過小或下載不完整。")
        with temporary.open("rb") as source:
            if source.read(2) != b"MZ":
                raise RuntimeError("下載內容不是 Windows 執行檔。")
        temporary.replace(destination)
        return destination
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


# --- NVIDIA catalogue resolution (official nvidia.com / geforce.com) ---

NVIDIA_LOOKUP_URL = "https://www.nvidia.com/Download/API/lookupValueSearch.aspx"
NVIDIA_DRIVER_SERVICE_URL = (
    "https://gfwsl.geforce.com/services_toolkit/services/com/nvidia/services/"
    "AjaxDriverService.php")


def _fetch_text(url: str, opener: Callable | None = None,
                vendor: str = "NVIDIA") -> str:
    if not validate_official_url(vendor, url):
        raise RuntimeError(f"拒絕非 {vendor} 官方來源的網址：{url}")
    request = urllib.request.Request(url, headers={
        "User-Agent": "LocalAI-Agent-Setup/1.0",
        "Referer": VENDORS[vendor]["official_url"],
    })
    open_url = opener or urllib.request.urlopen
    with open_url(request, timeout=30) as response:
        return response.read().decode("utf-8", "replace")


def parse_lookup_values(text: str) -> list[dict[str, str]]:
    """Parse lookupValueSearch XML (or JSON) into [{name, value}]."""
    values: list[dict[str, str]] = []
    try:
        root = ET.fromstring(text or "")
        for node in root.iter():
            name = node.findtext("Name")
            value = node.findtext("Value")
            if name and value:
                values.append({"name": name.strip(), "value": value.strip()})
        if values:
            return values
    except ET.ParseError:
        pass
    try:
        payload = json.loads(text or "")
    except (json.JSONDecodeError, TypeError):
        return values
    items = payload if isinstance(payload, list) else payload.get("LookupValues", [])
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and item.get("Name") and item.get("Value") is not None:
            values.append({"name": str(item["Name"]), "value": str(item["Value"])})
    return values


def _normalize_gpu_name(name: str) -> str:
    lowered = re.sub(r"[^a-z0-9]+", " ", (name or "").lower())
    tokens = [t for t in lowered.split()
              if t not in {"nvidia", "geforce", "gpu", "graphics", "tm", "r"}]
    return " ".join(tokens)


def match_catalogue_product(gpu_name: str,
                            products: list[dict[str, str]]) -> dict[str, str] | None:
    """Best catalogue product for a detected GPU name (model digits must match)."""
    target = _normalize_gpu_name(gpu_name)
    target_tokens = set(target.split())
    target_models = {t for t in target_tokens if any(c.isdigit() for c in t)}
    best, best_score = None, 0.0
    for product in products:
        candidate = _normalize_gpu_name(product.get("name", ""))
        if candidate == target and candidate:
            return product
        tokens = set(candidate.split())
        models = {t for t in tokens if any(c.isdigit() for c in t)}
        if not target_models or not target_models.issubset(models):
            continue
        score = len(target_tokens & tokens) / max(len(target_tokens | tokens), 1)
        if score > best_score:
            best, best_score = product, score
    return best if best_score >= 0.5 else None


def resolve_nvidia_driver(gpu_name: str,
                          opener: Callable | None = None) -> dict[str, str]:
    """Resolve the current WHQL driver package for a detected NVIDIA GPU.

    Walks NVIDIA's own catalogue (product type -> series -> product) so no
    psid/pfid table is hard-coded; raises RuntimeError when the model cannot
    be matched, leaving the caller to report the official download page.
    """
    def lookup(type_id: int, parent_id: str | None = None) -> list[dict[str, str]]:
        query = {"TypeID": type_id}
        if parent_id is not None:
            query["ParentID"] = parent_id
        url = NVIDIA_LOOKUP_URL + "?" + urllib.parse.urlencode(query)
        return parse_lookup_values(_fetch_text(url, opener))

    product = None
    series_id = None
    for product_type in lookup(1):
        if not re.search(r"geforce|rtx|quadro|titan", product_type["name"], re.I):
            continue
        for series in lookup(2, product_type["value"]):
            matched = match_catalogue_product(gpu_name, lookup(3, series["value"]))
            if matched:
                product, series_id = matched, series["value"]
                break
        if product:
            break
    if not product:
        raise RuntimeError(f"NVIDIA 官方目錄找不到型號：{gpu_name}")
    query = urllib.parse.urlencode({
        "func": "DriverManualLookup", "psid": series_id, "pfid": product["value"],
        "osID": 57, "languageCode": 1033, "beta": 0, "isWHQL": 1,
        "dltype": -1, "dch": 1, "upCRD": 0, "qnf": 0, "ctk": "null",
        "sort1": 0, "numberOfResults": 1,
    })
    payload = json.loads(_fetch_text(f"{NVIDIA_DRIVER_SERVICE_URL}?{query}", opener))
    entries = payload.get("IDS") or []
    info = (entries[0].get("downloadInfo") or {}) if entries else {}
    url = str(info.get("DownloadURL") or "")
    if not validate_official_url("NVIDIA", url):
        raise RuntimeError("NVIDIA 官方目錄未回傳可用的官方下載網址。")
    return {"version": str(info.get("Version") or ""), "url": url,
            "product": product["name"]}


# --- AMD Auto-Detect resolution (official amd.com driver pages) ---
#
# Verified 2026-12-19 against amd.com: the official driver pages list
# "Auto-Detect and Install" (46 MB, released 2026-12-16) for Radeon
# discrete/mobile graphics and AMD processors with Radeon graphics.  The
# tool itself is the versioned minimal-setup web installer on
# drivers.amd.com (e.g. amd-software-adrenalin-edition-<version>-
# minimalsetup-<date>_web.exe), so the current URL is read from the
# official pages below rather than hard-coded.  The generic drivers page
# is tried first; a current product page that lists the same tool is the
# fallback if the generic page carries no direct link.
AMD_AUTODETECT_PAGES = (
    "https://www.amd.com/en/support/download/drivers.html",
    "https://www.amd.com/en/support/downloads/drivers.html/graphics/"
    "radeon-rx/radeon-rx-7000-series/amd-radeon-rx-7900-xt.html",
)
_AMD_MINIMALSETUP_RE = re.compile(
    r"https://drivers\.amd\.com/[^\s\"'<>]+?minimalsetup[^\s\"'<>]*?\.exe",
    re.IGNORECASE)


def _amd_installer_version(url: str) -> tuple[int, ...]:
    match = re.search(r"adrenalin-edition-(\d+(?:\.\d+)+)-minimalsetup",
                      url, re.IGNORECASE)
    if not match:
        return ()
    return tuple(int(part) for part in match.group(1).split("."))


def parse_amd_autodetect_url(html: str) -> str | None:
    """Newest official Auto-Detect (minimal-setup) URL in an AMD page."""
    candidates = []
    for url in _AMD_MINIMALSETUP_RE.findall((html or "").replace("\\/", "/")):
        url = url.rstrip(").,;")
        if validate_official_url("AMD", url):
            candidates.append(url)
    if not candidates:
        return None
    # Prefer WHQL builds, then the highest Adrenalin version.
    return max(candidates,
               key=lambda u: ("/whql/" in u.lower(), _amd_installer_version(u)))


def resolve_amd_autodetect_installer(
        opener: Callable | None = None) -> dict[str, str]:
    """Resolve the current AMD Auto-Detect installer from amd.com.

    Raises RuntimeError when no official page yields a download URL,
    leaving the caller to report the official download page.
    """
    errors = []
    for page in AMD_AUTODETECT_PAGES:
        try:
            url = parse_amd_autodetect_url(
                _fetch_text(page, opener, vendor="AMD"))
        except Exception as exc:  # offline / page moved: try the next page
            errors.append(str(exc))
            continue
        if url:
            version = ".".join(str(p) for p in _amd_installer_version(url))
            return {"version": version, "url": url}
    detail = f"（{errors[-1]}）" if errors else ""
    raise RuntimeError(
        f"AMD 官方頁面未提供 Auto-Detect 安裝程式下載連結{detail}。")


def _default_nvidia_probe() -> dict[str, Any]:
    try:
        from environment_preflight import probe_nvidia
    except ImportError:
        from scripts.environment_preflight import probe_nvidia
    return probe_nvidia()


def ensure_gpu_drivers(
    winget_executable: str | Path | None = None,
    *,
    output_callback: Callable[[str], None] | None = None,
    download_dir: str | Path | None = None,
    probe_adapters: Callable[[], list[dict[str, Any]]] | None = None,
    probe_nvidia: Callable[[], dict[str, Any]] | None = None,
    runner: Callable | None = None,
    downloader: Callable[..., Path] | None = None,
    verifier: Callable[..., str] | None = None,
    nvidia_resolver: Callable[[str], dict[str, str]] | None = None,
    amd_resolver: Callable[[], dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Install official drivers for every GPU that needs one.

    Never raises for driver problems: each vendor result carries ``ok``,
    ``status``, ``reason`` and the official download page so Setup can warn
    clearly and continue; re-running Setup retries a failed driver.
    """
    log = output_callback or (lambda _line: None)
    run = runner or subprocess.run
    probe_adapters = probe_adapters or probe_display_adapters
    probe_nvidia = probe_nvidia or _default_nvidia_probe

    def assess_now() -> dict[str, Any]:
        return assess_adapters(probe_adapters(), probe_nvidia())

    assessment = assess_now()
    if assessment["cpu_mode"]:
        log("未偵測到實體顯卡，跳過驅動安裝（CPU 模式）。")
        return {"status": "skipped-cpu", "cpu_mode": True, "results": [],
                "adapters": []}
    if not assessment["needs_install"]:
        names = "、".join(a["name"] for a in assessment["adapters"])
        log(f"顯卡驅動已就緒，不重裝：{names}。")
        return {"status": "already-installed", "cpu_mode": False,
                "results": [], "adapters": assessment["adapters"]}

    winget = winget_executable or shutil.which("winget")
    results: list[dict[str, Any]] = []
    seen_vendors: set[str] = set()
    for adapter in assessment["needs_install"]:
        vendor = adapter["vendor"]
        if vendor in seen_vendors:
            continue
        seen_vendors.add(vendor)
        official_url = VENDORS[vendor]["official_url"]
        result: dict[str, Any] = {
            "vendor": vendor, "gpu": adapter["name"],
            "state_before": adapter["state"], "ok": False,
            "status": "failed", "reason": "", "official_url": official_url,
            "retryable": True,
        }
        log(f"偵測到 {adapter['name']}：{adapter['reason']}，"
            f"正在安裝 {vendor} 官方驅動（系統可能跳出管理員確認）…")
        try:
            reboot_required = False
            if vendor == "NVIDIA":
                resolver = nvidia_resolver or resolve_nvidia_driver
                package = resolver(adapter["name"])
                if not validate_official_url(vendor, package["url"]):
                    raise RuntimeError(
                        f"拒絕非 NVIDIA 官方來源的下載網址：{package['url']}")
                root = Path(download_dir) if download_dir else \
                    Path(tempfile.gettempdir()) / "Kaptia" / "gpu-drivers"
                filename = Path(urllib.parse.urlparse(package["url"]).path).name \
                    or "nvidia-driver.exe"
                download = downloader or download_official_installer
                installer = download(vendor, package["url"], root / filename)
                verify = verifier or verify_authenticode_signature
                verify(installer, VENDORS[vendor]["signer"])
                completed = run([str(installer), "-s", "-noreboot"],
                                capture_output=True, text=True, encoding="utf-8",
                                errors="replace",
                                timeout=DRIVER_INSTALL_TIMEOUT_SECONDS,
                                check=False, **no_window_kwargs())
                if completed.returncode not in (0, 1):
                    raise RuntimeError(
                        f"NVIDIA 驅動安裝失敗（exit code {completed.returncode}）。"
                        + ((completed.stderr or completed.stdout or "").strip()[-600:]))
                reboot_required = completed.returncode == 1
                result["driver_version"] = package.get("version") or None
            elif vendor == "AMD":
                resolver = amd_resolver or resolve_amd_autodetect_installer
                package = resolver()
                if not validate_official_url(vendor, package["url"]):
                    raise RuntimeError(
                        f"拒絕非 AMD 官方來源的下載網址：{package['url']}")
                root = Path(download_dir) if download_dir else \
                    Path(tempfile.gettempdir()) / "Kaptia" / "gpu-drivers"
                filename = Path(urllib.parse.urlparse(package["url"]).path).name \
                    or "amd-autodetect.exe"
                download = downloader or download_official_installer
                installer = download(vendor, package["url"], root / filename)
                # Fail closed: never execute an installer whose Authenticode
                # signature is not valid and issued to AMD.
                verify = verifier or verify_authenticode_signature
                verify(installer, VENDORS[vendor]["signer"])
                # AMD documents no universal silent switch for the
                # Auto-Detect installer, so it keeps its own window; the
                # user confirms the install there.
                log("AMD 官方 Auto-Detect 安裝程式即將開啟，"
                    "請在 AMD 視窗中完成安裝（Accept & Install）。")
                completed = run([str(installer)],
                                capture_output=True, text=True, encoding="utf-8",
                                errors="replace",
                                timeout=DRIVER_INSTALL_TIMEOUT_SECONDS,
                                check=False, **no_window_kwargs())
                if completed.returncode not in (0, 3010):
                    raise RuntimeError(
                        f"AMD Auto-Detect 安裝程式失敗"
                        f"（exit code {completed.returncode}）。"
                        + ((completed.stderr or completed.stdout or "").strip()[-600:]))
                reboot_required = completed.returncode == 3010
                result["driver_version"] = package.get("version") or None
            else:
                if not winget:
                    raise RuntimeError(
                        f"找不到 winget，無法自動安裝 {vendor} 官方驅動工具。")
                completed = run(winget_install_command(winget, vendor),
                                capture_output=True, text=True, encoding="utf-8",
                                errors="replace",
                                timeout=DRIVER_INSTALL_TIMEOUT_SECONDS,
                                check=False, **no_window_kwargs())
                output = "\n".join(part for part in
                                   (completed.stdout, completed.stderr) if part)
                for line in output.splitlines():
                    if line.strip():
                        log(line.rstrip())
                if completed.returncode not in (0, 3010):
                    raise RuntimeError(
                        f"winget 安裝 {vendor} 官方驅動工具失敗"
                        f"（exit code {completed.returncode}）。")
                reboot_required = completed.returncode == 3010
            after = assess_now()
            still = [a for a in after["needs_install"] if a["vendor"] == vendor]
            if not still:
                result.update(ok=True, status="installed", retryable=False,
                              reason="驅動已安裝並通過複查。"
                              + ("重新啟動後完全生效。" if reboot_required else ""))
            elif reboot_required:
                result.update(ok=True, status="installed-pending-reboot",
                              retryable=False,
                              reason="驅動已安裝，重新啟動 Windows 後生效；"
                                     "複查將在重開後確認。")
            elif vendor == "AMD":
                result.update(
                    status="installer-ran-unverified",
                    reason="AMD Auto-Detect 安裝程式已結束，但複查仍顯示"
                           f"「{still[0]['reason']}」；若 AMD 視窗尚未完成安裝，"
                           "請完成後重新啟動並重新執行 Setup，"
                           f"或至官方頁面下載：{official_url}")
            elif vendor == "Intel":
                result.update(
                    status="updater-installed-pending",
                    reason="Intel 官方驅動工具已安裝，但驅動尚未更新完成；"
                           "請開啟 Intel Driver & Support Assistant 完成更新，"
                           f"或至官方頁面下載：{official_url}")
            else:
                result.update(
                    status="installed-unverified",
                    reason=f"{vendor} 驅動安裝程式已結束，但複查仍顯示"
                           f"「{still[0]['reason']}」；請重新啟動後重新執行 Setup，"
                           f"或至官方頁面下載：{official_url}")
        except subprocess.TimeoutExpired:
            result["reason"] = (f"{vendor} 驅動安裝逾時（30 分鐘）；"
                                f"官方下載頁面：{official_url}")
        except Exception as exc:  # report, never block the LAA install
            result["reason"] = f"{exc} 官方下載頁面：{official_url}"
        if result["ok"]:
            log(f"{vendor} 驅動：{result['reason']}")
        else:
            log(f"警告：{vendor} 驅動未完成（{adapter['name']}）：{result['reason']}"
                " LAA 將繼續安裝，可重新執行 Setup 重試。")
        results.append(result)
    status = "installed" if all(r["ok"] for r in results) else "partial-failure"
    return {"status": status, "cpu_mode": False, "results": results,
            "adapters": assessment["adapters"]}
