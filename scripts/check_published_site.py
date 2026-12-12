"""Post-deployment smoke checks for the public Local AI Agent Pages shell."""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen


USER_AGENT = "Local-AI-Agent-Pages-SmokeCheck/1.1"
TIMEOUT_SECONDS = 15
ATTEMPTS = 6
RETRY_DELAY_SECONDS = 5
ICON_VERSION = "20261212-1"


def _normalise_base(raw_url: str) -> tuple[str, str]:
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise ValueError("部署網址不可為空")
    parts = urlsplit(raw_url.strip())
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
        raise ValueError("部署網址必須是有效的 HTTPS URL")
    if parts.query or parts.fragment:
        raise ValueError("部署網址不可帶 query 或 fragment")
    host = parts.hostname.lower()
    path = parts.path.rstrip("/") + "/"
    base = urlunsplit((parts.scheme, parts.netloc, path, "", ""))
    return base, host


def _fetch(url: str, expected_host: str) -> tuple[bytes, str]:
    request = Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Cache-Control": "no-cache",
            "Accept": "*/*",
        },
    )
    with urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        final = urlsplit(response.geturl())
        if final.scheme != "https" or not final.hostname or final.hostname.lower() != expected_host:
            raise RuntimeError(f"不允許的跨網域或降級重新導向：{response.geturl()}")
        status = getattr(response, "status", 200)
        if status != 200:
            raise RuntimeError(f"HTTP 狀態不是 200：{status}（{url}）")
        return response.read(), response.headers.get("Content-Type", "")


def _require_content_type(actual: str, accepted: tuple[str, ...], label: str) -> None:
    value = (actual or "").lower()
    if not any(token in value for token in accepted):
        raise RuntimeError(f"{label} Content-Type 不符合預期：{actual}")


def verify_deployed_site(raw_url: str) -> dict[str, str]:
    """Fetch all public shell assets and reject stale identity or cross-host redirects."""
    base, host = _normalise_base(raw_url)
    icon_ico_url = base + f"favicon.ico?v={ICON_VERSION}"
    icon_png_url = base + f"assets/favicon-32.png?v={ICON_VERSION}"
    icon_svg_url = base + f"assets/favicon.svg?v={ICON_VERSION}"
    checks = {
        "html": base,
        "model_catalog": base + "models.html",
        "service_worker": base + "sw.js",
        "manifest": base + "manifest.webmanifest",
        "releases": base + "releases.json",
        "favicon_ico": icon_ico_url,
        "favicon_png": icon_png_url,
        "favicon_svg": icon_svg_url,
        "installer": base + "downloads/Kaptia-Setup.exe",
        "installer_checksum": base + "downloads/Kaptia-Setup.exe.sha256",
    }
    last_error: Exception | None = None
    for attempt in range(1, ATTEMPTS + 1):
        try:
            results: dict[str, str] = {}

            html, html_type = _fetch(checks["html"], host)
            html_text = html.decode("utf-8", errors="replace")
            _require_content_type(html_type, ("html",), "首頁")
            if "<title>Local AI Agent" not in html_text or 'id="releaseList"' not in html_text:
                raise RuntimeError("首頁缺少 Local AI Agent 標題或版本公告區塊")
            if 'id="setupDialog"' not in html_text:
                raise RuntimeError("首頁缺少 Setup 相容性檢查視窗")
            required_locales = (
                "zh-TW", "zh-CN", "en", "ja", "ko", "fr", "de", "es",
                "pt-BR", "it", "ru", "ar", "th", "vi", "id",
            )
            if not all(f'value="{locale}"' in html_text for locale in required_locales):
                raise RuntimeError("首頁缺少完整 15 語言選擇器")
            icon_refs = (
                f"./favicon.ico?v={ICON_VERSION}",
                f"./assets/favicon-32.png?v={ICON_VERSION}",
                f"./assets/favicon.svg?v={ICON_VERSION}",
            )
            if not all(icon_ref in html_text for icon_ref in icon_refs):
                raise RuntimeError("首頁缺少 ICO、PNG 或 SVG favicon 參照")
            results["html"] = "200 + LAA shell, Setup dialog, 15 locales and 3 favicon references"

            catalog_bytes, catalog_type = _fetch(checks["model_catalog"], host)
            catalog_text = catalog_bytes.decode("utf-8", errors="replace")
            _require_content_type(catalog_type, ("html",), "模型目錄")
            if "<title>Local AI Agent" not in catalog_text:
                raise RuntimeError("模型目錄頁缺少 Local AI Agent 標題")
            for marker in ("Supported model catalog", "AutoModelForCausalLM", "tokenizer.json"):
                if marker not in catalog_text:
                    raise RuntimeError(f"模型目錄頁缺少必要相容性標記：{marker}")
            if not all(icon_ref in catalog_text for icon_ref in icon_refs):
                raise RuntimeError("模型目錄頁缺少 ICO、PNG 或 SVG favicon 參照")
            results["model_catalog"] = "200 + LAA identity and runtime/artifact compatibility markers"

            sw_bytes, sw_type = _fetch(checks["service_worker"], host)
            sw_text = sw_bytes.decode("utf-8", errors="replace")
            _require_content_type(sw_type, ("javascript", "ecmascript", "text/plain"), "Service Worker")
            if 'const CACHE = "kaptia-pages-v21"' not in sw_text or "NAVIGATION_TIMEOUT_MS" not in sw_text:
                raise RuntimeError("Service Worker 版本或逾時保護標記不符預期")
            results["service_worker"] = "200 + v21 cache, timeout and offline fallback markers"

            manifest_bytes, manifest_type = _fetch(checks["manifest"], host)
            _require_content_type(manifest_type, ("json", "manifest", "text/plain"), "Web manifest")
            manifest = json.loads(manifest_bytes.decode("utf-8"))
            if not isinstance(manifest, dict):
                raise RuntimeError("Web manifest JSON 格式不正確")
            if not str(manifest.get("name", "")).lower().startswith("local ai agent") or manifest.get("short_name") != "LAA":
                raise RuntimeError("Web manifest 品牌名稱或短名稱不是 Local AI Agent / LAA")
            manifest_icons = manifest.get("icons")
            if not isinstance(manifest_icons, list):
                raise RuntimeError("Web manifest 缺少 icons 陣列")
            required_icon_entries = {
                (f"./assets/favicon-32.png?v={ICON_VERSION}", "image/png", "32x32"),
                (f"./assets/favicon.svg?v={ICON_VERSION}", "image/svg+xml", "any"),
            }
            actual_icon_entries = {
                (item.get("src"), item.get("type"), item.get("sizes"))
                for item in manifest_icons if isinstance(item, dict)
            }
            if not required_icon_entries.issubset(actual_icon_entries):
                raise RuntimeError("Web manifest 缺少版本化 PNG / SVG 圖標")
            results["manifest"] = "200 + LAA name, short name and versioned PNG/SVG icons"

            release_bytes, release_type = _fetch(checks["releases"], host)
            _require_content_type(release_type, ("json", "text/plain"), "版本資訊")
            release_data = json.loads(release_bytes.decode("utf-8"))
            if not isinstance(release_data, dict) or not isinstance(release_data.get("releases"), list):
                raise RuntimeError("版本資訊 JSON 格式不符預期")
            if release_data.get("downloadReady") is not True or not release_data["releases"]:
                raise RuntimeError("版本資訊沒有可下載的已發布版本")
            latest_tag = str(release_data["releases"][0].get("tag_name", ""))
            installer_meta = release_data.get("installer")
            if not isinstance(installer_meta, dict):
                raise RuntimeError("版本資訊缺少安裝檔完整性 metadata")
            if installer_meta.get("file_name") != "Kaptia-Setup.exe":
                raise RuntimeError("安裝檔 metadata 的檔名不符預期")
            if installer_meta.get("tag_name") != latest_tag or not latest_tag:
                raise RuntimeError("安裝檔版本標籤與最新發布版本不一致")
            expected_size = int(installer_meta.get("size_bytes", 0))
            if expected_size < 1024:
                raise RuntimeError("安裝檔 metadata 大小不合理")
            expected_sha256 = str(installer_meta.get("sha256", "")).lower()
            if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
                raise RuntimeError("版本資訊缺少有效的安裝檔 SHA-256")
            results["releases"] = "200 + latest release, version, size and SHA-256 metadata are present"

            ico_bytes, ico_type = _fetch(checks["favicon_ico"], host)
            if len(ico_bytes) < 22 or ico_bytes[:4] != bytes((0, 0, 1, 0)):
                raise RuntimeError("Published favicon.ico 缺失或 ICO 簽章無效")
            _require_content_type(ico_type, ("image/x-icon", "image/vnd.microsoft.icon", "application/octet-stream"), "ICO favicon")
            results["favicon_ico"] = f"200 + valid ICO ({len(ico_bytes)} bytes)"

            png_bytes, png_type = _fetch(checks["favicon_png"], host)
            png_signature = bytes((137, 80, 78, 71, 13, 10, 26, 10))
            if len(png_bytes) < 32 or not png_bytes.startswith(png_signature):
                raise RuntimeError("Published favicon PNG 缺失或 PNG 簽章無效")
            _require_content_type(png_type, ("image/png",), "PNG favicon")
            results["favicon_png"] = f"200 + valid PNG ({len(png_bytes)} bytes)"

            svg_bytes, svg_type = _fetch(checks["favicon_svg"], host)
            try:
                svg_root = ET.fromstring(svg_bytes)
            except ET.ParseError as exc:
                raise RuntimeError(f"Published favicon SVG XML 無效：{exc}") from exc
            if svg_root.tag.split("}")[-1] != "svg":
                raise RuntimeError("Published favicon SVG 根元素不是 svg")
            _require_content_type(svg_type, ("image/svg+xml",), "SVG favicon")
            results["favicon_svg"] = f"200 + valid SVG ({len(svg_bytes)} bytes)"

            checksum_bytes, checksum_type = _fetch(checks["installer_checksum"], host)
            _require_content_type(checksum_type, ("text/plain", "application/octet-stream"), "安裝檔 checksum")
            checksum_text = checksum_bytes.decode("ascii", errors="replace")
            checksum_match = re.fullmatch(
                r"\\s*([0-9a-fA-F]{64})\\s+\\*?Kaptia-Setup\\.exe\\s*",
                checksum_text,
            )
            if not checksum_match:
                raise RuntimeError("官網安裝檔 checksum sidecar 格式無效")
            if checksum_match.group(1).lower() != expected_sha256:
                raise RuntimeError("checksum sidecar 與 releases.json 的 SHA-256 不一致")
            results["installer_checksum"] = "200 + sidecar checksum matches release metadata"

            installer_bytes, _ = _fetch(checks["installer"], host)
            if len(installer_bytes) < 1024 or not installer_bytes.startswith(b"MZ"):
                raise RuntimeError("官網安裝檔缺失、過小或不是 Windows PE 檔案")
            if len(installer_bytes) != expected_size:
                raise RuntimeError("官網安裝檔實際大小與 releases.json 不一致")
            actual_sha256 = hashlib.sha256(installer_bytes).hexdigest()
            if actual_sha256 != expected_sha256:
                raise RuntimeError("官網安裝檔 SHA-256 與 releases.json 不一致")
            results["installer"] = f"200 + Windows PE, size and SHA-256 verified ({len(installer_bytes)} bytes)"
            return results

        except (HTTPError, URLError, TimeoutError, OSError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt < ATTEMPTS:
                print(f"[Pages smoke check] Attempt {attempt}/{ATTEMPTS} failed: {type(exc).__name__}: {exc}")
                time.sleep(RETRY_DELAY_SECONDS)
    raise RuntimeError(
        f"部署後網站健康檢查失敗（{ATTEMPTS} 次有限嘗試）："
        f"{type(last_error).__name__}: {last_error}"
    ) from last_error


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: python scripts/check_published_site.py <https-page-url>", file=sys.stderr)
        return 2
    try:
        result = verify_deployed_site(sys.argv[1])
    except Exception as exc:
        print(f"[FAIL] Local AI Agent Pages not healthy: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    for name, status in result.items():
        print(f"[PASS] {name}: {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
