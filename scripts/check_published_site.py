"""Post-deployment smoke checks for the public Local AI Agent Pages shell."""
from __future__ import annotations

import json
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen


USER_AGENT = "Local-AI-Agent-Pages-SmokeCheck/1.0"
TIMEOUT_SECONDS = 15
ATTEMPTS = 6
RETRY_DELAY_SECONDS = 5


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
            raise RuntimeError(
                f"不允許的跨網域或降級重新導向：{response.geturl()}"
            )
        status = getattr(response, "status", 200)
        if status != 200:
            raise RuntimeError(f"HTTP 狀態不是 200：{status}（{url}）")
        return response.read(), response.headers.get("Content-Type", "")


def verify_deployed_site(raw_url: str) -> dict[str, str]:
    """Fetch the HTML shell and its core public assets; refuse cross-host redirects."""
    base, host = _normalise_base(raw_url)
    checks = {
        "html": (base, "text/html"),
        "model_catalog": (base + "models.html", "text/html"),
        "service_worker": (base + "sw.js", "javascript"),
        "manifest": (base + "manifest.webmanifest", "json"),
        "releases": (base + "releases.json", "json"),
        "installer": (base + "downloads/Kaptia-Setup.exe", "binary"),
        "favicon_ico": (base + "favicon.ico?v=20261206-2", "binary"),
        "favicon_png": (base + "assets/favicon-32.png?v=20261206-2", "binary"),
        "favicon_svg": (base + "assets/favicon.svg?v=20261206-2", "svg"),
    }
    last_error: Exception | None = None
    for attempt in range(1, ATTEMPTS + 1):
        try:
            results: dict[str, str] = {}
            html, html_type = _fetch(checks["html"][0], host)
            html_text = html.decode("utf-8", errors="replace")
            if not any(name in html_text for name in ("Local AI Agent", "Local AI")) or 'id="releaseList"' not in html_text:
                raise RuntimeError("部署後 HTML 缺少預期產品標題或版本公告區塊")
            if not all(f'value="{locale}"' in html_text for locale in ("zh-TW", "zh-CN", "en", "ja", "ko")) or 'id="setupDialog"' not in html_text:
                raise RuntimeError("部署後 HTML 缺少五語言 Setup 選擇器或下載檢查視窗")
            if "html" not in html_type.lower():
                raise RuntimeError(f"HTML Content-Type 不符合預期：{html_type}")
            for icon_path in ("./favicon.ico?v=20261206-2", "./assets/favicon-32.png?v=20261206-2", "./assets/favicon.svg?v=20261206-2"):
                if icon_path not in html_text:
                    raise RuntimeError(f"HTML shell missing favicon reference: {icon_path}")
            results["html"] = "200 + expected shell markers + favicon references"

            catalog_bytes, catalog_type = _fetch(checks["model_catalog"][0], host)
            catalog_text = catalog_bytes.decode("utf-8", errors="replace")
            if "Supported model catalog" not in catalog_text or "AutoModelForCausalLM" not in catalog_text or "tokenizer.json" not in catalog_text:
                raise RuntimeError("Published model catalog is missing verified runtime/artifact compatibility markers")
            if "html" not in catalog_type.lower():
                raise RuntimeError(f"Model catalog Content-Type does not match HTML: {catalog_type}")
            results["model_catalog"] = "200 + supported runtime and artifact compatibility markers"

            sw_bytes, sw_type = _fetch(checks["service_worker"][0], host)
            sw_text = sw_bytes.decode("utf-8", errors="replace")
            if "kaptia-pages-v20" not in sw_text or "NAVIGATION_TIMEOUT_MS" not in sw_text:
                raise RuntimeError("Service Worker 版本或逾時保護標記不符預期")
            if "javascript" not in sw_type.lower() and "ecmascript" not in sw_type.lower() and "text/plain" not in sw_type.lower():
                raise RuntimeError(f"Service Worker Content-Type 不符合預期：{sw_type}")
            results["service_worker"] = "200 + expected cache/timeout markers"

            manifest_bytes, manifest_type = _fetch(checks["manifest"][0], host)
            manifest = json.loads(manifest_bytes.decode("utf-8"))
            if not isinstance(manifest, dict) or not (str(manifest.get("name", "")).lower().startswith("local ai") or manifest.get("short_name") == "Local AI"):
                raise RuntimeError("Web manifest JSON 格式或產品名稱不符預期")
            if "json" not in manifest_type.lower() and "manifest" not in manifest_type.lower() and "text/plain" not in manifest_type.lower():
                raise RuntimeError(f"Manifest Content-Type 不符合預期：{manifest_type}")
            manifest_icons = manifest.get("icons", [])
            if not isinstance(manifest_icons, list) or not any(isinstance(icon, dict) and icon.get("src") == "./assets/favicon-32.png?v=20261206-2" and icon.get("type") == "image/png" and icon.get("sizes") == "32x32" for icon in manifest_icons):
                raise RuntimeError("Web manifest missing PNG favicon entry")
            results["manifest"] = "200 + valid JSON/name + PNG icon entry"

            release_bytes, release_type = _fetch(checks["releases"][0], host)
            release_data = json.loads(release_bytes.decode("utf-8"))
            if not isinstance(release_data, dict) or not isinstance(release_data.get("releases"), list):
                raise RuntimeError("版本資訊 JSON 格式不符預期")
            if release_data.get("downloadReady") is not True:
                raise RuntimeError("版本資訊未標記安裝程式可下載")
            if not release_data["releases"]:
                raise RuntimeError("版本資訊沒有已發布版本")
            if "json" not in release_type.lower() and "text/plain" not in release_type.lower():
                raise RuntimeError(f"版本資訊 Content-Type 不符合預期：{release_type}")

            latest_tag = str(release_data["releases"][0].get("tag_name", ""))
            installer_meta = release_data.get("installer")
            if not isinstance(installer_meta, dict):
                raise RuntimeError("版本資訊缺少安裝檔完整性 metadata")
            if installer_meta.get("file_name") != "Kaptia-Setup.exe":
                raise RuntimeError("安裝檔 metadata 的檔名不符預期")
            if installer_meta.get("tag_name") != latest_tag or not latest_tag:
                raise RuntimeError("安裝檔版本標籤與最新發布版本不一致")
            results["releases"] = "200 + same-origin release metadata and installer version match"

            ico_bytes, _ = _fetch(checks["favicon_ico"][0], host)
            if len(ico_bytes) < 22 or ico_bytes[:4] != bytes((0,0,1,0)):
                raise RuntimeError("Published favicon.ico is missing or has invalid ICO signature")
            results["favicon_ico"] = f"200 + valid ICO ({len(ico_bytes)} bytes)"

            png_bytes, png_type = _fetch(checks["favicon_png"][0], host)
            if len(png_bytes) < 32 or not png_bytes.startswith(bytes((137,80,78,71,13,10,26,10))) or "image/png" not in png_type.lower():
                raise RuntimeError(f"Published favicon PNG is missing, invalid, or wrong MIME ({png_type})")
            results["favicon_png"] = f"200 + valid PNG ({len(png_bytes)} bytes)"

            svg_bytes, svg_type = _fetch(checks["favicon_svg"][0], host)
            svg_text = svg_bytes.decode("utf-8", errors="replace")
            if "<svg" not in svg_text or "image/svg+xml" not in svg_type.lower():
                raise RuntimeError(f"Published favicon SVG is missing, invalid, or wrong MIME ({svg_type})")
            results["favicon_svg"] = "200 + valid SVG and MIME"

            installer_bytes, installer_type = _fetch(checks["installer"][0], host)
            if len(installer_bytes) < 1024 or not installer_bytes.startswith(b"MZ"):
                raise RuntimeError("官網安裝檔缺失、過小或不是 Windows PE 檔案")
            results["installer"] = f"200 + Windows PE file present ({len(installer_bytes)} bytes)"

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
