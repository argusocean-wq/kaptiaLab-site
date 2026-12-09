"""Unit tests for the Pages post-deployment health checker; no network access."""
import io
import json
import unittest
from unittest.mock import patch

try:
    import check_published_site as checker
except ImportError:  # Also support python -m unittest scripts.test_published_site.
    from scripts import check_published_site as checker

_normalise_base = checker._normalise_base
verify_deployed_site = checker.verify_deployed_site


class FakeResponse:
    def __init__(self, body, url, content_type="text/html; charset=utf-8", status=200):
        self.body = body if isinstance(body, bytes) else body.encode("utf-8")
        self.url = url
        self.status = status
        self.headers = {"Content-Type": content_type}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def geturl(self):
        return self.url

    def read(self):
        return self.body


class PublishedSiteTests(unittest.TestCase):
    def test_requires_https_and_rejects_query(self):
        with self.assertRaises(ValueError):
            _normalise_base("http://example.com/")
        with self.assertRaises(ValueError):
            _normalise_base("https://example.com/?cache=1")

    def test_valid_base_url_adds_trailing_slash(self):
        base, host = _normalise_base("https://argusocean-wq.github.io/kaptiaLab-site")
        self.assertEqual(base, "https://argusocean-wq.github.io/kaptiaLab-site/")
        self.assertEqual(host, "argusocean-wq.github.io")

    def test_valid_published_assets_pass(self):
        base = "https://argusocean-wq.github.io/kaptiaLab-site/"
        html = '<title>Local AI Agent</title><div id="releaseList"></div><dialog id="setupDialog"></dialog><select><option value="zh-TW"></option><option value="zh-CN"></option><option value="en"></option><option value="ja"></option><option value="ko"></option></select><link rel="icon" href="./favicon.ico?v=20261206-2"><link rel="icon" href="./assets/favicon-32.png?v=20261206-2"><link rel="icon" href="./assets/favicon.svg?v=20261206-2">'
        sw = 'const CACHE = "kaptia-pages-v20"; const NAVIGATION_TIMEOUT_MS = 8000;'
        catalog = '<title>Supported model catalog</title><p>AutoModelForCausalLM tokenizer.json</p>'
        manifest = json.dumps({"name": "Local AI Agent", "icons": [{"src": "./assets/favicon-32.png?v=20261206-2", "type": "image/png", "sizes": "32x32"}]})
        installer = b"MZ" + (b"0" * 2048)
        ico = bytes((0, 0, 1, 0)) + (b"\x00" * 18)
        png = bytes((137, 80, 78, 71, 13, 10, 26, 10)) + (b"\x00" * 24)
        svg = b"<svg xmlns='http://www.w3.org/2000/svg'></svg>"
        releases = json.dumps({
            "releases": [{"tag_name": "v9.0.0"}],
            "downloadReady": True,
            "installer": {
                "file_name": "Kaptia-Setup.exe",
                "tag_name": "v9.0.0",
                "size_bytes": len(installer),
            },
        })
        responses = [
            FakeResponse(html, base, "text/html"),
            FakeResponse(catalog, base + "models.html", "text/html"),
            FakeResponse(sw, base + "sw.js", "text/javascript"),
            FakeResponse(manifest, base + "manifest.webmanifest", "application/manifest+json"),
            FakeResponse(releases, base + "releases.json", "application/json"),
            FakeResponse(ico, base + "favicon.ico?v=20261206-2", "image/x-icon"),
            FakeResponse(png, base + "assets/favicon-32.png?v=20261206-2", "image/png"),
            FakeResponse(svg, base + "assets/favicon.svg?v=20261206-2", "image/svg+xml"),
            FakeResponse(installer, base + "downloads/Kaptia-Setup.exe", "application/octet-stream"),
        ]
        with patch.object(checker, "urlopen", side_effect=responses):
            result = verify_deployed_site(base)
        self.assertEqual(set(result), {"html", "model_catalog", "service_worker", "manifest", "releases", "favicon_ico", "favicon_png", "favicon_svg", "installer"})
        self.assertIn("Windows PE file present", result["installer"])
        self.assertNotIn("SHA-256", result["installer"])

    def test_installer_version_mismatch_fails_closed(self):
        base = "https://argusocean-wq.github.io/kaptiaLab-site/"
        html = '<title>Local AI Agent</title><div id="releaseList"></div><button data-setup-open></button><dialog id="setupDialog"></dialog><select><option value="zh-TW"></option><option value="zh-CN"></option><option value="en"></option><option value="ja"></option><option value="ko"></option></select><link rel="icon" href="./favicon.ico?v=20261206-2"><link rel="icon" href="./assets/favicon-32.png?v=20261206-2"><link rel="icon" href="./assets/favicon.svg?v=20261206-2">'
        sw = 'const CACHE = "kaptia-pages-v20"; const NAVIGATION_TIMEOUT_MS = 8000;'
        catalog = '<title>Supported model catalog</title><p>AutoModelForCausalLM tokenizer.json</p>'
        manifest = json.dumps({"name": "Local AI Agent", "icons": [{"src": "./assets/favicon-32.png?v=20261206-2", "type": "image/png", "sizes": "32x32"}]})
        installer = b"MZ" + (b"0" * 2048)
        releases = json.dumps({
            "releases": [{"tag_name": "v9.0.0"}],
            "downloadReady": True,
            "installer": {
                "file_name": "Kaptia-Setup.exe",
                "tag_name": "v8.9.0",
            },
        })
        payloads = {
            base: (html, "text/html"),
            base + "models.html": (catalog, "text/html"),
            base + "sw.js": (sw, "text/javascript"),
            base + "manifest.webmanifest": (manifest, "application/manifest+json"),
            base + "releases.json": (releases, "application/json"),
            base + "favicon.ico?v=20261206-2": (bytes((0, 0, 1, 0)) + (b"\x00" * 18), "image/x-icon"),
            base + "assets/favicon-32.png?v=20261206-2": (bytes((137, 80, 78, 71, 13, 10, 26, 10)) + (b"\x00" * 24), "image/png"),
            base + "assets/favicon.svg?v=20261206-2": (b"<svg xmlns='http://www.w3.org/2000/svg'></svg>", "image/svg+xml"),
            base + "downloads/Kaptia-Setup.exe": (installer, "application/octet-stream"),
        }

        def fake_urlopen(request, timeout):
            body, content_type = payloads[request.full_url]
            return FakeResponse(body, request.full_url, content_type)

        with patch.object(checker, "urlopen", side_effect=fake_urlopen):
            with patch.object(checker.time, "sleep"):
                with self.assertRaisesRegex(RuntimeError, "版本標籤"):
                    verify_deployed_site(base)

    def test_cross_host_redirect_is_rejected(self):
        base = "https://argusocean-wq.github.io/kaptiaLab-site/"
        fake = FakeResponse("<title>other</title>", "https://other-domain.example/")
        with patch.object(checker, "urlopen", return_value=fake):
            with self.assertRaisesRegex(RuntimeError, "重新導向"):
                # Patch sleep so the expected failure test finishes immediately.
                with patch.object(checker.time, "sleep"):
                    verify_deployed_site(base)


if __name__ == "__main__":
    unittest.main()
