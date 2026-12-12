"""Unit tests for the Pages post-deployment health checker; no network access."""
import hashlib
import json
import unittest
from unittest.mock import patch

try:
    import check_published_site as checker
except ImportError:
    from scripts import check_published_site as checker

_normalise_base = checker._normalise_base
verify_deployed_site = checker.verify_deployed_site
BASE = "https://argusocean-wq.github.io/kaptiaLab-site/"
VERSION = "20261212-1"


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


def valid_payloads(installer_tag="v9.0.0"):
    html = (
        '<title>Local AI Agent — Local Multimodal AI Ecosystem</title>'
        '<div id="releaseList"></div><dialog id="setupDialog"></dialog>'
        '<select>' + "".join(
            f'<option value="{locale}"></option>'
            for locale in ("zh-TW", "zh-CN", "en", "ja", "ko", "fr", "de", "es", "pt-BR", "it", "ru", "ar", "th", "vi", "id")
        ) + '</select>'
        f'<link rel="icon" href="./favicon.ico?v={VERSION}">'
        f'<link rel="icon" href="./assets/favicon-32.png?v={VERSION}">'
        f'<link rel="icon" href="./assets/favicon.svg?v={VERSION}">'
    )
    catalog = (
        '<title>Local AI Agent — Supported model catalog</title>'
        '<p>Supported model catalog AutoModelForCausalLM tokenizer.json</p>'
        f'<link rel="icon" href="./favicon.ico?v={VERSION}">'
        f'<link rel="icon" href="./assets/favicon-32.png?v={VERSION}">'
        f'<link rel="icon" href="./assets/favicon.svg?v={VERSION}">'
    )
    service_worker = 'const CACHE = "kaptia-pages-v22"; const NAVIGATION_TIMEOUT_MS = 8000;'
    manifest = json.dumps({
        "name": "Local AI Agent — Personal AI Assistant",
        "short_name": "LAA",
        "icons": [
            {"src": f"./assets/favicon-32.png?v={VERSION}", "type": "image/png", "sizes": "32x32"},
            {"src": f"./assets/favicon.svg?v={VERSION}", "type": "image/svg+xml", "sizes": "any"},
        ],
    })
    installer = b"MZ" + (b"0" * 2048)
    installer_sha256 = hashlib.sha256(installer).hexdigest()
    checksum = f"{installer_sha256}  Kaptia-Setup.exe\n"
    releases = json.dumps({
        "releases": [{"tag_name": "v9.0.0"}],
        "downloadReady": True,
        "installer": {
            "file_name": "Kaptia-Setup.exe",
            "tag_name": installer_tag,
            "size_bytes": len(installer),
            "sha256": installer_sha256,
        },
    })
    ico = bytes((0, 0, 1, 0)) + (b"\x00" * 18)
    png = bytes((137, 80, 78, 71, 13, 10, 26, 10)) + (b"\x00" * 24)
    svg = b"<svg xmlns='http://www.w3.org/2000/svg'></svg>"
    return {
        BASE: (html, "text/html"),
        BASE + "models.html": (catalog, "text/html"),
        BASE + "sw.js": (service_worker, "text/javascript"),
        BASE + "manifest.webmanifest": (manifest, "application/manifest+json"),
        BASE + "releases.json": (releases, "application/json"),
        BASE + f"favicon.ico?v={VERSION}": (ico, "image/x-icon"),
        BASE + f"assets/favicon-32.png?v={VERSION}": (png, "image/png"),
        BASE + f"assets/favicon.svg?v={VERSION}": (svg, "image/svg+xml"),
        BASE + "downloads/Kaptia-Setup.exe": (installer, "application/octet-stream"),
        BASE + "downloads/Kaptia-Setup.exe.sha256": (checksum, "text/plain"),
    }


class PublishedSiteTests(unittest.TestCase):
    def test_requires_https_and_rejects_query(self):
        with self.assertRaises(ValueError):
            _normalise_base("http://example.com/")
        with self.assertRaises(ValueError):
            _normalise_base("https://example.com/?cache=1")

    def test_valid_base_url_adds_trailing_slash(self):
        base, host = _normalise_base("https://example.github.io/kaptia")
        self.assertEqual(base, "https://example.github.io/kaptia/")
        self.assertEqual(host, "example.github.io")

    def test_valid_published_assets_pass(self):
        payloads = valid_payloads()

        def fake_urlopen(request, timeout):
            body, content_type = payloads[request.full_url]
            return FakeResponse(body, request.full_url, content_type)

        with patch.object(checker, "urlopen", side_effect=fake_urlopen):
            result = verify_deployed_site(BASE)
        self.assertEqual(
            set(result),
            {"html", "model_catalog", "service_worker", "manifest", "releases",
             "favicon_ico", "favicon_png", "favicon_svg", "installer_checksum", "installer"},
        )
        self.assertIn("Windows PE, size and SHA-256 verified", result["installer"])

    def test_installer_version_mismatch_fails_closed(self):
        payloads = valid_payloads(installer_tag="v8.9.0")

        def fake_urlopen(request, timeout):
            body, content_type = payloads[request.full_url]
            return FakeResponse(body, request.full_url, content_type)

        with patch.object(checker, "urlopen", side_effect=fake_urlopen):
            with patch.object(checker.time, "sleep"):
                with self.assertRaisesRegex(RuntimeError, "版本標籤"):
                    verify_deployed_site(BASE)


    def test_installer_checksum_mismatch_fails_closed(self):
        payloads = valid_payloads()
        payloads[BASE + "downloads/Kaptia-Setup.exe.sha256"] = (
            ("0" * 64) + "  Kaptia-Setup.exe\n", "text/plain"
        )

        def fake_urlopen(request, timeout):
            body, content_type = payloads[request.full_url]
            return FakeResponse(body, request.full_url, content_type)

        with patch.object(checker, "urlopen", side_effect=fake_urlopen):
            with patch.object(checker.time, "sleep"):
                with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                    verify_deployed_site(BASE)

    def test_installer_size_mismatch_fails_closed(self):
        payloads = valid_payloads()
        metadata_url = BASE + "releases.json"
        releases = json.loads(payloads[metadata_url][0])
        releases["installer"]["size_bytes"] += 1
        payloads[metadata_url] = (json.dumps(releases), "application/json")

        def fake_urlopen(request, timeout):
            body, content_type = payloads[request.full_url]
            return FakeResponse(body, request.full_url, content_type)

        with patch.object(checker, "urlopen", side_effect=fake_urlopen):
            with patch.object(checker.time, "sleep"):
                with self.assertRaisesRegex(RuntimeError, "大小"):
                    verify_deployed_site(BASE)

    def test_cross_host_redirect_is_rejected(self):
        fake = FakeResponse("<title>other</title>", "https://other-domain.example/")
        with patch.object(checker, "urlopen", return_value=fake):
            with patch.object(checker.time, "sleep"):
                with self.assertRaisesRegex(RuntimeError, "重新導向"):
                    verify_deployed_site(BASE)


if __name__ == "__main__":
    unittest.main()
