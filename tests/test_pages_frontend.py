"""Static and JavaScript syntax guardrails for the GitHub Pages frontend."""
from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
HTML_PATH = ROOT / "index.html"
SW_PATH = ROOT / "sw.js"


class PageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.ids: set[str] = set()
        self.inline_scripts: list[str] = []
        self._inside_inline_script = False
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        attributes = dict(attrs)
        if attributes.get("id"):
            self.ids.add(attributes["id"])
        if tag.lower() == "script":
            self._inside_inline_script = not bool(attributes.get("src"))
            self._parts = []

    def handle_data(self, data: str) -> None:
        if self._inside_inline_script:
            self._parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "script" and self._inside_inline_script:
            self.inline_scripts.append("".join(self._parts))
            self._inside_inline_script = False
            self._parts = []


class PagesFrontendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.html = HTML_PATH.read_text(encoding="utf-8")
        cls.catalog = (ROOT / "models.html").read_text(encoding="utf-8")
        cls.pages_workflow = (ROOT / ".github/workflows/pages.yml").read_text(encoding="utf-8")
        cls.installer_workflow = (ROOT / ".github/workflows/build-windows-installer.yml").read_text(encoding="utf-8")
        cls.release_notes = (ROOT / "app/RELEASE_NOTES.md").read_text(encoding="utf-8")
        cls.manifest = (ROOT / "manifest.webmanifest").read_text(encoding="utf-8")
        cls.sw = SW_PATH.read_text(encoding="utf-8")
        cls.parser = PageParser()
        cls.parser.feed(cls.html)
        cls.parser.close()

    def test_required_page_elements_exist(self) -> None:
        self.assertIn("setupDialog", self.parser.ids)
        self.assertIn("releaseList", self.parser.ids)
        self.assertIn("release-announcements", self.parser.ids)
        self.assertNotIn("plans", self.parser.ids)
        self.assertNotIn("planGrid", self.parser.ids)
        self.assertNotIn("Free、Pro、Ultra", self.html)
        self.assertGreaterEqual(len(self.parser.inline_scripts), 3)

    def test_white_k_logo_is_configured_for_site_and_pwa(self) -> None:
        self.assertIn('rel="icon" type="image/png" sizes="64x64" href="./favicon.png"', self.html)
        self.assertIn('rel="apple-touch-icon" sizes="192x192" href="./icons/kaptia-192.png"', self.html)
        self.assertIn('"src": "./icons/kaptia-192.png"', self.manifest)
        self.assertIn('"sizes": "192x192"', self.manifest)
        self.assertIn('"src": "./icons/kaptia-512.png"', self.manifest)
        self.assertIn('"sizes": "512x512"', self.manifest)
        self.assertIn('"favicon.png"', self.sw)
        self.assertIn('"./icons/kaptia-192.png"', self.sw)
        self.assertIn('"./icons/kaptia-512.png"', self.sw)
        self.assertIn('"favicon.png"', self.pages_workflow)
        self.assertIn('"icons/**"', self.pages_workflow)
        self.assertTrue((ROOT / "favicon.png").is_file())
        self.assertTrue((ROOT / "icons/kaptia-192.png").is_file())
        self.assertTrue((ROOT / "icons/kaptia-512.png").is_file())

    def test_ecosystem_button_opens_supported_model_catalog(self) -> None:
        self.assertIn('href="./models.html"', self.html)
        self.assertIn('catalogLink.href="./models.html?lang="+encodeURIComponent(lang)', self.html)
        self.assertIn("AutoModelForCausalLM", self.catalog)
        self.assertIn("AutoTokenizer", self.catalog)
        self.assertIn("safetensors", self.catalog)
        self.assertIn("pytorch_model*.bin", self.catalog)
        self.assertIn("tokenizer.json", self.catalog)
        self.assertIn("頁面不會自動下載或安裝模型", self.catalog)
        self.assertIn("not a guarantee that every Hugging Face model runs on every PC", self.catalog)

    def test_model_catalog_is_staged_and_smoke_checked(self) -> None:
        self.assertIn('"models.html"', self.pages_workflow)
        self.assertIn("cp index.html models.html manifest.webmanifest sw.js favicon.png .nojekyll _site/", self.pages_workflow)
        self.assertIn("cp icons/kaptia-192.png icons/kaptia-512.png _site/icons/", self.pages_workflow)
        self.assertIn('"model_catalog": (base + "models.html", "text/html")', (ROOT / "scripts/check_published_site.py").read_text(encoding="utf-8"))

    def test_installer_release_uses_detailed_release_notes(self) -> None:
        self.assertIn("body_path: app/RELEASE_NOTES.md", self.installer_workflow)
        self.assertIn("## Website changes included in this release announcement", self.release_notes)
        self.assertIn("## Installer and validation", self.release_notes)
        self.assertIn("no new inference backend", self.release_notes.lower())

    def test_inline_javascript_and_service_worker_parse(self) -> None:
        node = shutil.which("node")
        self.assertIsNotNone(node, "Node.js is required by the Pages validation workflow.")
        catalog_parser = PageParser()
        catalog_parser.feed(self.catalog)
        catalog_parser.close()
        sources = [(f"homepage-inline-{i}.js", script) for i, script in enumerate(self.parser.inline_scripts)]
        sources.extend((f"catalog-inline-{i}.js", script) for i, script in enumerate(catalog_parser.inline_scripts))
        sources.append(("sw.js", self.sw))
        with tempfile.TemporaryDirectory(prefix="kaptia-pages-check-") as temp_dir:
            for filename, source in sources:
                path = Path(temp_dir) / filename
                path.write_text(source, encoding="utf-8")
                result = subprocess.run(
                    [node, "--check", str(path)],
                    capture_output=True, text=True, timeout=15, check=False,
                )
                self.assertEqual(
                    result.returncode, 0,
                    f"{filename} has a JavaScript syntax error:\\n{result.stderr}",
                )


    def test_removed_background_interactions_stay_disabled(self) -> None:
        self.assertNotIn('id="interactiveBackground"', self.html)
        self.assertNotIn("pointermove", self.html)
        self.assertNotIn("pointer-ripple", self.html)

    def test_releases_and_installer_stay_on_same_origin(self) -> None:
        self.assertIn('const releasesUrl = "./releases.json"', self.html)
        self.assertIn('const downloadUrl = "./downloads/Kaptia-Setup.exe"', self.html)
        self.assertIn('downloadReady === true', self.html)
        self.assertNotIn("github.com", self.html.lower())
        self.assertNotIn("raw.githubusercontent.com", self.html.lower())
        self.assertIn('a.setAttribute("download", "Kaptia-Setup.exe")', self.html)
        self.assertIn("installer.size_bytes", self.html)
        gate = self.html.split("const versionReady =", 1)[1].split("const checkedInstaller =", 1)[0]
        self.assertIn('installer.tag_name || "") === latestTag', gate)
        self.assertNotIn("sha256", gate.lower())
        self.assertIn("為避免提供未驗證檔案，下載已暫停", self.html)
        self.assertNotIn("GitHub Releases 查看", self.html)


    def test_release_copy_initialization_does_not_call_later_helpers(self) -> None:
        start = self.html.index("  const releaseCopy=")
        end = self.html.index("  const currentLocale=", start)
        initializer = self.html[start:end]
        self.assertNotIn("releaseText(", initializer)

    def test_release_loader_has_a_bound_release_list_container(self) -> None:
        self.assertIn('const list = document.getElementById("releaseList")', self.html)
        self.assertIn('if (!list) throw new Error("Release list container missing")', self.html)
        self.assertIn("if (list) list.replaceChildren()", self.html)

    def test_language_first_setup_flow_and_hardware_preflight(self) -> None:
        for locale in ("zh-TW", "zh-CN", "en", "ja", "ko"):
            self.assertIn(f'value="{locale}"', self.html)
        self.assertIn('id="setupDialog"', self.html)
        self.assertIn('data-setup-open', self.html)
        self.assertIn('navigator.userAgentData.getHighEntropyValues', self.html)
        self.assertIn('navigator.deviceMemory', self.html)
        self.assertIn('navigator.hardwareConcurrency', self.html)
        self.assertIn('url.searchParams.set("lang",lang)', self.html)
        self.assertIn("VRAM", self.html)
        self.assertIn('languageTag.addEventListener("change"', self.html)
        self.assertIn("通用 Setup", self.html)

    def test_optional_service_worker_cannot_block_page_render(self) -> None:
        self.assertIn('navigator.serviceWorker.register("./sw.js"', self.html)
        self.assertIn("Offline caching is optional", self.html)

    def test_service_worker_has_network_timeout_and_cache_failure_guard(self) -> None:
        self.assertIn("NAVIGATION_TIMEOUT_MS = 8000", self.sw)
        self.assertIn("new AbortController()", self.sw)
        self.assertIn("if (response.status >= 500)", self.sw)
        self.assertIn("A storage/quota failure must not discard a good network response", self.sw)
        self.assertIn("const CACHE = \"kaptia-pages-v21\"", self.sw)


    def test_local_multimodal_ecosystem_has_complete_locale_copy(self) -> None:
        start = self.html.index("  function applyEcosystemLanguage")
        end = self.html.index("  function applyLanguage()", start)
        source = self.html[start:end]
        locales = ("zh-TW", "zh-CN", "en", "ja", "ko", "fr", "de", "es", "pt-BR", "it", "ru", "ar", "th", "vi", "id")
        for locale in locales:
            self.assertIn(f'"{locale}":{{', source, f"Missing ecosystem translation: {locale}")
        self.assertIn("const extra=", source)
        self.assertIn('document.documentElement.dir=lang==="ar"?"rtl":"ltr"', source)
        self.assertIn('LOCAL MULTIMODAL AI ECOSYSTEM', source)
        self.assertGreaterEqual(self.html.count('class="card"'), 6)

    def test_mobile_layout_keeps_navigation_and_prevents_common_overflow(self) -> None:
        self.assertIn("@media(max-width:800px)", self.html)
        self.assertIn(".nav{display:flex!important", self.html)
        self.assertIn("overflow-x:auto", self.html)
        self.assertIn("overflow-wrap:anywhere", self.html)
        self.assertIn("@media(max-width:420px)", self.html)
        self.assertIn("grid-template-columns:minmax(0,1fr)", self.html)
        self.assertIn("@media(max-width:800px) and (orientation:landscape)", self.html)


if __name__ == "__main__":
    unittest.main()
