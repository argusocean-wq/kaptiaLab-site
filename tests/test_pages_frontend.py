"""Static and JavaScript syntax guardrails for the GitHub Pages frontend."""
from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path
import json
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
        cls.localized_release_notes = json.loads((ROOT / "release-notes.json").read_text(encoding="utf-8"))
        cls.archived_release_notes = json.loads(
            (ROOT / "docs/release-notes-archive-v1.json").read_text(encoding="utf-8")
        )
        cls.pages_workflow = (ROOT / ".github/workflows/pages.yml").read_text(encoding="utf-8")
        cls.installer_workflow = (ROOT / ".github/workflows/build-windows-installer.yml").read_text(encoding="utf-8")
        cls.release_notes = (ROOT / "app/RELEASE_NOTES.md").read_text(encoding="utf-8")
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

    def test_ecosystem_button_opens_supported_model_catalog(self) -> None:
        self.assertIn('href="./models.html"', self.html)
        self.assertIn('catalogLink.href="./models.html?lang="+encodeURIComponent(lang)', self.html)
        self.assertIn("AutoModelForCausalLM", self.catalog)
        self.assertIn("AutoTokenizer", self.catalog)
        self.assertIn("safetensors", self.catalog)
        self.assertIn("pytorch_model*.bin", self.catalog)
        self.assertIn("tokenizer.json", self.catalog)
        self.assertIn("頁面不會自動下載或安裝模型", self.catalog)
        self.assertIn("not a promise that every Hugging Face model runs on every PC", self.catalog)

    def test_model_catalog_is_staged_and_smoke_checked(self) -> None:
        self.assertIn('"models.html"', self.pages_workflow)
        self.assertIn("cp index.html models.html manifest.webmanifest sw.js .nojekyll _site/", self.pages_workflow)
        self.assertIn("cp favicon.ico _site/favicon.ico", self.pages_workflow)
        self.assertIn("cp assets/favicon-32.png assets/favicon.svg _site/assets/", self.pages_workflow)
        self.assertIn('"model_catalog": base + "models.html"', (ROOT / "scripts/check_published_site.py").read_text(encoding="utf-8"))

    def test_installer_release_uses_detailed_release_notes(self) -> None:
        self.assertIn("body_path: app/RELEASE_NOTES.md", self.installer_workflow)
        self.assertIn("## Installer and validation", self.release_notes)
        for version in ("v2.49", "v2.47", "v2.45", "v2.41", "v2.39", "v2.37", "v2.35", "v2.33", "v2.31"):
            self.assertIn(f"## {version}", self.release_notes)
            self.assertIn("zh-TW", self.localized_release_notes[version])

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
        self.assertIn('"./downloads/Kaptia-Setup.exe"', self.html)
        self.assertIn('"./downloads/LocalAI-Agent-linux-x86_64.tar.gz"', self.html)
        self.assertIn('installer.file_name === "Kaptia-Setup.exe"', self.html)
        self.assertIn('"Kaptia-Setup.exe"', self.html)
        self.assertIn("data-linux-open", self.html)
        self.assertIn("LocalAI-Agent-linux-x86_64.tar.gz", self.html)
        self.assertNotIn("LAA-Setup.exe", self.html)
        self.assertIn('downloadReady === true', self.html)
        self.assertNotIn("github.com", self.html.lower())
        self.assertNotIn("raw.githubusercontent.com", self.html.lower())
        # Release-list downloads route through the EULA setup dialog.
        self.assertIn("kaptiaOpenSetupDialog", self.html)
        self.assertIn('id="eulaAgree"', self.html)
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
        self.assertIn("const CACHE = \"kaptia-pages-v46\"", self.sw)

    def test_interface_preview_is_clickable_but_composer_is_inert(self) -> None:
        self.assertIn("interface-preview", self.parser.ids)
        self.assertIn("pvShell", self.parser.ids)
        # Preview is the last main section, after requirements.
        self.assertGreater(self.html.index('id="interface-preview"'),
                           self.html.index('id="requirements"'))
        self.assertLess(self.html.index('id="interface-preview"'),
                        self.html.index("</main>"))
        for view in ("chat", "models", "plugins", "settings"):
            self.assertIn(f'data-pv-view="{view}"', self.html)
            self.assertIn(f'data-pv-panel="{view}"', self.html)
        # Interactive simulation: view switching, filters, card selection,
        # suggestion demos, plugin toggles, dark mode, apply model.
        for marker in ("function showView", "function renderFilters",
                       "function renderModels", "function showDemo",
                       "data-pv-plugin", "pv-dark", "pvApply",
                       "阿里巴巴（Alibaba）", "去限制／低拒絕"):
            self.assertIn(marker, self.html)
        # Composer styling: round send button, capsule mode pill, type icon,
        # large composer radius; theme dropdown plus sun/moon toggle, settings gear in sidebar only.
        for marker in (".pv-send{display:inline-flex;align-items:center;justify-content:center;width:32px;height:32px;flex:0 0 32px;border:1px solid var(--pv-accent);border-radius:50%",
                       ".pv-mode{", "border-radius:999px", "pv-type-icon",
                       ".pv-composer{position:relative;width:min(640px,100%);background:var(--pv-panel);border:1px solid var(--pv-line2);border-radius:24px}",
                       'id="pvThemeSettings"', "pv-theme-btn",
                       'id="pvThemeToggle"'):
            self.assertIn(marker, self.html)
        self.assertNotIn('id="pvDark"', self.html)
        # Typing box is visual only: disabled, placeholder, no send handler.
        self.assertIn('id="pvComposer" rows="2" placeholder="輸入訊息" disabled', self.html)
        self.assertNotIn("點擊試試", self.html)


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



    def test_model_catalog_supports_all_site_locales_and_redetects_browser_language(self) -> None:
        locales = ("zh-TW", "zh-CN", "en", "ja", "ko", "fr", "de", "es", "pt-BR", "it", "ru", "ar", "th", "vi", "id")
        for locale in locales:
            self.assertIn(f'"{locale}":{{', self.catalog, f"Missing model catalog locale: {locale}")
        self.assertIn("navigator.languages", self.catalog)
        self.assertIn('document.documentElement.dir=locale==="ar"?"rtl":"ltr"', self.catalog)
        self.assertNotIn("localStorage", self.html)
        self.assertNotIn("savedLanguage", self.html)

    def test_v178_release_notes_are_localized_and_installer_checksum_is_verified(self) -> None:
        locales = ("zh-TW", "zh-CN", "en", "ja", "ko", "fr", "de", "es", "pt-BR", "it", "ru", "ar", "th", "vi", "id")
        # v1.x notes live in the archive: pages.yml passes release-notes.json to
        # jq via --argjson (argv), and Linux caps one argument at 128 KiB.
        # The 15-locale v1.x entries alone were ~110 KB and broke deployment
        # (stage exit 126, E2BIG) once the file crossed the limit.
        for version in ("v1.78", "v1.79", "v1.80", "v1.83", "v1.84", "v1.92"):
            self.assertIn(version, self.archived_release_notes)
            self.assertNotIn(version, self.localized_release_notes)
            for locale in locales:
                self.assertTrue(self.archived_release_notes[version].get(locale), f"Missing {version} release note locale: {locale}")
        self.assertIn("release.notes_by_locale && release.notes_by_locale[currentLocale()]", self.html)
        self.assertIn("Kaptia-Setup.exe.sha256", self.pages_workflow)
        self.assertIn("sha256sum --check --strict", self.pages_workflow)
        self.assertIn("notes_by_locale:", self.pages_workflow)
        self.assertNotIn('--argjson releases "$published"', self.pages_workflow)
        self.assertIn('{releases: ., downloadReady: true', self.pages_workflow)
        self.assertIn('<<< "$published"', self.pages_workflow)

    def test_release_notes_json_stays_under_argv_limit(self) -> None:
        # pages.yml: jq --argjson translations "$(cat release-notes.json)".
        # One argv entry is capped at 131072 bytes on Linux; keep a margin so
        # new versions fail here in validate instead of breaking deployment.
        size = (ROOT / "release-notes.json").stat().st_size
        self.assertLess(size, 100_000, f"release-notes.json is {size} bytes; archive old versions")
        checker = (ROOT / "scripts/check_published_site.py").read_text(encoding="utf-8")
        self.assertIn("hashlib.sha256(installer_bytes).hexdigest()", checker)
        self.assertIn("expected_size", checker)

    def test_local_ai_agent_brand_and_favicon_assets_are_consistent(self) -> None:
        self.assertIn("<title>Local AI Agent", self.html)
        self.assertNotIn("KAPTIA SETUP", self.html)
        # Only the SVG mark is referenced; committed .ico/.png binaries
        # still hold the previous mark.
        for icon_ref in ("assets/favicon.svg?v=20261212-2",):
            self.assertIn(icon_ref, self.html)
            self.assertIn(icon_ref, self.catalog)
        manifest = (ROOT / "manifest.webmanifest").read_text(encoding="utf-8")
        self.assertIn('"name": "Local AI Agent', manifest)
        self.assertIn('"short_name": "LAA"', manifest)


if __name__ == "__main__":
    unittest.main()
