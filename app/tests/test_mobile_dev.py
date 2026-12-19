"""APK dev / IPA dev 專案骨架與官網入口檢查（不實際建置）。"""
import json
import pathlib
import unittest
import xml.etree.ElementTree as ET

ROOT = pathlib.Path(__file__).resolve().parents[2]
MOBILE = ROOT / "app" / "mobile"


class MobileDevTest(unittest.TestCase):
    def test_shared_ui_connects_to_desktop_server(self):
        html = (MOBILE / "shared" / "index.html").read_text(encoding="utf-8")
        self.assertIn("DEV 開發版", html)
        self.assertIn("/v1/models", html)
        self.assertIn("/v1/chat/completions", html)
        self.assertIn("不做裝置端推論", html)

    def test_android_project(self):
        manifest = MOBILE / "android/app/src/main/AndroidManifest.xml"
        ET.parse(manifest)  # XML 合法
        text = manifest.read_text(encoding="utf-8")
        self.assertIn("android.permission.INTERNET", text)
        gradle = (MOBILE / "android/app/build.gradle").read_text(encoding="utf-8")
        self.assertIn("lab.kaptia.localai.dev", gradle)
        self.assertIn("0.1.0-dev", gradle)
        self.assertIn("copySharedUi", gradle)
        kt = (MOBILE / "android/app/src/main/java/lab/kaptia/localai/MainActivity.kt").read_text(encoding="utf-8")
        self.assertIn("file:///android_asset/index.html", kt)
        self.assertTrue((MOBILE / "android/build_apk.sh").exists())

    def test_ios_project(self):
        pbx = (MOBILE / "ios/LocalAIAgentDev.xcodeproj/project.pbxproj").read_text(encoding="utf-8")
        self.assertIn("lab.kaptia.localai.dev", pbx)
        self.assertIn("../../shared/index.html", pbx)
        swift = (MOBILE / "ios/LocalAIAgentDev/ContentView.swift").read_text(encoding="utf-8")
        self.assertIn("WKWebView", swift)
        plist = (MOBILE / "ios/LocalAIAgentDev/Info.plist").read_text(encoding="utf-8")
        self.assertIn("Local AI Agent dev", plist)
        self.assertIn("NSLocalNetworkUsageDescription", plist)

    def test_website_entries_behind_eula(self):
        index = (ROOT / "index.html").read_text(encoding="utf-8")
        self.assertIn("data-android-open", index)
        self.assertIn("data-ios-open", index)
        self.assertIn("APK dev", index)
        self.assertIn("IPA dev", index)
        self.assertIn("LocalAI-Agent-dev.apk", index)
        self.assertIn("LocalAI-Agent-dev.ipa", index)
        self.assertIn("須經 Apple 簽章", index)
        # 下載仍經 EULA 勾選把關
        self.assertIn("eulaAgree.checked", index)
        sw = (ROOT / "sw.js").read_text(encoding="utf-8")
        self.assertIn("kaptia-pages-v40", sw)

    def test_release_notes_synced(self):
        self.assertTrue((ROOT / "docs/release-notes/v2.51.md").exists())
        notes = (ROOT / "app/RELEASE_NOTES.md").read_text(encoding="utf-8")
        self.assertIn("## v2.51", notes)
        data = json.loads((ROOT / "release-notes.json").read_text(encoding="utf-8"))
        self.assertIn("APK dev", data["v2.51"]["zh-TW"])
        self.assertIn("IPA dev", data["v2.51"]["en"])


if __name__ == "__main__":
    unittest.main()
