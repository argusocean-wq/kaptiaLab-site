import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "app" / "linux"))

import laa_linux  # noqa: E402


class LinuxLauncherTests(unittest.TestCase):
    def test_data_home_xdg(self):
        with mock.patch.dict(os.environ, {"XDG_DATA_HOME": "/tmp/xdg"}):
            self.assertEqual(laa_linux.data_home(), Path("/tmp/xdg"))
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertTrue(str(laa_linux.data_home()).endswith(
                ".local/share"))

    def test_prepare_environment_sets_xdg_root_and_native_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {"XDG_DATA_HOME": tmp}
            with mock.patch.dict(os.environ, env, clear=True):
                root = laa_linux.prepare_environment()
                self.assertEqual(root, Path(tmp) / "Kaptia")
                self.assertTrue(root.is_dir())
                self.assertEqual(os.environ["LOCALAPPDATA"], tmp)
                self.assertEqual(os.environ["LAA_FRAMELESS"], "0")

    def test_gui_backend_none_without_pywebview(self):
        with mock.patch.object(laa_linux.importlib.util, "find_spec",
                               return_value=None):
            self.assertIsNone(laa_linux.gui_backend())

    @unittest.skipUnless(sys.platform == "linux", "Linux only")
    def test_check_smoke_core_and_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"XDG_DATA_HOME": tmp}):
                result = laa_linux.check()
        self.assertEqual(result["core_modules"], "ok")
        self.assertEqual(result["local_server"]["models_status"], 200)
        json.dumps(result)

    def test_website_linux_download_behind_eula(self):
        html = (ROOT / "index.html").read_text(encoding="utf-8")
        self.assertIn("data-linux-open", html)
        self.assertIn("LocalAI-Agent-linux-x86_64.tar.gz", html)
        self.assertIn('id="eulaAgree"', html)
        # Confirm stays disabled until EULA checked, both targets.
        self.assertIn("eulaAgree.checked", html)

    def test_build_script_honest_appimage(self):
        src = (ROOT / "app/linux/build_linux.py").read_text(encoding="utf-8")
        self.assertIn("AppImage NOT built", src)
        self.assertIn(".tar.gz.sha256", src)


if __name__ == "__main__":
    unittest.main()
