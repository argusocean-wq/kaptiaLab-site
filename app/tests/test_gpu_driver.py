"""Tests for forced official GPU-driver installation during Setup."""
from __future__ import annotations

import io
import json
import types
import unittest
from unittest import mock
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import gpu_driver as gd


def _adapter(name="NVIDIA GeForce RTX 4070", vendor="NVIDIA", version="32.0.15.6636",
             date="2024-12-03", error=0, pnp=r"PCI\VEN_10DE&DEV_2786"):
    return {"name": name, "vendor": vendor, "pnp_device_id": pnp,
            "driver_version": version, "driver_date": date,
            "status": "OK", "error_code": error}


NVIDIA_OK = {"driver_version": "566.36", "cuda_supported": (12, 7),
             "gpus": [{"name": "NVIDIA GeForce RTX 4070", "vram_mb": 12282}]}
NVIDIA_NONE = {"driver_version": None, "cuda_supported": None, "gpus": []}


class ClassifyAndAssessTests(unittest.TestCase):
    def test_vendor_from_pci_id_and_name(self):
        self.assertEqual(gd.classify_vendor("Basic", r"PCI\VEN_10DE&DEV_1"), "NVIDIA")
        self.assertEqual(gd.classify_vendor("Basic", r"PCI\VEN_1002&DEV_1"), "AMD")
        self.assertEqual(gd.classify_vendor("Basic", r"PCI\VEN_8086&DEV_1"), "Intel")
        self.assertIsNone(gd.classify_vendor("Hyper-V Video", r"PCI\VEN_1414&DEV_1"))
        self.assertEqual(gd.classify_vendor("AMD Radeon RX 7800 XT"), "AMD")

    def test_no_physical_gpu_is_cpu_mode(self):
        result = gd.assess_adapters(
            [_adapter("Microsoft Hyper-V Video", None, "10.0.0.0",
                      pnp=r"PCI\VEN_1414&DEV_5353")], NVIDIA_NONE)
        self.assertTrue(result["cpu_mode"])
        self.assertEqual(result["needs_install"], [])

    def test_healthy_nvidia_is_ok(self):
        result = gd.assess_adapters([_adapter()], NVIDIA_OK)
        self.assertEqual(result["needs_install"], [])
        self.assertFalse(result["cpu_mode"])

    def test_missing_driver_basic_display(self):
        result = gd.assess_adapters(
            [_adapter("Microsoft Basic Display Adapter", "NVIDIA", "10.0.0.0",
                      error=28)], NVIDIA_NONE)
        self.assertEqual(result["needs_install"][0]["state"], "missing")

    def test_old_nvidia_cuda_is_outdated(self):
        old = {"driver_version": "450.00", "cuda_supported": (11, 0),
               "gpus": [{"name": "GTX 1060"}]}
        result = gd.assess_adapters(
            [_adapter("NVIDIA GeForce GTX 1060", version="27.21.14.5000")], old)
        self.assertEqual(result["needs_install"][0]["state"], "outdated")

    def test_nvidia_without_smi_is_broken(self):
        result = gd.assess_adapters([_adapter()], NVIDIA_NONE)
        self.assertEqual(result["needs_install"][0]["state"], "broken")

    def test_old_amd_intel_driver_date_is_outdated(self):
        for vendor, name, pnp in (
                ("AMD", "AMD Radeon RX 580", r"PCI\VEN_1002&DEV_67DF"),
                ("Intel", "Intel UHD Graphics 630", r"PCI\VEN_8086&DEV_3E9B")):
            result = gd.assess_adapters(
                [_adapter(name, vendor, "31.0.0.0", date="2021-05-01", pnp=pnp)],
                NVIDIA_NONE)
            self.assertEqual(result["needs_install"][0]["state"], "outdated", vendor)

    def test_recent_amd_intel_driver_is_ok(self):
        result = gd.assess_adapters(
            [_adapter("AMD Radeon RX 7800 XT", "AMD", "32.0.1.0",
                      date="2026-11-01", pnp=r"PCI\VEN_1002&DEV_747E")],
            NVIDIA_NONE)
        self.assertEqual(result["needs_install"], [])

    def test_marketing_version_mapping(self):
        self.assertEqual(gd.nvidia_marketing_version("32.0.15.6636"), (566, 36))
        self.assertIsNone(gd.nvidia_marketing_version("566.36"))


class OfficialSourceTests(unittest.TestCase):
    def test_allowlist_accepts_only_vendor_https(self):
        self.assertTrue(gd.validate_official_url(
            "NVIDIA", "https://us.download.nvidia.com/Windows/566.36/x.exe"))
        self.assertTrue(gd.validate_official_url(
            "AMD", "https://drivers.amd.com/drivers/installer/x.exe"))
        self.assertTrue(gd.validate_official_url(
            "Intel", "https://dsadata.intel.com/installer.exe"))
        for vendor, url in (
                ("NVIDIA", "https://evil-nvidia.com/x.exe"),
                ("NVIDIA", "https://nvidia.com.evil.example/x.exe"),
                ("NVIDIA", "http://us.download.nvidia.com/x.exe"),
                ("AMD", "https://us.download.nvidia.com/x.exe"),
                ("Intel", "https://example.com/x.exe")):
            self.assertFalse(gd.validate_official_url(vendor, url), url)

    def test_winget_ids_are_the_official_packages(self):
        self.assertIn("Intel.IntelDriverAndSupportAssistant",
                      gd.winget_install_command("winget", "Intel"))
        # AMD publishes no winget driver package (the id used before does
        # not exist in winget-pkgs); NVIDIA has none either.
        for vendor in ("AMD", "NVIDIA"):
            with self.assertRaises(ValueError, msg=vendor):
                gd.winget_install_command("winget", vendor)

    def test_download_rejects_non_official_url(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                gd.download_official_installer(
                    "NVIDIA", "https://example.com/driver.exe",
                    Path(tmp) / "d.exe", opener=lambda *a, **k: None)

    def test_download_writes_pe_file(self):
        payload = b"MZ" + b"\0" * (2 * 1024 * 1024)

        class Response(io.BytesIO):
            def geturl(self):
                return "https://us.download.nvidia.com/Windows/1/d.exe"
            def __enter__(self):
                return self
            def __exit__(self, *exc):
                return False

        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "d.exe"
            result = gd.download_official_installer(
                "NVIDIA", "https://us.download.nvidia.com/Windows/1/d.exe",
                dest, opener=lambda *a, **k: Response(payload))
            self.assertEqual(result.read_bytes()[:2], b"MZ")

    def test_amd_download_sends_amd_com_referrer(self):
        # drivers.amd.com returns Access Denied without an amd.com referrer.
        payload = b"MZ" + b"\0" * (2 * 1024 * 1024)
        seen = {}

        class Response(io.BytesIO):
            def geturl(self):
                return ("https://drivers.amd.com/drivers/installer/26.20/whql/"
                        "amd-software-adrenalin-edition-26.12.1-"
                        "minimalsetup-261214_web.exe")
            def __enter__(self):
                return self
            def __exit__(self, *exc):
                return False

        def opener(request, timeout=None):
            seen["referer"] = request.get_header("Referer")
            return Response(payload)

        with TemporaryDirectory() as tmp:
            gd.download_official_installer(
                "AMD",
                "https://drivers.amd.com/drivers/installer/26.20/whql/"
                "amd-software-adrenalin-edition-26.12.1-"
                "minimalsetup-261214_web.exe",
                Path(tmp) / "amd.exe", opener=opener)
        self.assertIn("amd.com", seen["referer"])


class NvidiaCatalogueTests(unittest.TestCase):
    def test_parse_lookup_xml_and_match_product(self):
        xml = ("<LookupValues><LookupValue><Name>GeForce RTX 4070</Name>"
               "<Value>952</Value></LookupValue><LookupValue>"
               "<Name>GeForce RTX 4060</Name><Value>951</Value>"
               "</LookupValue></LookupValues>")
        products = gd.parse_lookup_values(xml)
        matched = gd.match_catalogue_product("NVIDIA GeForce RTX 4070", products)
        self.assertEqual(matched["value"], "952")
        self.assertIsNone(gd.match_catalogue_product("NVIDIA GeForce RTX 5090",
                                                    products))

    def test_resolve_walks_official_catalogue(self):
        pages = {
            "TypeID=1": "<LookupValues><LookupValue><Name>GeForce</Name>"
                        "<Value>1</Value></LookupValue></LookupValues>",
            "TypeID=2": "<LookupValues><LookupValue><Name>GeForce RTX 40 Series</Name>"
                        "<Value>127</Value></LookupValue></LookupValues>",
            "TypeID=3": "<LookupValues><LookupValue><Name>GeForce RTX 4070</Name>"
                        "<Value>952</Value></LookupValue></LookupValues>",
        }

        class Response:
            def __init__(self, text):
                self._text = text
            def read(self):
                return self._text.encode()
            def __enter__(self):
                return self
            def __exit__(self, *exc):
                return False

        def opener(request, timeout=None):
            url = request.full_url
            if "AjaxDriverService" in url:
                return Response(json.dumps({"IDS": [{"downloadInfo": {
                    "Version": "566.36",
                    "DownloadURL": "https://us.download.nvidia.com/Windows/"
                                   "566.36/566.36-desktop-win10-win11-64bit-"
                                   "international-dch-whql.exe"}}]}))
            for key, text in pages.items():
                if key in url:
                    return Response(text)
            raise AssertionError(url)

        package = gd.resolve_nvidia_driver("NVIDIA GeForce RTX 4070", opener)
        self.assertEqual(package["version"], "566.36")
        self.assertTrue(package["url"].startswith(
            "https://us.download.nvidia.com/"))


class AmdAutoDetectTests(unittest.TestCase):
    def test_parse_picks_newest_whql_minimalsetup(self):
        html = (
            '<a href="https://drivers.amd.com/drivers/installer/24.10/whql/'
            'amd-software-adrenalin-edition-24.8.1-minimalsetup-240829_web.exe">old</a>'
            '<a href="https:\\/\\/drivers.amd.com\\/drivers\\/installer\\/26.20'
            '\\/whql\\/amd-software-adrenalin-edition-26.12.1-minimalsetup-'
            '261214_web.exe">new</a>'
            '<a href="https://drivers.amd.com/drivers/installer/26.20/beta/'
            'amd-software-adrenalin-edition-26.12.1-minimalsetup-261214_web.exe">beta</a>'
            '<a href="https://evil.example/amd-software-adrenalin-edition-'
            '99.1-minimalsetup-1_web.exe">evil</a>'
            '<a href="https://drivers.amd.com/drivers/whql/'
            'amd-software-adrenalin-edition-26.12.1-win10-win11.exe">full</a>')
        url = gd.parse_amd_autodetect_url(html)
        self.assertIn("26.12.1-minimalsetup", url)
        self.assertIn("/whql/", url)
        self.assertIsNone(gd.parse_amd_autodetect_url("<html>no links</html>"))

    def test_resolve_reads_official_pages(self):
        class Response:
            def __init__(self, text):
                self._text = text
            def read(self):
                return self._text.encode()
            def __enter__(self):
                return self
            def __exit__(self, *exc):
                return False

        def opener(request, timeout=None):
            if request.full_url == gd.AMD_AUTODETECT_PAGES[0]:
                return Response("<html>generic page, no direct link</html>")
            return Response(
                '<a href="https://drivers.amd.com/drivers/installer/26.20/'
                'whql/amd-software-adrenalin-edition-26.12.1-minimalsetup-'
                '261214_web.exe">Auto-Detect and Install</a>')

        package = gd.resolve_amd_autodetect_installer(opener)
        self.assertEqual(package["version"], "26.12.1")
        self.assertTrue(package["url"].startswith("https://drivers.amd.com/"))

    def test_resolve_offline_raises_honestly(self):
        def opener(request, timeout=None):
            raise OSError("network unreachable")
        with self.assertRaises(RuntimeError):
            gd.resolve_amd_autodetect_installer(opener)


AMD_PACKAGE = {
    "version": "26.12.1",
    "url": "https://drivers.amd.com/drivers/installer/26.20/whql/"
           "amd-software-adrenalin-edition-26.12.1-minimalsetup-261214_web.exe",
}
AMD_OLD = _adapter("AMD Radeon RX 580", "AMD", "27.0.0.0",
                   date="2021-01-01", pnp=r"PCI\VEN_1002&DEV_67DF")
AMD_NEW = _adapter("AMD Radeon RX 580", "AMD", "32.0.1.0",
                   date="2026-11-01", pnp=r"PCI\VEN_1002&DEV_67DF")


class EnsureGpuDriversTests(unittest.TestCase):
    def _ensure(self, adapters_seq, nvidia_seq, **kwargs):
        adapters = iter(adapters_seq)
        nvidias = iter(nvidia_seq)
        kwargs.setdefault("probe_adapters", lambda: next(adapters))
        kwargs.setdefault("probe_nvidia", lambda: next(nvidias))
        return gd.ensure_gpu_drivers(**kwargs)

    def test_no_gpu_skips_cpu_mode_without_installing(self):
        def runner(*args, **kwargs):
            raise AssertionError("must not run")
        result = self._ensure([[]], [NVIDIA_NONE], runner=runner)
        self.assertEqual(result["status"], "skipped-cpu")
        self.assertTrue(result["cpu_mode"])

    def test_healthy_driver_not_reinstalled(self):
        def runner(*args, **kwargs):
            raise AssertionError("must not run")
        result = self._ensure([[_adapter()]], [NVIDIA_OK], runner=runner)
        self.assertEqual(result["status"], "already-installed")

    def test_missing_nvidia_driver_downloads_and_installs(self):
        commands = []

        def runner(command, **kwargs):
            commands.append(command)
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        with TemporaryDirectory() as tmp:
            result = self._ensure(
                [[_adapter("Microsoft Basic Display Adapter", "NVIDIA",
                           "10.0.0.0", error=28)], [_adapter()]],
                [NVIDIA_NONE, NVIDIA_OK],
                runner=runner, download_dir=tmp,
                nvidia_resolver=lambda name: {
                    "version": "566.36",
                    "url": "https://us.download.nvidia.com/Windows/566.36/d.exe"},
                downloader=lambda vendor, url, dest: dest,
                verifier=lambda path, signer: "CN=NVIDIA Corporation")
        self.assertEqual(result["status"], "installed")
        self.assertTrue(result["results"][0]["ok"])
        self.assertIn("-s", commands[0])
        self.assertIn("-noreboot", commands[0])

    def test_outdated_amd_installs_via_official_autodetect(self):
        commands, downloads, verifications = [], [], []

        def runner(command, **kwargs):
            commands.append(command)
            return types.SimpleNamespace(returncode=0, stdout="ok", stderr="")

        with TemporaryDirectory() as tmp:
            result = self._ensure(
                [[AMD_OLD], [AMD_NEW]], [NVIDIA_NONE, NVIDIA_NONE],
                runner=runner, download_dir=tmp,
                amd_resolver=lambda: dict(AMD_PACKAGE),
                downloader=lambda vendor, url, dest: (
                    downloads.append((vendor, url)), dest)[1],
                verifier=lambda path, signer: (
                    verifications.append(signer),
                    "CN=Advanced Micro Devices, Inc.")[1])
        self.assertEqual(result["status"], "installed")
        self.assertTrue(result["results"][0]["ok"])
        self.assertEqual(downloads, [("AMD", AMD_PACKAGE["url"])])
        self.assertEqual(verifications, ["Advanced Micro Devices"])
        self.assertEqual(len(commands), 1)
        self.assertIn("minimalsetup", commands[0][0])
        self.assertNotIn("winget", commands[0][0])

    def test_healthy_amd_driver_not_reinstalled(self):
        def runner(*args, **kwargs):
            raise AssertionError("must not run")
        result = self._ensure([[AMD_NEW]], [NVIDIA_NONE], runner=runner)
        self.assertEqual(result["status"], "already-installed")

    def test_amd_signature_failure_never_executes_installer(self):
        def runner(*args, **kwargs):
            raise AssertionError("must not execute unverified installer")

        def verifier(path, signer):
            raise RuntimeError("驅動安裝檔的 Advanced Micro Devices "
                               "數位簽章驗證失敗：exit code 11")

        with TemporaryDirectory() as tmp:
            result = self._ensure(
                [[AMD_OLD]], [NVIDIA_NONE], runner=runner, download_dir=tmp,
                amd_resolver=lambda: dict(AMD_PACKAGE),
                downloader=lambda vendor, url, dest: dest,
                verifier=verifier)
        entry = result["results"][0]
        self.assertEqual(result["status"], "partial-failure")
        self.assertFalse(entry["ok"])
        self.assertIn("簽章驗證失敗", entry["reason"])
        self.assertIn("amd.com", entry["reason"])
        self.assertTrue(entry["retryable"])

    def test_amd_offline_download_failure_warns_with_official_link(self):
        def runner(*args, **kwargs):
            raise AssertionError("must not run")

        def downloader(vendor, url, dest):
            raise OSError("network unreachable")

        with TemporaryDirectory() as tmp:
            result = self._ensure(
                [[AMD_OLD]], [NVIDIA_NONE], runner=runner, download_dir=tmp,
                amd_resolver=lambda: dict(AMD_PACKAGE),
                downloader=downloader,
                verifier=lambda path, signer: "CN=Advanced Micro Devices")
        entry = result["results"][0]
        self.assertEqual(result["status"], "partial-failure")
        self.assertFalse(entry["ok"])
        self.assertIn("amd.com", entry["reason"])

    def test_amd_installer_ran_but_unverified_is_reported_honestly(self):
        with TemporaryDirectory() as tmp:
            result = self._ensure(
                [[AMD_OLD], [AMD_OLD]], [NVIDIA_NONE, NVIDIA_NONE],
                runner=lambda *a, **k: types.SimpleNamespace(
                    returncode=0, stdout="", stderr=""),
                download_dir=tmp,
                amd_resolver=lambda: dict(AMD_PACKAGE),
                downloader=lambda vendor, url, dest: dest,
                verifier=lambda path, signer: "CN=Advanced Micro Devices")
        entry = result["results"][0]
        self.assertFalse(entry["ok"])
        self.assertEqual(entry["status"], "installer-ran-unverified")
        self.assertIn("amd.com", entry["reason"])

    def test_intel_updater_pending_is_reported_honestly(self):
        old = _adapter("Intel UHD Graphics 630", "Intel", "27.0.0.0",
                       date="2021-01-01", pnp=r"PCI\VEN_8086&DEV_3E9B")
        result = self._ensure(
            [[old], [old]], [NVIDIA_NONE, NVIDIA_NONE],
            winget_executable="winget",
            runner=lambda *a, **k: types.SimpleNamespace(
                returncode=0, stdout="", stderr=""))
        entry = result["results"][0]
        self.assertFalse(entry["ok"])
        self.assertEqual(entry["status"], "updater-installed-pending")
        self.assertIn("intel.com", entry["reason"])

    def test_install_failure_reports_reason_and_official_link(self):
        with TemporaryDirectory() as tmp:
            result = self._ensure(
                [[AMD_OLD]], [NVIDIA_NONE], download_dir=tmp,
                amd_resolver=lambda: dict(AMD_PACKAGE),
                downloader=lambda vendor, url, dest: dest,
                verifier=lambda path, signer: "CN=Advanced Micro Devices",
                runner=lambda *a, **k: types.SimpleNamespace(
                    returncode=1603, stdout="", stderr="boom"))
        entry = result["results"][0]
        self.assertEqual(result["status"], "partial-failure")
        self.assertFalse(entry["ok"])
        self.assertIn("1603", entry["reason"])
        self.assertIn("amd.com", entry["reason"])
        self.assertTrue(entry["retryable"])

    def test_missing_winget_fails_with_official_link(self):
        old = _adapter("Intel Arc A770", "Intel", None, error=28,
                       pnp=r"PCI\VEN_8086&DEV_56A0")
        with mock.patch.object(gd.shutil, "which", return_value=None):
            result = gd.ensure_gpu_drivers(
                None, probe_adapters=lambda: [old],
                probe_nvidia=lambda: NVIDIA_NONE,
                runner=lambda *a, **k: types.SimpleNamespace(
                    returncode=0, stdout="", stderr=""))
        self.assertEqual(result["status"], "partial-failure")
        self.assertIn("winget", result["results"][0]["reason"])
        self.assertIn("intel.com", result["results"][0]["reason"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
