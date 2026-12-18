"""Tests for the shared installer/diagnostics environment preflight."""
from __future__ import annotations

import types
import unittest
from unittest import mock

from scripts import environment_preflight as preflight

NVIDIA_SMI = """\
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 566.36                 Driver Version: 566.36         CUDA Version: 12.7     |
|-----------------------------------------+------------------------+----------------------+
| GPU  Name                  Driver-Model | Bus-Id          Disp.A | Volatile Uncorr. ECC |
|   0  NVIDIA GeForce RTX 4070      WDDM  |   00000000:01:00.0  On |                  N/A |
|  0%   42C    P8             12W /  200W |    1234MiB /  12282MiB |      0%      Default |
+-----------------------------------------+------------------------+----------------------+
"""


def _probes(**overrides):
    base = {
        "network": lambda: {url: True for url in preflight.NETWORK_PROBE_URLS},
        "nvidia": lambda: {"driver_version": "566.36",
                           "cuda_supported": (12, 7),
                           "gpus": [{"name": "RTX 4070", "vram_mb": 12282}]},
        "display_adapters": lambda: [],
        "vcredist": lambda: "v14.40.33810.00",
        "optional_tools": lambda: {"roblox_studio": True, "blender": False},
    }
    base.update(overrides)
    return base


def _run(probes=None, free_gb=50, **kwargs):
    kwargs.setdefault("python_ready", True)
    kwargs.setdefault("webview2_version", "145.0.3800.82")
    kwargs.setdefault("github_cli_present", True)
    kwargs.setdefault("missing_distributions", [])
    with mock.patch.object(preflight.platform, "system", return_value="Windows"), \
         mock.patch.object(preflight.platform, "machine", return_value="AMD64"), \
         mock.patch.object(preflight.shutil, "disk_usage",
                           return_value=types.SimpleNamespace(
                               free=int(free_gb * 1024 ** 3))):
        return preflight.run_preflight(install_root=".", probes=probes or _probes(),
                                       **kwargs)


class TorchVariantTests(unittest.TestCase):
    def test_cuda_ladder_picks_newest_supported_wheel(self):
        cases = {(12, 9): "cu128", (12, 8): "cu128", (12, 7): "cu126",
                 (12, 6): "cu126", (12, 5): "cu124", (12, 4): "cu124",
                 (12, 2): "cu121", (12, 1): "cu121", (11, 8): "cu118"}
        for cuda, variant in cases.items():
            plan = preflight.choose_torch_variant(True, cuda)
            self.assertEqual(plan["variant"], variant, cuda)
            self.assertTrue(plan["index_url"].endswith("/" + variant))

    def test_driver_too_old_has_no_variant_and_gives_guidance(self):
        plan = preflight.choose_torch_variant(True, (11, 7))
        self.assertIsNone(plan["variant"])
        self.assertIn("官方驅動", plan["reason"])

    def test_no_gpu_is_cpu_mode_not_failure(self):
        plan = preflight.choose_torch_variant(False, None)
        self.assertEqual(plan["variant"], "cpu")

    def test_unknown_cuda_ceiling_is_conservative(self):
        self.assertEqual(preflight.choose_torch_variant(True, None)["variant"],
                         "cu121")


class ParseNvidiaSmiTests(unittest.TestCase):
    def test_parses_driver_cuda_gpu_and_vram(self):
        parsed = preflight.parse_nvidia_smi(NVIDIA_SMI)
        self.assertEqual(parsed["driver_version"], "566.36")
        self.assertEqual(parsed["cuda_supported"], (12, 7))
        self.assertEqual(parsed["gpus"][0]["name"], "NVIDIA GeForce RTX 4070")
        self.assertEqual(parsed["gpus"][0]["vram_mb"], 12282)

    def test_garbage_output_is_empty(self):
        parsed = preflight.parse_nvidia_smi("no gpu here")
        self.assertEqual(parsed["gpus"], [])
        self.assertIsNone(parsed["cuda_supported"])


class PreflightClassificationTests(unittest.TestCase):
    def test_healthy_machine_passes_with_cu126(self):
        report = _run()
        self.assertTrue(report["ok_to_install"])
        self.assertEqual(report["blocking"], [])
        self.assertEqual(report["auto_fix"], [])
        self.assertEqual(report["torch_variant"], "cu126")
        # Blender missing is optional-only.
        blender = next(c for c in report["checks"] if c["id"] == "blender")
        self.assertEqual((blender["status"], blender["action"]), ("warn", "optional"))

    def test_no_gpu_warns_cpu_mode_and_installs_cpu_torch(self):
        report = _run(_probes(nvidia=lambda: {"driver_version": None,
                                              "cuda_supported": None, "gpus": []},
                              display_adapters=lambda: []))
        self.assertTrue(report["ok_to_install"])
        self.assertEqual(report["torch_variant"], "cpu")
        self.assertTrue(report["gpu_cpu_mode"])
        gpu = next(c for c in report["checks"] if c["id"] == "gpu")
        self.assertEqual((gpu["status"], gpu["action"]), ("warn", "optional"))
        self.assertIn("CPU 模式", gpu["detail"])

    def test_old_driver_is_auto_fix_not_blocking(self):
        # Forced driver install: outdated driver is auto-fixed during Setup,
        # never a manual block and never silently ignored.
        report = _run(_probes(nvidia=lambda: {
            "driver_version": "450.00", "cuda_supported": (11, 0),
            "gpus": [{"name": "GTX 1060", "vram_mb": 6144}]},
            display_adapters=lambda: []))
        self.assertTrue(report["ok_to_install"])
        self.assertEqual(report["blocking"], [])
        gpu = next(c for c in report["checks"] if c["id"] == "gpu_driver")
        self.assertEqual((gpu["status"], gpu["action"]), ("fail", "auto"))
        self.assertIn("nvidia.com", gpu["detail"])
        self.assertEqual(report["gpu_driver_needs_install"][0]["state"],
                         "outdated")
        self.assertIsNone(report["torch_variant"])

    def test_missing_amd_driver_is_auto_fix(self):
        report = _run(_probes(
            nvidia=lambda: {"driver_version": None, "cuda_supported": None,
                            "gpus": []},
            display_adapters=lambda: [{
                "name": "Microsoft Basic Display Adapter", "vendor": "AMD",
                "pnp_device_id": r"PCI\VEN_1002&DEV_747E",
                "driver_version": "10.0.0.0", "driver_date": None,
                "status": "Error", "error_code": 28}]))
        self.assertTrue(report["ok_to_install"])
        gpu = next(c for c in report["checks"] if c["id"] == "gpu_driver")
        self.assertEqual((gpu["status"], gpu["action"]), ("fail", "auto"))
        self.assertIn("amd.com", gpu["detail"])

    def test_missing_auto_fixable_items_are_listed_not_blocking(self):
        report = _run(_probes(vcredist=lambda: None),
                      webview2_version="", github_cli_present=False,
                      missing_distributions=["torch>=2.4.0", "bitsandbytes>=0.46.0"])
        self.assertTrue(report["ok_to_install"])
        self.assertEqual({c["id"] for c in report["auto_fix"]},
                         {"vcredist", "webview2", "python_packages"})
        # GitHub CLI is auto-attempted but only a warning (optional companion).
        gh = next(c for c in report["checks"] if c["id"] == "github_cli")
        self.assertEqual((gh["status"], gh["action"]), ("warn", "auto"))

    def test_low_disk_blocks(self):
        report = _run(free_gb=3)
        self.assertFalse(report["ok_to_install"])
        self.assertIn("disk", [c["id"] for c in report["blocking"]])

    def test_no_network_blocks(self):
        report = _run(_probes(network=lambda: {
            url: False for url in preflight.NETWORK_PROBE_URLS}))
        self.assertFalse(report["ok_to_install"])
        self.assertIn("network", [c["id"] for c in report["blocking"]])

    def test_unsupported_platform_blocks(self):
        with mock.patch.object(preflight.platform, "system", return_value="Linux"), \
             mock.patch.object(preflight.platform, "machine", return_value="x86_64"), \
             mock.patch.object(preflight.shutil, "disk_usage",
                               return_value=types.SimpleNamespace(free=50 * 1024 ** 3)):
            report = preflight.run_preflight(install_root=".", probes=_probes())
        self.assertFalse(report["ok_to_install"])
        self.assertIn("platform", [c["id"] for c in report["blocking"]])

    def test_status_lines_are_concise_marks(self):
        lines = preflight.format_preflight_lines(_run())
        self.assertTrue(all(line[0] in "✓!✗" for line in lines))
        self.assertTrue(any("GPU 驅動" in line for line in lines))


class VcredistEnsureTests(unittest.TestCase):
    def test_missing_without_winget_raises_clear_error(self):
        from installer import windows_dependencies as deps
        with mock.patch("scripts.environment_preflight.probe_vcredist",
                        return_value=None):
            with self.assertRaises(RuntimeError):
                deps.ensure_vcredist(None)

    def test_installs_via_winget_and_rechecks(self):
        from installer import windows_dependencies as deps
        completed = types.SimpleNamespace(returncode=0, stdout="ok", stderr="")
        with mock.patch("scripts.environment_preflight.probe_vcredist",
                        side_effect=[None, "v14.40.33810.00"]), \
             mock.patch.object(deps.subprocess, "run", return_value=completed) as run:
            result = deps.ensure_vcredist(r"C:\winget.exe")
        self.assertEqual(result["status"], "installed")
        command = run.call_args.args[0]
        self.assertIn(deps.VCREDIST_PACKAGE_ID, command)
        self.assertIn("--silent", command)
        # no_window_kwargs must be passed (no console flash on Windows).
        self.assertIn("creationflags", run.call_args.kwargs) if preflight.os.name == "nt" else None


if __name__ == "__main__":
    unittest.main(verbosity=2)
