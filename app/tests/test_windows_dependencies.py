"""Unit tests for Windows WebView2 and Python dependency prerequisites."""
from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

from installer.windows_dependencies import (
    GITHUB_CLI_PACKAGE_ID,
    REQUIRED_RUNTIME_MODULES,
    ensure_github_cli,
    find_github_cli_executable,
    parse_webview2_version,
    probe_missing_python_distributions,
    required_missing_distributions,
)

ROOT = Path(__file__).resolve().parents[1]


def test_parse_valid_webview2_runtime_versions():
    assert parse_webview2_version("145.0.3800.82") == (145, 0, 3800, 82)
    assert parse_webview2_version("1.2.3.4") == (1, 2, 3, 4)


def test_reject_absent_zero_or_malformed_webview2_versions():
    for value in (None, "", "0.0.0.0", "1.2.3", "1.2.x.4", 1234):
        assert parse_webview2_version(value) is None


def test_missing_runtime_imports_map_to_declared_pip_dependencies():
    missing = required_missing_distributions({"webview"})
    assert "pywebview>=5.3,<7" not in missing
    assert "pythonnet>=3.0.3" in missing
    assert len(missing) == len(set(missing))
    # Heavy ML stack is optional fallback only (Ollama is primary).
    assert not ({"torch", "transformers", "bitsandbytes"} & set(REQUIRED_RUNTIME_MODULES))
    assert set(REQUIRED_RUNTIME_MODULES) >= {"webview", "clr"}

 
def test_github_cli_detection_uses_path_and_known_install_locations(tmp_path):
    executable = tmp_path / "gh.exe"
    executable.write_bytes(b"test executable")
    with patch("installer.windows_dependencies.shutil.which", return_value=str(executable)):
        assert find_github_cli_executable() == executable


def test_github_cli_is_not_reinstalled_when_already_available():
    installed = {"path": r"C:\Program Files\GitHub CLI\gh.exe", "version": "gh version 2.86.0"}
    with patch("installer.windows_dependencies.probe_github_cli", return_value=installed), \
         patch("installer.windows_dependencies.subprocess.run") as run:
        result = ensure_github_cli(r"C:\Windows\System32\winget.exe")
    assert result == {"status": "already-installed", **installed}
    run.assert_not_called()


def test_github_cli_install_skips_without_winget_and_does_not_block_setup():
    with patch("installer.windows_dependencies.probe_github_cli", return_value=None), \
         patch("installer.windows_dependencies.subprocess.run") as run:
        result = ensure_github_cli(None)
    assert result["status"] == "skipped"
    assert "不影響" in result["reason"]
    run.assert_not_called()


def test_github_cli_uses_exact_official_winget_package_and_verifies_install():
    installed = {"path": r"C:\Program Files\GitHub CLI\gh.exe", "version": "gh version 2.86.0"}
    output_lines = []
    completed = SimpleNamespace(returncode=0, stdout="Installed GitHub CLI", stderr="")
    with patch("installer.windows_dependencies.probe_github_cli", side_effect=[None, installed]), \
         patch("installer.windows_dependencies.subprocess.run", return_value=completed) as run:
        result = ensure_github_cli(
            r"C:\Windows\System32\winget.exe",
            output_callback=output_lines.append,
        )
    command = run.call_args.args[0]
    assert command[:5] == [r"C:\Windows\System32\winget.exe", "install", "--id", GITHUB_CLI_PACKAGE_ID, "--exact"]
    assert command[5:8] == ["--source", "winget", "--silent"]
    assert "--accept-package-agreements" in command
    assert "--accept-source-agreements" in command
    assert "--disable-interactivity" in command
    assert result == {"status": "installed", **installed}
    assert output_lines == ["Installed GitHub CLI"]


def test_github_cli_nonzero_winget_exit_is_reported():
    completed = SimpleNamespace(returncode=1, stdout="", stderr="installation failed")
    with patch("installer.windows_dependencies.probe_github_cli", return_value=None), \
         patch("installer.windows_dependencies.subprocess.run", return_value=completed):
        try:
            ensure_github_cli(r"C:\Windows\System32\winget.exe")
        except RuntimeError as exc:
            assert "exit code 1" in str(exc)
        else:
            raise AssertionError("A failed WinGet install must be reported.")


def test_probe_returns_a_list_of_missing_dependencies_without_installing_them():
    missing = probe_missing_python_distributions(sys.executable, ROOT)
    assert isinstance(missing, list)
    assert all(isinstance(item, str) and item for item in missing)
