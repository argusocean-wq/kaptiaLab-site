"""Unit tests for Windows WebView2 and Python dependency prerequisites."""
from __future__ import annotations

import sys
from pathlib import Path

from installer.windows_dependencies import (
    REQUIRED_RUNTIME_MODULES,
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
    missing = required_missing_distributions({"torch", "webview"})
    assert "torch>=2.4.0" not in missing
    assert "pywebview>=5.3,<7" not in missing
    assert "transformers>=4.51.0" in missing
    assert "pythonnet>=3.0.3" in missing
    assert len(missing) == len(set(missing))
    assert set(REQUIRED_RUNTIME_MODULES) >= {"torch", "transformers", "webview", "clr"}


def test_probe_returns_a_list_of_missing_dependencies_without_installing_them():
    missing = probe_missing_python_distributions(sys.executable, ROOT)
    assert isinstance(missing, list)
    assert all(isinstance(item, str) and item for item in missing)
