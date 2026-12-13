"""Installer regression tests for explicit model selection."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INSTALLER = (ROOT / "installer" / "webview_installer.py").read_text(encoding="utf-8")
INSTALLER_UI = (ROOT / "ui" / "web" / "installer.html").read_text(encoding="utf-8")
DESKTOP = (ROOT / "scripts" / "kaptia_webview.py").read_text(encoding="utf-8")


def test_clean_install_does_not_seed_qwen8b_or_export_an_implicit_model():
    assert '"Qwen/Qwen3-8B"' not in INSTALLER
    assert '"KAPTIA_MODEL_ID":"Qwen/Qwen3-8B"' not in INSTALLER
    assert 'settings_data.setdefault("model_id","")' in INSTALLER
    assert 'env.pop("KAPTIA_MODEL_ID",None)' in INSTALLER
    assert 'if configured_model:env["KAPTIA_MODEL_ID"]=configured_model' in INSTALLER


def test_installer_copy_explains_that_models_are_not_downloaded_by_default():
    assert "不會預設下載模型" in INSTALLER_UI
    assert "Qwen3-8B" not in INSTALLER_UI


def test_desktop_refuses_to_start_model_load_without_an_explicit_setting():
    # Non-builtin models still require an explicit setting; a locally
    # downloaded built-in GGUF (builtin:<file>) is itself explicit.
    assert 'resolve_model_id(_mid, None)' in DESKTOP
    assert 'resolve_model_id(model_id, None)' in DESKTOP
    assert 'startswith("builtin:")' in DESKTOP
