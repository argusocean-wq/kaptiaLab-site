"""The local-documents tab is gone; files are created directly on disk."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "ui" / "web" / "index.html").read_text(encoding="utf-8")
BRIDGE = (ROOT / "scripts" / "kaptia_webview.py").read_text(encoding="utf-8")


def test_local_document_tab_and_page_removed():
    assert 'data-page="files"' not in HTML
    assert 'id="files"' not in HTML
    assert "local-file-select" not in HTML
    assert "select_local_document" not in HTML
    assert "save_local_document" not in HTML
    assert "def select_local_document" not in BRIDGE
    assert "def save_local_document" not in BRIDGE


def test_desktop_visible_brand_is_local_ai():
    assert "<title>Local AI Agent</title>" in HTML
    assert "Local AI Agent · Windows" in HTML
    assert "Local AI Agent" in HTML
